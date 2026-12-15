"""EMIT hyperspectral NetCDF4 / GeoTIFF I/O, GLT orthorectification, and spectral utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

from melis.config import CONTEXT_TARGET_NM, SWIR_CH4_MAX_NM, SWIR_CH4_MIN_NM


@dataclass
class OrthoCube:
    """Orthorectified EMIT hyperspectral subset on a geographic EPSG:4326 grid."""

    data: np.ndarray  # shape (C, H, W), float32, NaN outside valid swath
    valid_mask: np.ndarray  # shape (H, W), bool
    wavelengths: np.ndarray  # shape (C,), float32 (nm)
    band_roles: list[str]  # 'context' or 'swir_ch4' per channel
    transform: Affine
    crs: CRS


def _select_band_indices(
    wavelengths: np.ndarray,
    good_wavelengths: np.ndarray | None = None,
    swir_min_nm: float = SWIR_CH4_MIN_NM,
    swir_max_nm: float = SWIR_CH4_MAX_NM,
    context_target_nm: list[float] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Select VIS/NIR context bands + contiguous SWIR CH4 absorption window bands."""
    if context_target_nm is None:
        context_target_nm = CONTEXT_TARGET_NM

    if good_wavelengths is not None:
        good = good_wavelengths.astype(bool)
    else:
        good = np.ones_like(wavelengths, dtype=bool)

    selected_idx: list[int] = []
    roles: list[str] = []

    # 1. Context bands (nearest valid band to each target wavelength)
    valid_indices = np.where(good)[0]
    for target in context_target_nm:
        nearest = int(valid_indices[np.argmin(np.abs(wavelengths[valid_indices] - target))])
        if nearest not in selected_idx:
            selected_idx.append(nearest)
            roles.append("context")

    # 2. Contiguous SWIR methane absorption window
    swir_mask = good & (wavelengths >= swir_min_nm) & (wavelengths <= swir_max_nm)
    for idx in np.where(swir_mask)[0]:
        idx_int = int(idx)
        if idx_int not in selected_idx:
            selected_idx.append(idx_int)
            roles.append("swir_ch4")

    return np.array(selected_idx, dtype=np.int64), roles


def load_emit_l1b_ortho(
    nc_path: str | Path,
    swir_min_nm: float = SWIR_CH4_MIN_NM,
    swir_max_nm: float = SWIR_CH4_MAX_NM,
    context_target_nm: list[float] | None = None,
) -> OrthoCube:
    """Read selected bands from an EMIT L1B radiance NetCDF4 file and orthorectify via its GLT."""
    nc_path = Path(nc_path)
    with h5py.File(nc_path, "r") as f:
        wavelengths_all = f["sensor_band_parameters/wavelengths"][:].astype(np.float32)
        good_wl = (
            f["sensor_band_parameters/good_wavelengths"][:]
            if "good_wavelengths" in f["sensor_band_parameters"]
            else None
        )

        band_idx, roles = _select_band_indices(
            wavelengths_all,
            good_wavelengths=good_wl,
            swir_min_nm=swir_min_nm,
            swir_max_nm=swir_max_nm,
            context_target_nm=context_target_nm,
        )
        wavelengths_sel = wavelengths_all[band_idx]

        # Read only the requested bands from disk: h5py requires sorted indices
        order = np.argsort(band_idx)
        inv_order = np.argsort(order)
        sorted_idx = band_idx[order]

        rad_ds = f["radiance"]
        fill_val = rad_ds.attrs.get("_FillValue", -9999.0)
        if isinstance(fill_val, np.ndarray):
            fill_val = float(fill_val.flat[0])
        else:
            fill_val = float(fill_val)

        # Slice (downtrack, crosstrack, selected_bands)
        raw_rad = rad_ds[:, :, sorted_idx.tolist()].astype(np.float32)
        raw_rad = raw_rad[:, :, inv_order]

        # GLT arrays: 1-indexed (glt_x -> crosstrack col, glt_y -> downtrack row), 0 = outside swath
        glt_x = f["location/glt_x"][:]
        glt_y = f["location/glt_y"][:]

        gt = f.attrs["geotransform"]
        transform = Affine.from_gdal(*[float(v) for v in gt])
        spatial_ref = f.attrs.get("spatial_ref", "EPSG:4326")
        if isinstance(spatial_ref, bytes):
            spatial_ref = spatial_ref.decode("utf-8")
        crs = CRS.from_user_input(spatial_ref)

    H, W = glt_x.shape
    C = len(band_idx)

    # Orthorectify into (C, H, W)
    ortho = np.full((C, H, W), np.nan, dtype=np.float32)
    glt_valid = (glt_x > 0) & (glt_y > 0)

    # Clamp safeguard against any out-of-bounds GLT entries
    dt_max, ct_max, _ = raw_rad.shape
    rows = glt_y[glt_valid].astype(np.int64) - 1
    cols = glt_x[glt_valid].astype(np.int64) - 1
    in_bounds = (rows >= 0) & (rows < dt_max) & (cols >= 0) & (cols < ct_max)

    valid_coords = np.where(glt_valid)
    oy = valid_coords[0][in_bounds]
    ox = valid_coords[1][in_bounds]
    sampled = raw_rad[rows[in_bounds], cols[in_bounds], :]  # (N_valid, C)

    # Replace fill values with NaN
    sampled = np.where((sampled <= fill_val + 1.0) | ~np.isfinite(sampled), np.nan, sampled)
    ortho[:, oy, ox] = sampled.T

    # Valid pixel mask: inside swath and finite across all selected bands
    valid_mask = np.zeros((H, W), dtype=bool)
    valid_mask[oy, ox] = np.all(np.isfinite(sampled) & (sampled > -1e-3), axis=1)

    return OrthoCube(
        data=ortho,
        valid_mask=valid_mask,
        wavelengths=wavelengths_sel,
        band_roles=roles,
        transform=transform,
        crs=crs,
    )


def load_emit_l2a_cloud_water_mask(
    mask_nc_path: str | Path,
    target_shape: tuple[int, int],
    target_transform: Affine,
    target_crs: CRS,
) -> np.ndarray:
    """Load EMIT L2A_MASK NetCDF4 and return a boolean bad-pixel mask (cloud/cirrus/water/buffer).

    EMIT L2A_MASK bands (0-indexed in `mask` variable):
        0: Cloud flag
        1: Cirrus flag
        2: Water flag
        3: Spacecraft flag
        4: Dilated Cloud flag (buffer)
        5: AOD (continuous, not binary)
        6: H2O (continuous, not binary)
        7: Aggregate Flag
    """
    mask_nc_path = Path(mask_nc_path)
    with h5py.File(mask_nc_path, "r") as f:
        raw_mask = f["mask"][:]  # (downtrack, crosstrack, n_mask_bands)
        glt_x = f["location/glt_x"][:]
        glt_y = f["location/glt_y"][:]
        gt = f.attrs["geotransform"]
        src_transform = Affine.from_gdal(*[float(v) for v in gt])
        spatial_ref = f.attrs.get("spatial_ref", "EPSG:4326")
        if isinstance(spatial_ref, bytes):
            spatial_ref = spatial_ref.decode("utf-8")
        src_crs = CRS.from_user_input(spatial_ref)

    # Flag cloud (0), cirrus (1), water (2), spacecraft (3), dilated cloud (4)
    binary_bands = raw_mask[:, :, :5]
    raw_bad = np.any(binary_bands > 0.5, axis=2).astype(np.uint8)

    H_src, W_src = glt_x.shape
    ortho_bad = np.zeros((H_src, W_src), dtype=np.uint8)
    valid = (glt_x > 0) & (glt_y > 0)
    rows = glt_y[valid].astype(np.int64) - 1
    cols = glt_x[valid].astype(np.int64) - 1
    dt_max, ct_max = raw_bad.shape
    in_bounds = (rows >= 0) & (rows < dt_max) & (cols >= 0) & (cols < ct_max)
    vy, vx = np.where(valid)
    ortho_bad[vy[in_bounds], vx[in_bounds]] = raw_bad[rows[in_bounds], cols[in_bounds]]

    if (H_src, W_src) == target_shape and src_transform == target_transform:
        return ortho_bad.astype(bool)

    dst = np.zeros(target_shape, dtype=np.uint8)
    reproject(
        source=ortho_bad,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.nearest,
    )
    return dst.astype(bool)


def reproject_raster_to_grid(
    tif_path: str | Path,
    target_shape: tuple[int, int],
    target_transform: Affine,
    target_crs: CRS,
    resampling: Resampling = Resampling.nearest,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Reproject a single-band GeoTIFF (e.g., L2B CH4 plume or enhancement) onto the target grid."""
    dst = np.full(target_shape, fill_value, dtype=np.float32)
    with rasterio.open(tif_path) as src:
        src_data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            src_data = np.where(src_data == src.nodata, np.nan, src_data)
        reproject(
            source=src_data,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target_transform,
            dst_crs=target_crs,
            src_nodata=np.nan,
            dst_nodata=fill_value,
            resampling=resampling,
        )
    return dst


def compute_continuum_removed_swir(swir_cube_chw: np.ndarray, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Normalize SWIR spectra by a linear continuum between the window endpoints.

    Dividing each pixel's SWIR radiance spectrum by the straight line joining the first and
    last few bands in the 2100-2480 nm window suppresses broadband surface albedo differences
    (e.g., bright highways vs. dark soil) while isolating narrow CH4 molecular absorption depths.

    Args:
        swir_cube_chw: Array of shape (C, H, W) in radiance units.
        wavelengths_nm: 1D array of wavelengths of length C.

    Returns:
        Continuum-removed array of shape (C, H, W), float32, centered near 1.0 with absorption dips < 1.0.
    """
    c = swir_cube_chw.shape[0]
    if c < 6:
        raise ValueError("Need at least 6 SWIR bands for continuum removal.")

    # Average first 3 and last 3 bands for robust continuum anchors
    w0 = float(np.mean(wavelengths_nm[:3]))
    w1 = float(np.mean(wavelengths_nm[-3:]))
    r0 = np.nanmean(swir_cube_chw[:3], axis=0)  # (H, W)
    r1 = np.nanmean(swir_cube_chw[-3:], axis=0)  # (H, W)

    t = ((wavelengths_nm - w0) / max(w1 - w0, 1e-6)).astype(np.float32)[:, None, None]
    continuum = r0[None, :, :] + t * (r1 - r0)[None, :, :]
    safe_cont = np.where(np.abs(continuum) < 1e-6, np.nan, continuum)
    cr = swir_cube_chw / safe_cont
    return np.clip(cr, 0.0, 2.5).astype(np.float32)


def compute_beer_lambert_residual(
    swir_cube_chw: np.ndarray,
    wavelengths_nm: np.ndarray,
    valid_mask: np.ndarray | None = None,
    poly_degree: int = 2,
) -> np.ndarray:
    """Compute physics-informed Beer-Lambert narrowband optical depth residuals from L1B SWIR radiance.

    By the Beer-Lambert law, log(R(lambda, y, x)) converts multiplicative solar irradiance,
    background atmospheric transmittance (H2O/CO2), and surface albedo into additive terms:
        log R = log(rho_surf) + log(I_solar * tau_bg) - alpha_CH4(lambda) * delta_c(y, x)

    1. Subtract the patch's spatial median log-spectrum across valid pixels -> cancels solar
       zenith angle, instrument response, and scene-level atmospheric H2O/CO2.
    2. Project out a smooth degree-2 polynomial along wavelength per pixel -> cancels broadband
       surface brightness and smooth linear/curved reflectance slopes (highways, concrete, soil),
       isolating narrowband molecular absorption lines dominated by CH4 (2200-2450 nm).

    Args:
        swir_cube_chw: Calibrated L1B SWIR radiance of shape (C, H, W).
        wavelengths_nm: 1D wavelength array of length C.
        valid_mask: Optional boolean array (H, W) of clear-sky valid pixels.
        poly_degree: Degree of smooth spectral continuum removed per pixel (default: 2).

    Returns:
        Detrended narrowband log-radiance residual of shape (C, H, W), float32.
    """
    c, h, w = swir_cube_chw.shape
    log_rad = np.log(np.clip(swir_cube_chw.astype(np.float64), 1e-5, None))

    # 1. Subtract spatial median log-spectrum across valid pixels in the 3.8 km patch
    if valid_mask is not None and np.any(valid_mask):
        bg_med = np.nanmedian(log_rad[:, valid_mask], axis=1)  # (C,)
    else:
        bg_med = np.nanmedian(log_rad.reshape(c, -1), axis=1)
    diff = log_rad - bg_med[:, None, None]  # (C, H, W)

    # 2. Orthogonal projection removing smooth degree-p polynomial along lambda per pixel
    x_norm = np.linspace(-1.0, 1.0, c, dtype=np.float64)
    vander = np.vander(x_norm, N=poly_degree + 1, increasing=True)  # (C, p+1)
    q, _ = np.linalg.qr(vander)  # Orthonormal basis (C, p+1)
    proj_perp = np.eye(c, dtype=np.float64) - q @ q.T  # (C, C)

    flat = np.nan_to_num(diff.reshape(c, -1), nan=0.0)
    resid = (proj_perp @ flat).reshape(c, h, w)
    return resid.astype(np.float32)
