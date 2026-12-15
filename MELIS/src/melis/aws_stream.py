"""AWS us-west-2 High-Throughput Direct-S3 Streaming & Parallel Preprocessing for MELIS.

Key optimizations for AWS us-west-2:
  1. boto3 TransferConfig multipart S3 staging (~3-5s for 1.73 GB L1B NetCDF inside us-west-2,
     sliced to 56 SWIR+context bands locally and immediately unlinked -> 0 GB raw retained).
  2. Overture Maps Transportation GeoParquet in s3://overturemaps-us-west-2/ via DuckDB
     (~1-3s per scene, zero Overpass API rate limits), with Overpass fallback.
  3. Multi-process worker pool (--workers 5) per EC2 node + shard ranges (--start-idx / --end-idx)
     across multiple Spot nodes syncing cleanly to a shared S3 bucket.
  4. Automatic 45-minute NASA LP DAAC temporary S3 credential refresh & Spot-safe resumability.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import boto3
import earthaccess
import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from boto3.s3.transfer import TransferConfig
from dotenv import load_dotenv
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, label as cc_label
from tqdm import tqdm

from melis.config import (
    INTERIM_DIR,
    MIN_PLUME_PIXELS,
    MIN_VALID_PIXEL_FRACTION,
    PATCH_SIZE,
    PLUME_EXCLUSION_BUFFER_PX,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from melis.emit_io import OrthoCube, _select_band_indices, compute_continuum_removed_swir
from melis.osm_infra import (
    fetch_osm_linear_infrastructure,
    fetch_overture_linear_infrastructure,
    rasterize_infra_mask,
)

CRED_REFRESH_SECS = 45 * 60
XFER_CFG = TransferConfig(
    multipart_threshold=16 * 1024 * 1024,
    multipart_chunksize=16 * 1024 * 1024,
    max_concurrency=8,
    use_threads=True,
)


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    p = urlparse(s3_uri)
    return p.netloc, p.path.lstrip("/")


class LPDAACBotoManager:
    """Thread/process-local auto-refreshing boto3 S3 client for NASA LP DAAC in us-west-2."""

    def __init__(self):
        self.client = None
        self.last_refresh: float = 0.0
        self.refresh()

    def refresh(self) -> None:
        auth = earthaccess.login(strategy="environment")
        if not auth.authenticated:
            raise RuntimeError("earthaccess login failed. Ensure EARTHDATA_TOKEN is set.")
        creds = earthaccess.get_s3_credentials(daac="LPDAAC")
        self.client = boto3.client(
            "s3",
            region_name="us-west-2",
            aws_access_key_id=creds["accessKeyId"],
            aws_secret_access_key=creds["secretAccessKey"],
            aws_session_token=creds["sessionToken"],
        )
        self.last_refresh = time.time()

    def get_client(self):
        if self.client is None or (time.time() - self.last_refresh) >= CRED_REFRESH_SECS:
            self.refresh()
        return self.client


# Per-process singleton manager for ProcessPoolExecutor workers
_WORKER_S3: LPDAACBotoManager | None = None


def _get_worker_s3() -> LPDAACBotoManager:
    global _WORKER_S3
    if _WORKER_S3 is None:
        load_dotenv(PROJECT_ROOT / ".env")
        _WORKER_S3 = LPDAACBotoManager()
    return _WORKER_S3


def load_l1b_ortho_from_s3(s3_client, s3_uri: str) -> OrthoCube:
    """Multipart-download L1B NetCDF into /tmp (~3-5s in us-west-2), slice 56 bands, delete immediately."""
    bucket, key = _parse_s3_uri(s3_uri)
    fd, tmp_name = tempfile.mkstemp(prefix="emit_l1b_", suffix=".nc", dir="/tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        s3_client.download_file(bucket, key, str(tmp_path), Config=XFER_CFG)
        with h5py.File(tmp_path, "r") as f:
            wl_all = f["sensor_band_parameters/wavelengths"][:].astype(np.float32)
            good_wl = (
                f["sensor_band_parameters/good_wavelengths"][:]
                if "good_wavelengths" in f["sensor_band_parameters"]
                else None
            )
            band_idx, roles = _select_band_indices(wl_all, good_wavelengths=good_wl)
            wl_sel = wl_all[band_idx]

            order = np.argsort(band_idx)
            inv_order = np.argsort(order)
            sorted_idx = band_idx[order]

            rad_ds = f["radiance"]
            fill_val = rad_ds.attrs.get("_FillValue", -9999.0)
            fill_val = float(fill_val.flat[0]) if isinstance(fill_val, np.ndarray) else float(fill_val)

            raw_rad = rad_ds[:, :, sorted_idx.tolist()].astype(np.float32)[:, :, inv_order]
            glt_x = f["location/glt_x"][:]
            glt_y = f["location/glt_y"][:]
            gt = f.attrs["geotransform"]
            transform = Affine.from_gdal(*[float(v) for v in gt])
            sref = f.attrs.get("spatial_ref", "EPSG:4326")
            if isinstance(sref, bytes):
                sref = sref.decode("utf-8")
            crs = CRS.from_user_input(sref)
    finally:
        tmp_path.unlink(missing_ok=True)

    H, W = glt_x.shape
    C = len(band_idx)
    ortho = np.full((C, H, W), np.nan, dtype=np.float32)
    glt_valid = (glt_x > 0) & (glt_y > 0)
    dt_max, ct_max, _ = raw_rad.shape
    rows = glt_y[glt_valid].astype(np.int64) - 1
    cols = glt_x[glt_valid].astype(np.int64) - 1
    in_b = (rows >= 0) & (rows < dt_max) & (cols >= 0) & (cols < ct_max)
    vy, vx = np.where(glt_valid)
    oy, ox = vy[in_b], vx[in_b]
    sampled = raw_rad[rows[in_b], cols[in_b], :]
    sampled = np.where((sampled <= fill_val + 1.0) | ~np.isfinite(sampled), np.nan, sampled)
    ortho[:, oy, ox] = sampled.T

    valid_mask = np.zeros((H, W), dtype=bool)
    valid_mask[oy, ox] = np.all(np.isfinite(sampled) & (sampled > -1e-3), axis=1)
    return OrthoCube(ortho, valid_mask, wl_sel, roles, transform, crs)


def load_l2a_mask_from_s3(
    s3_client, s3_uri: str, target_shape: tuple[int, int], target_transform: Affine, target_crs: CRS
) -> np.ndarray:
    bucket, key = _parse_s3_uri(s3_uri)
    fd, tmp_name = tempfile.mkstemp(prefix="emit_mask_", suffix=".nc", dir="/tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        s3_client.download_file(bucket, key, str(tmp_path), Config=XFER_CFG)
        with h5py.File(tmp_path, "r") as f:
            raw_mask = f["mask"][:, :, :5]
            raw_bad = np.any(raw_mask > 0.5, axis=2).astype(np.uint8)
            glt_x = f["location/glt_x"][:]
            glt_y = f["location/glt_y"][:]
            src_transform = Affine.from_gdal(*[float(v) for v in f.attrs["geotransform"]])
            sref = f.attrs.get("spatial_ref", "EPSG:4326")
            if isinstance(sref, bytes):
                sref = sref.decode("utf-8")
            src_crs = CRS.from_user_input(sref)
    finally:
        tmp_path.unlink(missing_ok=True)

    H_s, W_s = glt_x.shape
    ortho_bad = np.zeros((H_s, W_s), dtype=np.uint8)
    valid = (glt_x > 0) & (glt_y > 0)
    rows, cols = glt_y[valid].astype(np.int64) - 1, glt_x[valid].astype(np.int64) - 1
    dt_m, ct_m = raw_bad.shape
    in_b = (rows >= 0) & (rows < dt_m) & (cols >= 0) & (cols < ct_m)
    vy, vx = np.where(valid)
    ortho_bad[vy[in_b], vx[in_b]] = raw_bad[rows[in_b], cols[in_b]]

    if (H_s, W_s) == target_shape and src_transform == target_transform:
        return ortho_bad.astype(bool)
    dst = np.zeros(target_shape, dtype=np.uint8)
    reproject(ortho_bad, dst, src_transform=src_transform, src_crs=src_crs,
              dst_transform=target_transform, dst_crs=target_crs, resampling=Resampling.nearest)
    return dst.astype(bool)


def reproject_s3_tif(
    s3_client,
    s3_uri: str,
    target_shape: tuple[int, int],
    target_transform: Affine,
    target_crs: CRS,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    bucket, key = _parse_s3_uri(s3_uri)
    data_bytes = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
    dst = np.full(target_shape, np.nan, dtype=np.float32)
    with rasterio.MemoryFile(data_bytes) as memfile, memfile.open() as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr = np.where(arr == src.nodata, np.nan, arr)
        reproject(arr, dst, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=target_transform, dst_crs=target_crs,
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
    return dst


def process_scene_worker(
    scene_dict: dict,
    plume_dicts: list[dict],
    out_dir_str: str,
    road_source: str = "overture",
    patch_size: int = PATCH_SIZE,
    plume_core_ppm_m: float = 200.0,
    seed: int = RANDOM_SEED,
) -> tuple[str, str, int, float]:
    """Process one EMIT scene in a worker process; returns (scene_id, split, n_patches, elapsed_sec)."""
    t0 = time.time()
    out_dir = Path(out_dir_str)
    scene_id = str(scene_dict["scene_id"])
    split = str(scene_dict["split"])
    spatial_block = str(scene_dict["spatial_block"])

    done_marker = out_dir / "scene_manifests" / f"{scene_id}.json"
    if done_marker.exists():
        recs = json.loads(done_marker.read_text())
        return scene_id, split, len(recs), 0.0

    s3 = _get_worker_s3().get_client()
    rad_s3 = str(scene_dict.get("l1b_rad_s3", "") or "")
    if not rad_s3 or rad_s3 == "nan":
        return scene_id, split, 0, time.time() - t0

    cube = load_l1b_ortho_from_s3(s3, rad_s3)
    _, H, W = cube.data.shape
    valid_mask = cube.valid_mask.copy()

    # Atomically write shared wavelengths metadata once
    wl_file = out_dir / "wavelengths.npy"
    if not wl_file.exists():
        try:
            tmp_wl = out_dir / f".wavelengths_{os.getpid()}.npy"
            np.save(tmp_wl, cube.wavelengths)
            tmp_wl.replace(wl_file)
            with open(out_dir / "band_roles.json", "w") as f:
                json.dump({"wavelengths_nm": [float(w) for w in cube.wavelengths], "band_roles": cube.band_roles}, f, indent=2)
        except Exception:
            pass

    mask_s3 = str(scene_dict.get("l2a_mask_s3", "") or "")
    if mask_s3 and mask_s3 != "nan":
        try:
            valid_mask &= ~load_l2a_mask_from_s3(s3, mask_s3, (H, W), cube.transform, cube.crs)
        except Exception:
            pass

    plume_poly_mask = np.zeros((H, W), dtype=bool)
    plume_ppm_max = np.zeros((H, W), dtype=np.float32)
    plume_geoms = []
    for prow in plume_dicts:
        js_s3 = str(prow.get("plume_json_s3", "") or "")
        if js_s3 and js_s3 != "nan":
            try:
                bkt, key = _parse_s3_uri(js_s3)
                js_bytes = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
                pgdf = gpd.read_file(io.BytesIO(js_bytes))
                if not pgdf.empty:
                    if pgdf.crs is None:
                        pgdf = pgdf.set_crs("EPSG:4326")
                    if pgdf.crs != cube.crs:
                        pgdf = pgdf.to_crs(cube.crs)
                    plume_geoms.extend((g, 1) for g in pgdf.geometry if g is not None and not g.is_empty)
            except Exception:
                pass

        tif_s3 = str(prow.get("plume_tif_s3", "") or "")
        if tif_s3 and tif_s3 != "nan":
            try:
                arr = reproject_s3_tif(s3, tif_s3, (H, W), cube.transform, cube.crs, Resampling.nearest)
                pos = np.isfinite(arr) & (arr > 0)
                plume_ppm_max = np.where(pos, np.maximum(plume_ppm_max, arr), plume_ppm_max)
            except Exception:
                pass

    if plume_geoms:
        plume_poly_mask = rasterize(
            plume_geoms, out_shape=(H, W), transform=cube.transform, fill=0, all_touched=False, dtype=np.uint8
        ).astype(bool)

    plume_ppm_max = np.where(plume_poly_mask, plume_ppm_max, 0.0).astype(np.float32)
    raw_core = plume_poly_mask & (plume_ppm_max >= plume_core_ppm_m)
    if np.any(raw_core):
        closed = binary_fill_holes(binary_closing(raw_core, structure=np.ones((3, 3), dtype=bool)))
        comp_lbl, _ = cc_label(closed & plume_poly_mask)
        sizes = np.bincount(comp_lbl.ravel())
        keep = sizes >= MIN_PLUME_PIXELS
        keep[0] = False
        plume_mask = keep[comp_lbl]
    else:
        plume_mask = np.zeros((H, W), dtype=bool)

    enh_s3 = str(scene_dict.get("l2b_enh_tif_s3", "") or "")
    if enh_s3 and enh_s3 != "nan":
        try:
            enh_grid = reproject_s3_tif(s3, enh_s3, (H, W), cube.transform, cube.crs, Resampling.bilinear)
        except Exception:
            enh_grid = np.full((H, W), np.nan, dtype=np.float32)
    else:
        enh_grid = np.full((H, W), np.nan, dtype=np.float32)

    # Linear infrastructure from Overture Maps S3 GeoParquet (in us-west-2, ~1-3s!)
    x0, y0 = cube.transform * (0, 0)
    x1, y1 = cube.transform * (W, H)
    bbox = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    try:
        if road_source == "overture":
            infra_gdf = fetch_overture_linear_infrastructure(bbox)
        else:
            infra_gdf = fetch_osm_linear_infrastructure(bbox, cache_path=None)
        infra_mask, major_infra_mask = rasterize_infra_mask(infra_gdf, (H, W), cube.transform, cube.crs, dilate_px=0)
    except Exception:
        infra_mask = np.zeros((H, W), dtype=bool)
        major_infra_mask = np.zeros((H, W), dtype=bool)

    swir_idx = [i for i, r in enumerate(cube.band_roles) if r == "swir_ch4"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        swir_brightness = np.nanmean(cube.data[swir_idx], axis=0)

    excl_base = plume_poly_mask | plume_mask
    if PLUME_EXCLUSION_BUFFER_PX > 0 and np.any(excl_base):
        struct = np.ones((2 * PLUME_EXCLUSION_BUFFER_PX + 1, 2 * PLUME_EXCLUSION_BUFFER_PX + 1), dtype=bool)
        plume_excl = binary_dilation(excl_base, structure=struct)
    else:
        plume_excl = excl_base

    scene_seed = (seed + abs(hash(scene_id))) % (2**31 - 1)
    rng = np.random.default_rng(scene_seed)
    patches_dir = out_dir / "patches" / split
    patches_dir.mkdir(parents=True, exist_ok=True)
    records, used_origins = [], []
    half, patch_counter = patch_size // 2, 0

    def _overlaps(r0, c0, frac):
        md = patch_size * frac
        return any(abs(r0 - er) < md and abs(c0 - ec) < md for er, ec in used_origins)

    def _extract_and_save(r0, c0, sample_type):
        nonlocal patch_counter
        if r0 < 0 or c0 < 0 or r0 + patch_size > H or c0 + patch_size > W:
            return False
        r1, c1 = r0 + patch_size, c0 + patch_size
        v = valid_mask[r0:r1, c0:c1]
        vf = float(v.mean())
        if vf < MIN_VALID_PIXEL_FRACTION:
            return False
        pm = plume_mask[r0:r1, c0:c1].astype(np.uint8)
        if sample_type == "plume" and int(pm.sum()) < MIN_PLUME_PIXELS:
            return False
        if sample_type != "plume" and int(pm.sum()) > 0:
            return False

        rad = cube.data[:, r0:r1, c0:c1].copy()
        if not np.all(v):
            for ch in range(rad.shape[0]):
                band = rad[ch]
                med = float(np.nanmedian(band[v])) if np.any(v) else 0.0
                band[~np.isfinite(band)] = med

        im = infra_mask[r0:r1, c0:c1].astype(np.uint8)
        mm = major_infra_mask[r0:r1, c0:c1].astype(np.uint8)
        enh = enh_grid[r0:r1, c0:c1].astype(np.float32)
        ppm = plume_ppm_max[r0:r1, c0:c1]
        poly = plume_poly_mask[r0:r1, c0:c1].astype(np.uint8)

        patch_id = f"{scene_id}_{sample_type}_{patch_counter:04d}"
        patch_counter += 1
        out_path = patches_dir / f"{patch_id}.npz"
        np.savez_compressed(
            out_path,
            radiance=rad.astype(np.float32),
            plume_mask=pm,
            plume_poly_mask=poly,
            plume_ppm_m=ppm.astype(np.float16),
            infra_mask=im,
            major_infra_mask=mm,
            valid_mask=v.astype(np.uint8),
            ch4_enh=np.nan_to_num(enh, nan=0.0).astype(np.float16),
        )
        lon, lat = cube.transform * (c0 + half, r0 + half)
        enh_p98 = float(np.nanpercentile(enh[v], 98)) if np.any(v & np.isfinite(enh)) else 0.0
        records.append(
            {
                "patch_id": patch_id,
                "file_path": str(out_path.relative_to(out_dir)),
                "scene_id": scene_id,
                "spatial_block": spatial_block,
                "split": split,
                "sample_type": sample_type,
                "has_plume": int(pm.sum() >= MIN_PLUME_PIXELS),
                "has_infra": int(im.sum() > 0),
                "has_major_infra": int(mm.sum() > 0),
                "plume_pixels": int(pm.sum()),
                "infra_pixels": int(im.sum()),
                "major_infra_pixels": int(mm.sum()),
                "valid_frac": round(vf, 4),
                "max_plume_ppm_m": round(float(ppm.max()), 1),
                "enh_p98_ppm_m": round(enh_p98, 1),
                "row0": int(r0),
                "col0": int(c0),
                "center_lon": round(float(lon), 5),
                "center_lat": round(float(lat), 5),
            }
        )
        used_origins.append((r0, c0))
        return True

    labeled, n_comp = cc_label(plume_mask & valid_mask)
    pos_count = 0
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < MIN_PLUME_PIXELS:
            continue
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        jy = int(rng.integers(-patch_size // 6, patch_size // 6 + 1))
        jx = int(rng.integers(-patch_size // 6, patch_size // 6 + 1))
        r0 = int(np.clip(cy - half + jy, 0, H - patch_size))
        c0 = int(np.clip(cx - half + jx, 0, W - patch_size))
        if not _overlaps(r0, c0, 0.55) and _extract_and_save(r0, c0, "plume"):
            pos_count += 1
        if (ys.max() - ys.min() > patch_size * 0.65) or (xs.max() - xs.min() > patch_size * 0.65):
            far = int(np.argmax((ys - cy) ** 2 + (xs - cx) ** 2))
            r0f = int(np.clip(int(ys[far]) - half, 0, H - patch_size))
            c0f = int(np.clip(int(xs[far]) - half, 0, W - patch_size))
            if not _overlaps(r0f, c0f, 0.5) and _extract_and_save(r0f, c0f, "plume"):
                pos_count += 1

    t_inf = max(3, int(round(max(pos_count, 2) * 1.5)))
    t_bri = max(2, int(round(max(pos_count, 2) * 0.75)))
    t_bg = max(2, int(round(max(pos_count, 2) * 0.75)))

    stride = patch_size // 2
    inf_cands, bri_cands, bg_cands = [], [], []
    for r0 in range(0, H - patch_size + 1, stride):
        for c0 in range(0, W - patch_size + 1, stride):
            r1, c1 = r0 + patch_size, c0 + patch_size
            if np.any(plume_excl[r0:r1, c0:c1]):
                continue
            v = valid_mask[r0:r1, c0:c1]
            if float(v.mean()) < MIN_VALID_PIXEL_FRACTION:
                continue
            ipx = int(infra_mask[r0:r1, c0:c1].sum())
            mpx = int(major_infra_mask[r0:r1, c0:c1].sum())
            esub = enh_grid[r0:r1, c0:c1]
            ev = esub[v & np.isfinite(esub)]
            escore = float(np.percentile(ev, 98)) if ev.size > 0 else 0.0
            bsub = swir_brightness[r0:r1, c0:c1]
            bscore = float(np.nanpercentile(bsub[v], 95)) if np.any(v) else 0.0
            if ipx >= 10:
                inf_cands.append(((2.0 if mpx >= 6 else 1.0) * (max(escore, 0.0) / 250.0 + bscore), r0, c0))
            else:
                bri_cands.append((max(escore, 0.0) / 200.0 + bscore, r0, c0))
                bg_cands.append((r0, c0))

    inf_cands.sort(key=lambda x: x[0], reverse=True)
    bri_cands.sort(key=lambda x: x[0], reverse=True)
    rng.shuffle(bg_cands)

    for cands, target, label in (
        ([(r, c) for _, r, c in inf_cands], t_inf, "hard_neg_infra"),
        ([(r, c) for _, r, c in bri_cands], t_bri, "hard_neg_bright"),
        (bg_cands, t_bg, "background"),
    ):
        added = 0
        for r0, c0 in cands:
            if added >= target:
                break
            if not _overlaps(r0, c0, 0.75) and _extract_and_save(r0, c0, label):
                added += 1

    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(records, indent=2))
    return scene_id, split, len(records), time.time() - t0


def finalize_dataset(out_dir: Path) -> pd.DataFrame:
    """Aggregate per-scene manifests, assert zero spatial leakage, and compute train-only norm stats."""
    manifests = sorted((out_dir / "scene_manifests").glob("*.json"))
    all_records = []
    for m in manifests:
        all_records.extend(json.loads(m.read_text()))
    meta_df = pd.DataFrame(all_records)
    assert not meta_df.empty, f"No scene manifests found in {out_dir / 'scene_manifests'}"

    for col in ("scene_id", "spatial_block"):
        sets = {s: set(meta_df.loc[meta_df["split"] == s, col]) for s in ("train", "val", "test")}
        for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets[s1] & sets[s2]
            assert len(overlap) == 0, f"LEAKAGE in {col} between {s1} and {s2}: {overlap}"

    wavelengths = np.load(out_dir / "wavelengths.npy")
    with open(out_dir / "band_roles.json") as f:
        band_roles = json.load(f)["band_roles"]

    train_df = meta_df[meta_df["split"] == "train"]
    swir_idx = [i for i, r in enumerate(band_roles) if r == "swir_ch4"]
    swir_wl = wavelengths[swir_idx]

    rad_sum = np.zeros(len(wavelengths), dtype=np.float64)
    rad_sq = np.zeros(len(wavelengths), dtype=np.float64)
    cr_sum = np.zeros(len(swir_idx), dtype=np.float64)
    cr_sq = np.zeros(len(swir_idx), dtype=np.float64)
    total_px = 0

    for rel_path in tqdm(train_df["file_path"], desc="Computing train-only norm stats"):
        npz = np.load(out_dir / rel_path)
        rad = npz["radiance"].astype(np.float64)
        valid = npz["valid_mask"].astype(bool)
        if not np.any(valid):
            continue
        vals = rad[:, valid]
        rad_sum += vals.sum(axis=1)
        rad_sq += (vals**2).sum(axis=1)
        cr = compute_continuum_removed_swir(rad[swir_idx].astype(np.float32), swir_wl).astype(np.float64)
        cr_v = cr[:, valid]
        fin = np.all(np.isfinite(cr_v), axis=0)
        if np.any(fin):
            cr_sum += cr_v[:, fin].sum(axis=1)
            cr_sq += (cr_v[:, fin] ** 2).sum(axis=1)
        total_px += int(valid.sum())

    total_px = max(total_px, 1)
    rad_mean = rad_sum / total_px
    rad_std = np.sqrt(np.maximum(rad_sq / total_px - rad_mean**2, 1e-8))
    cr_mean = cr_sum / total_px
    cr_std = np.sqrt(np.maximum(cr_sq / total_px - cr_mean**2, 1e-8))

    stats = {
        "n_train_patches": int(len(train_df)),
        "n_train_pixels": int(total_px),
        "wavelengths_nm": [round(float(w), 3) for w in wavelengths],
        "band_roles": band_roles,
        "radiance_mean": [float(v) for v in rad_mean],
        "radiance_std": [float(v) for v in rad_std],
        "swir_indices": swir_idx,
        "swir_cr_mean": [float(v) for v in cr_mean],
        "swir_cr_std": [float(v) for v in cr_std],
    }
    with open(out_dir / "normalization_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    meta_df.to_parquet(out_dir / "patches_metadata.parquet", index=False)
    meta_df.to_csv(out_dir / "patches_metadata.csv", index=False)

    print(f"\n=== Finalized Global Dataset ({len(meta_df):,} patches across {meta_df['scene_id'].nunique():,} scenes) ===")
    print(pd.crosstab(meta_df["split"], meta_df["sample_type"], margins=True))
    return meta_df


def main():
    load_dotenv(PROJECT_ROOT / ".env")
    p = argparse.ArgumentParser(description="High-throughput AWS us-west-2 S3 streaming preprocessor.")
    p.add_argument("--catalog", default=str(INTERIM_DIR / "global_emit_scenes.csv"))
    p.add_argument("--plumes", default=str(INTERIM_DIR / "global_emit_plumes.csv"))
    p.add_argument("--out-dir", default="/tmp/processed_global")
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=None)
    p.add_argument("--workers", type=int, default=5, help="Parallel worker processes per EC2 node")
    p.add_argument("--road-source", choices=("overture", "overpass"), default="overture")
    p.add_argument("--s3-sync", default=None, help="S3 URI synced periodically & at completion")
    p.add_argument("--finalize", action="store_true", help="Aggregate manifests & compute train-only stats")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.finalize:
        if args.s3_sync:
            subprocess.run(["aws", "s3", "sync", args.s3_sync, str(out_dir), "--region", "us-west-2"], check=True)
        finalize_dataset(out_dir)
        if args.s3_sync:
            subprocess.run(["aws", "s3", "sync", str(out_dir), args.s3_sync, "--region", "us-west-2"], check=True)
        return

    scenes_df = pd.read_csv(args.catalog)
    plumes_df = pd.read_csv(args.plumes)
    subset = scenes_df.iloc[args.start_idx : args.end_idx]

    # Pre-group plume rows by scene_id
    plumes_by_scene = {sid: grp.to_dict("records") for sid, grp in plumes_df.groupby("scene_id")}
    tasks = [
        (row.to_dict(), plumes_by_scene.get(str(row["scene_id"]), []))
        for _, row in subset.iterrows()
    ]

    t0 = time.time()
    n_ok, n_fail, total_patches = 0, 0, 0
    print(f"Starting {len(tasks)} scenes [{args.start_idx}:{args.end_idx}] with {args.workers} workers (roads={args.road_source})...", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process_scene_worker, sdict, pdicts, str(out_dir), args.road_source): sdict["scene_id"]
            for sdict, pdicts in tasks
        }
        for i, fut in enumerate(as_completed(futs), start=1):
            sid = futs[fut]
            try:
                _, split, n_p, dt = fut.result()
                n_ok += 1
                total_patches += n_p
                elapsed_m = (time.time() - t0) / 60.0
                rate = n_ok / max(elapsed_m, 1e-3)
                print(
                    f"[{i:4d}/{len(tasks)}] OK {sid} ({split:5s}) -> {n_p:2d} patches ({dt:.1f}s) | rate={rate:.1f}/min | elapsed={elapsed_m:.1f}m",
                    flush=True,
                )
            except Exception as exc:
                n_fail += 1
                print(f"[{i:4d}/{len(tasks)}] FAIL {sid}: {exc}", flush=True)

            if args.s3_sync and i % 30 == 0:
                print(f"  [SYNC] Syncing {n_ok} scenes ({total_patches} patches) -> {args.s3_sync}...", flush=True)
                subprocess.run(
                    ["aws", "s3", "sync", str(out_dir), args.s3_sync, "--region", "us-west-2", "--quiet"],
                    check=False,
                )

    print(f"\nShard complete: OK={n_ok}, FAIL={n_fail}, total_patches={total_patches}, elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if args.s3_sync:
        subprocess.run(["aws", "s3", "sync", str(out_dir), args.s3_sync, "--region", "us-west-2"], check=True)


if __name__ == "__main__":
    main()
