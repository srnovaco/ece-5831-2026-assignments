"""Framework-agnostic & PyTorch-ready dataset loader for preprocessed MELIS patches.

Supports BOTH:
  - Pixel-level segmentation (`task="segmentation"`): returns `(x, plume_mask, valid_mask, infra_mask)`
  - Patch-level classification fallback (`task="classification"`): returns `(x, has_plume)`

Note: PyTorch is imported lazily inside `MelisTorchDataset` so data preprocessing works without torch installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from melis.config import PROCESSED_DIR
from melis.emit_io import compute_beer_lambert_residual, compute_continuum_removed_swir


class MelisPatchReader:
    """Lightweight NumPy reader for preprocessed MELIS `.npz` patches."""

    def __init__(
        self,
        processed_dir: str | Path = PROCESSED_DIR,
        split: str = "train",
        representation: str = "swir_cr_plus_ctx",
        normalize: bool = True,
    ):
        """Initialize reader.

        Args:
            processed_dir: Path to `data/processed`.
            split: One of `"train"`, `"val"`, `"test"`, or `"all"`.
            representation: Spectral input mode:
                - `"swir_cr_plus_ctx"`: Standardized VIS/NIR context bands + standardized
                  continuum-removed SWIR bands (recommended: isolates CH4 absorption depth
                  while retaining spatial context for roads/infrastructure).
                - `"swir_cr_only"`: Standardized continuum-removed SWIR (2100-2480 nm) only.
                - `"raw_radiance"`: Standardized calibrated radiance across all selected bands.
            normalize: Whether to apply train-split-only z-score standardization.
        """
        self.processed_dir = Path(processed_dir)
        self.representation = representation
        self.normalize = normalize

        meta = pd.read_parquet(self.processed_dir / "patches_metadata.parquet")
        if split != "all":
            meta = meta[meta["split"] == split].reset_index(drop=True)
        self.meta = meta

        with open(self.processed_dir / "normalization_stats.json") as f:
            stats = json.load(f)

        self.wavelengths = np.array(stats["wavelengths_nm"], dtype=np.float32)
        self.band_roles = stats["band_roles"]
        self.ctx_idx = [i for i, r in enumerate(self.band_roles) if r == "context"]
        self.swir_idx = stats["swir_indices"]
        self.swir_wavelengths = self.wavelengths[self.swir_idx]

        self.rad_mean = np.array(stats["radiance_mean"], dtype=np.float32)[:, None, None]
        self.rad_std = np.array(stats["radiance_std"], dtype=np.float32)[:, None, None]
        self.cr_mean = np.array(stats["swir_cr_mean"], dtype=np.float32)[:, None, None]
        self.cr_std = np.array(stats["swir_cr_std"], dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.meta)

    def get_item_numpy(self, idx: int) -> dict[str, np.ndarray | int | str]:
        row = self.meta.iloc[idx]
        npz = np.load(self.processed_dir / row["file_path"])
        rad = npz["radiance"].astype(np.float32)  # (C, H, W)

        if self.representation == "raw_radiance":
            x = (rad - self.rad_mean) / self.rad_std if self.normalize else rad
        elif self.representation == "swir_cr_only":
            cr = compute_continuum_removed_swir(rad[self.swir_idx], self.swir_wavelengths)
            cr = np.nan_to_num(cr, nan=1.0)
            x = (cr - self.cr_mean) / self.cr_std if self.normalize else cr
        elif self.representation == "swir_cr_plus_ctx":
            ctx = rad[self.ctx_idx]
            if self.normalize:
                ctx = (ctx - self.rad_mean[self.ctx_idx]) / self.rad_std[self.ctx_idx]
            cr = compute_continuum_removed_swir(rad[self.swir_idx], self.swir_wavelengths)
            cr = np.nan_to_num(cr, nan=1.0)
            if self.normalize:
                cr = (cr - self.cr_mean) / self.cr_std
            x = np.concatenate([ctx, cr], axis=0)
        elif self.representation == "beer_lambert_plus_ctx":
            valid = npz["valid_mask"].astype(bool)
            # Patch-level standardized VIS/NIR context (spatial morphology & linear road edges)
            ctx = rad[self.ctx_idx].copy()
            for k in range(ctx.shape[0]):
                vals = ctx[k][valid] if np.any(valid) else ctx[k].ravel()
                med = float(np.median(vals))
                iqr = float(np.percentile(vals, 90) - np.percentile(vals, 10))
                ctx[k] = np.clip((ctx[k] - med) / max(iqr * 0.5, 1e-4), -5.0, 5.0)
            # Physics-informed Beer-Lambert narrowband SWIR optical depth residual
            bl = compute_beer_lambert_residual(rad[self.swir_idx], self.swir_wavelengths, valid_mask=valid, poly_degree=2)
            # Scale ~0.01-0.05 log-optical-depth residuals to O(1) while preserving relative band depths
            bl = np.clip(bl / 0.015, -6.0, 6.0)
            x = np.concatenate([ctx, bl], axis=0)
        else:
            raise ValueError(f"Unknown representation: {self.representation}")

        return {
            "x": x.astype(np.float32),
            "plume_mask": npz["plume_mask"].astype(np.uint8),
            "infra_mask": npz["infra_mask"].astype(np.uint8),
            "valid_mask": npz["valid_mask"].astype(np.uint8),
            "has_plume": int(row["has_plume"]),
            "sample_type": str(row["sample_type"]),
            "patch_id": str(row["patch_id"]),
        }


def build_torch_dataset(
    processed_dir: str | Path = PROCESSED_DIR,
    split: str = "train",
    task: str = "segmentation",
    representation: str = "swir_cr_plus_ctx",
    augment: bool = False,
):
    """Create a PyTorch Dataset instance (lazy torch import).

    Args:
        task: `"segmentation"` (pixel-level masks) or `"classification"` (patch-level binary label).
        augment: Random 90-deg rotations & H/V flips (preserves spectral axis & spatial morphology).
    """
    import torch
    from torch.utils.data import Dataset

    reader = MelisPatchReader(processed_dir=processed_dir, split=split, representation=representation)

    class _MelisTorchDataset(Dataset):
        def __len__(self):
            return len(reader)

        def __getitem__(self, idx: int):
            item = reader.get_item_numpy(idx)
            x = item["x"]
            pm = item["plume_mask"]
            im = item["infra_mask"]
            vm = item["valid_mask"]

            if augment:
                k = int(np.random.randint(0, 4))
                if k:
                    x = np.rot90(x, k=k, axes=(1, 2)).copy()
                    pm = np.rot90(pm, k=k, axes=(0, 1)).copy()
                    im = np.rot90(im, k=k, axes=(0, 1)).copy()
                    vm = np.rot90(vm, k=k, axes=(0, 1)).copy()
                if np.random.rand() < 0.5:
                    x = np.flip(x, axis=2).copy()
                    pm = np.flip(pm, axis=1).copy()
                    im = np.flip(im, axis=1).copy()
                    vm = np.flip(vm, axis=1).copy()
                if np.random.rand() < 0.5:
                    x = np.flip(x, axis=1).copy()
                    pm = np.flip(pm, axis=0).copy()
                    im = np.flip(im, axis=0).copy()
                    vm = np.flip(vm, axis=0).copy()

            x_t = torch.from_numpy(x)
            if task == "classification":
                return x_t, torch.tensor(item["has_plume"], dtype=torch.float32)

            return {
                "x": x_t,
                "plume_mask": torch.from_numpy(pm.astype(np.float32)),
                "infra_mask": torch.from_numpy(im.astype(np.float32)),
                "valid_mask": torch.from_numpy(vm.astype(np.float32)),
                "has_plume": torch.tensor(item["has_plume"], dtype=torch.float32),
                "sample_type": item["sample_type"],
                "patch_id": item["patch_id"],
            }

    return _MelisTorchDataset()
