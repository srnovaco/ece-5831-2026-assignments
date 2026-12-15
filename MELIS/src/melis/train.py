"""Training, evaluation, and benchmark utilities for MELIS hyperspectral methane segmentation (v2).

Evaluates models on both:
  - Pixel-level metrics: Plume IoU, F1/Dice, Precision, Recall, PR-AUC, Pixel Accuracy,
                         Balanced Accuracy, and Linear Infrastructure FPR (FPR_infra)
  - Patch-level metrics: Patch ROC-AUC, Patch Accuracy, Patch Balanced Accuracy, Patch F1,
                         and Hard-Negative Linear Infrastructure False-Alarm Rate (Patch_FAR_infra)
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from melis.config import PLOTS_DIR, PROCESSED_DIR, PROJECT_ROOT, RANDOM_SEED
from melis.dataset import MelisPatchReader
from melis.models import build_model, count_parameters


def seed_everything(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class InMemoryMelisDataset(Dataset):
    """Preloads all preprocessed patches for a split into RAM for zero-I/O training."""

    def __init__(
        self,
        split: str,
        processed_dir: Path = PROCESSED_DIR,
        representation: str = "beer_lambert_plus_ctx",
        augment: bool = False,
    ):
        self.augment = augment
        reader = MelisPatchReader(processed_dir=processed_dir, split=split, representation=representation)
        self.items = [reader.get_item_numpy(i) for i in range(len(reader))]
        self.meta = reader.meta.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        x = item["x"]
        pm = item["plume_mask"]
        im = item["infra_mask"]
        vm = item["valid_mask"]

        if self.augment:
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
            # Mild Gaussian sensor noise regularization
            if np.random.rand() < 0.5:
                x = (x + np.random.normal(0.0, 0.05, size=x.shape)).astype(np.float32)

        return {
            "x": torch.from_numpy(x.copy()),
            "plume_mask": torch.from_numpy(pm.astype(np.float32)),
            "infra_mask": torch.from_numpy(im.astype(np.float32)),
            "valid_mask": torch.from_numpy(vm.astype(np.float32)),
            "has_plume": int(item["has_plume"]),
            "sample_type": item["sample_type"],
            "patch_id": item["patch_id"],
        }


class DiskMelisDataset(Dataset):
    """Streams preprocessed patches lazily from fast local NVMe SSD (for 10,000+ global patches)."""

    def __init__(
        self,
        split: str,
        processed_dir: Path = PROCESSED_DIR,
        representation: str = "beer_lambert_plus_ctx",
        augment: bool = False,
    ):
        self.augment = augment
        self.reader = MelisPatchReader(processed_dir=processed_dir, split=split, representation=representation)
        self.meta = self.reader.meta.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, idx: int) -> dict:
        item = self.reader.get_item_numpy(idx)
        x = item["x"]
        pm = item["plume_mask"]
        im = item["infra_mask"]
        vm = item["valid_mask"]

        if self.augment:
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
            if np.random.rand() < 0.5:
                x = (x + np.random.normal(0.0, 0.05, size=x.shape)).astype(np.float32)

        return {
            "x": torch.from_numpy(x.copy()),
            "plume_mask": torch.from_numpy(pm.astype(np.float32)),
            "infra_mask": torch.from_numpy(im.astype(np.float32)),
            "valid_mask": torch.from_numpy(vm.astype(np.float32)),
            "has_plume": int(item["has_plume"]),
            "sample_type": item["sample_type"],
            "patch_id": item["patch_id"],
        }


def _cache_worker_chunk(
    processed_dir_str: str,
    split: str,
    representation: str,
    indices: list[int],
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Worker process that reads a chunk of .npz patches and computes spectral features."""
    reader = MelisPatchReader(
        processed_dir=Path(processed_dir_str),
        split=split,
        representation=representation,
    )
    first = reader.get_item_numpy(indices[0])
    c, h, w = first["x"].shape
    n = len(indices)
    x_buf = np.empty((n, c, h, w), dtype=np.float16)
    m_buf = np.empty((n, 3, h, w), dtype=np.uint8)
    for k, idx in enumerate(indices):
        item = first if k == 0 else reader.get_item_numpy(idx)
        x_buf[k] = item["x"].astype(np.float16)
        m_buf[k, 0] = item["plume_mask"].astype(np.uint8)
        m_buf[k, 1] = item["infra_mask"].astype(np.uint8)
        m_buf[k, 2] = item["valid_mask"].astype(np.uint8)
    return indices, x_buf, m_buf


def ensure_memmap_cache(
    processed_dir: Path,
    cache_root: Path,
    split: str,
    representation: str,
    build_workers: int = 4,
) -> Path:
    """Build (or reuse) an uncompressed float16 NVMe memmap cache for a (split, representation)."""
    split_dir = cache_root / representation / split
    done_flag = split_dir / ".done"
    if done_flag.exists():
        return split_dir

    split_dir.mkdir(parents=True, exist_ok=True)
    reader = MelisPatchReader(processed_dir=processed_dir, split=split, representation=representation)
    n = len(reader)
    sample = reader.get_item_numpy(0)
    c, h, w = sample["x"].shape

    x_path = split_dir / "x.npy"
    m_path = split_dir / "masks.npy"
    x_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float16, shape=(n, c, h, w))
    m_mm = np.lib.format.open_memmap(m_path, mode="w+", dtype=np.uint8, shape=(n, 3, h, w))

    t0 = time.time()
    chunk_size = 128
    chunks = [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)]
    print(
        f"  [CACHE] Building NVMe memmap for {representation}/{split} ({n:,} patches, "
        f"{n * c * h * w * 2 / 1e9:.2f} GB) with {build_workers} workers ...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=build_workers) as pool:
        futs = [
            pool.submit(_cache_worker_chunk, str(processed_dir), split, representation, ch)
            for ch in chunks
        ]
        done_n = 0
        for fut in as_completed(futs):
            idxs, xb, mb = fut.result()
            i0, i1 = idxs[0], idxs[-1] + 1
            x_mm[i0:i1] = xb
            m_mm[i0:i1] = mb
            del xb, mb
            done_n += len(idxs)
            if done_n % 4096 < chunk_size or done_n == n:
                print(
                    f"    [CACHE] {representation}/{split}: {done_n:,}/{n:,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    x_mm.flush()
    m_mm.flush()
    del x_mm, m_mm
    done_flag.write_text(f"n={n}\n")
    print(f"  [CACHE] Finished {representation}/{split} in {time.time() - t0:.1f}s", flush=True)
    return split_dir


class MemmapMelisDataset(Dataset):
    """Zero-decompression NVMe memmap dataset (~100x faster than per-epoch .npz + Beer-Lambert)."""

    def __init__(
        self,
        split: str,
        processed_dir: Path = PROCESSED_DIR,
        cache_root: Path = Path("/opt/dlami/nvme/cache"),
        representation: str = "beer_lambert_plus_ctx",
        augment: bool = False,
        build_workers: int = 4,
    ):
        self.augment = augment
        reader = MelisPatchReader(processed_dir=processed_dir, split=split, representation=representation)
        self.meta = reader.meta.reset_index(drop=True)
        self.has_plume = self.meta["has_plume"].to_numpy(dtype=np.int64)
        self.sample_types = self.meta["sample_type"].astype(str).to_list()
        self.patch_ids = self.meta["patch_id"].astype(str).to_list()

        split_dir = ensure_memmap_cache(
            processed_dir=processed_dir,
            cache_root=cache_root,
            split=split,
            representation=representation,
            build_workers=build_workers,
        )
        self.x_path = split_dir / "x.npy"
        self.m_path = split_dir / "masks.npy"
        self._x_mm = None
        self._m_mm = None

    def _ensure_open(self) -> None:
        if self._x_mm is None:
            self._x_mm = np.load(self.x_path, mmap_mode="r")
            self._m_mm = np.load(self.m_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict:
        self._ensure_open()
        x = np.array(self._x_mm[idx], dtype=np.float32, copy=True)
        masks = self._m_mm[idx]
        pm = np.array(masks[0], dtype=np.float32, copy=True)
        im = np.array(masks[1], dtype=np.float32, copy=True)
        vm = np.array(masks[2], dtype=np.float32, copy=True)

        if self.augment:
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
            if np.random.rand() < 0.5:
                x = (x + np.random.normal(0.0, 0.05, size=x.shape)).astype(np.float32)

        return {
            "x": torch.from_numpy(x),
            "plume_mask": torch.from_numpy(pm),
            "infra_mask": torch.from_numpy(im),
            "valid_mask": torch.from_numpy(vm),
            "has_plume": int(self.has_plume[idx]),
            "sample_type": self.sample_types[idx],
            "patch_id": self.patch_ids[idx],
        }


class MaskedFocalDiceLoss(nn.Module):
    """Combined Focal BCE + Soft Dice loss over valid pixels, with optional linear-infra FP weighting."""

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        dice_weight: float = 0.5,
        infra_fp_weight: float = 1.0,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.infra_fp_weight = infra_fp_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
        infra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = logits.squeeze(1)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce

        pix_w = valid
        if infra is not None and self.infra_fp_weight > 1.0:
            # Upweight non-plume linear infrastructure pixels to specifically suppress road false alarms
            infra_neg = (infra > 0.5) & (targets < 0.5)
            pix_w = valid * torch.where(infra_neg, self.infra_fp_weight, 1.0)
        focal_loss = (focal * pix_w).sum() / pix_w.sum().clamp(min=1.0)

        p_v = probs * valid
        t_v = targets * valid
        inter = (p_v * t_v).sum()
        denom = p_v.sum() + t_v.sum()
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - self.dice_weight) * focal_loss + self.dice_weight * dice_loss


@torch.no_grad()
def predict_split(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_probs, all_targets, all_valid, all_infra = [], [], [], []
    all_has_plume, all_types, all_ids = [], [], []
    use_amp = device.type == "cuda"

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).squeeze(1)
        probs = torch.sigmoid(logits.float()).cpu().numpy()

        all_probs.append(probs)
        all_targets.append(batch["plume_mask"].numpy())
        all_valid.append(batch["valid_mask"].numpy())
        all_infra.append(batch["infra_mask"].numpy())
        all_has_plume.extend(int(v) for v in batch["has_plume"])
        all_types.extend(batch["sample_type"])
        all_ids.extend(batch["patch_id"])

    return {
        "probs": np.concatenate(all_probs, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
        "valid": np.concatenate(all_valid, axis=0),
        "infra": np.concatenate(all_infra, axis=0),
        "has_plume": np.array(all_has_plume, dtype=np.int64),
        "sample_types": np.array(all_types),
        "patch_ids": np.array(all_ids),
    }


def _patch_scores_from_probs(probs: np.ndarray, valid: np.ndarray, top_k: int = 24) -> np.ndarray:
    """Compute patch-level plume confidence as the mean of the top-k valid pixel probabilities."""
    n = probs.shape[0]
    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        pv = probs[i][valid[i] > 0.5]
        if pv.size > 0:
            k = min(top_k, pv.size)
            scores[i] = float(np.mean(np.partition(pv, -k)[-k:]))
    return scores


def compute_metrics(preds: dict, threshold: float = 0.5, patch_threshold: float | None = None) -> dict:
    probs = preds["probs"]
    targets = preds["targets"] > 0.5
    valid = preds["valid"] > 0.5
    infra = preds["infra"] > 0.5

    p_v = probs[valid]
    t_v = targets[valid]
    pred_bin = p_v >= threshold

    tp = int(np.sum(pred_bin & t_v))
    fp = int(np.sum(pred_bin & ~t_v))
    fn = int(np.sum(~pred_bin & t_v))
    tn = int(np.sum(~pred_bin & ~t_v))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    pixel_acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    pixel_bal_acc = 0.5 * (recall + specificity)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    pr_auc = float(average_precision_score(t_v.astype(np.uint8), p_v)) if np.any(t_v) else 0.0

    infra_neg_mask = valid & infra & ~targets
    fpr_infra = float(np.mean(probs[infra_neg_mask] >= threshold)) if np.any(infra_neg_mask) else 0.0
    neg_mask = valid & ~targets
    fpr_all_neg = float(np.mean(probs[neg_mask] >= threshold)) if np.any(neg_mask) else 0.0

    # Patch-level detection metrics using calibrated top-k probability score
    patch_scores = _patch_scores_from_probs(probs, preds["valid"], top_k=24)
    y_patch = preds["has_plume"]
    p_th = threshold if patch_threshold is None else patch_threshold
    pred_patch = (patch_scores >= p_th).astype(np.int64)

    p_tp = int(np.sum((pred_patch == 1) & (y_patch == 1)))
    p_fp = int(np.sum((pred_patch == 1) & (y_patch == 0)))
    p_fn = int(np.sum((pred_patch == 0) & (y_patch == 1)))
    p_tn = int(np.sum((pred_patch == 0) & (y_patch == 0)))

    patch_acc = (p_tp + p_tn) / max(len(y_patch), 1)
    patch_rec = p_tp / max(p_tp + p_fn, 1)
    patch_spec = p_tn / max(p_tn + p_fp, 1)
    patch_bal_acc = 0.5 * (patch_rec + patch_spec)
    patch_f1 = 2 * p_tp / max(2 * p_tp + p_fp + p_fn, 1)
    patch_roc_auc = float(roc_auc_score(y_patch, patch_scores)) if len(np.unique(y_patch)) == 2 else 0.0

    infra_patches = preds["sample_types"] == "hard_neg_infra"
    patch_far_infra = float(np.mean(pred_patch[infra_patches] == 1)) if np.any(infra_patches) else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "patch_threshold": round(float(p_th), 3),
        "pixel_acc_pct": round(float(pixel_acc * 100.0), 2),
        "pixel_bal_acc_pct": round(float(pixel_bal_acc * 100.0), 2),
        "pixel_iou": round(float(iou), 4),
        "pixel_f1": round(float(f1), 4),
        "pixel_precision": round(float(precision), 4),
        "pixel_recall": round(float(recall), 4),
        "pixel_pr_auc": round(float(pr_auc), 4),
        "fpr_infra_pct": round(float(fpr_infra * 100.0), 2),
        "fpr_all_neg_pct": round(float(fpr_all_neg * 100.0), 2),
        "patch_acc_pct": round(float(patch_acc * 100.0), 2),
        "patch_bal_acc_pct": round(float(patch_bal_acc * 100.0), 2),
        "patch_roc_auc": round(float(patch_roc_auc), 4),
        "patch_f1": round(float(patch_f1), 4),
        "patch_far_infra_pct": round(float(patch_far_infra * 100.0), 1),
    }


def tune_thresholds(val_preds: dict) -> tuple[float, float]:
    """Tune pixel-level threshold (max val Pixel F1) and patch-level threshold (max val Patch F1)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.85, 27):
        m = compute_metrics(val_preds, threshold=float(t))
        if m["pixel_f1"] > best_f1:
            best_f1 = m["pixel_f1"]
            best_t = float(t)

    best_pt, best_pf1 = 0.5, -1.0
    for pt in np.linspace(0.20, 0.90, 29):
        m = compute_metrics(val_preds, threshold=best_t, patch_threshold=float(pt))
        if m["patch_f1"] > best_pf1:
            best_pf1 = m["patch_f1"]
            best_pt = float(pt)

    return best_t, best_pt


def train_one_model(
    model_name: str,
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    out_dir: Path,
    epochs: int = 55,
    batch_size: int = 16,
    lr: float = 7e-4,
    weight_decay: float = 1e-2,
    patience: int = 16,
    base_ch: int = 16,
    aux_weight: float = 0.35,
    infra_fp_weight: float = 1.0,
    num_workers: int = 0,
    seed: int = RANDOM_SEED,
) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    pin_mem = device.type == "cuda"

    model = build_model(model_name, base_ch=base_ch, dropout=0.25).to(device)
    n_params = count_parameters(model)
    criterion = MaskedFocalDiceLoss(alpha=0.75, gamma=2.0, dice_weight=0.5, infra_fp_weight=infra_fp_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    persist = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False,
        num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{model_name}_best.pt"

    history = []
    best_val_score = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.time()

    print(f"\n=== Training {model_name} ({n_params:,} params) on {device} (AMP bf16={use_amp}) for up to {epochs} epochs ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=pin_mem)
            pm = batch["plume_mask"].to(device, non_blocking=pin_mem)
            vm = batch["valid_mask"].to(device, non_blocking=pin_mem)
            im = batch["infra_mask"].to(device, non_blocking=pin_mem)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if model_name == "spectral_spatial_hybrid":
                    logits, aux_logits = model(x, return_aux=True)
                    loss = criterion(logits, pm, vm, im) + aux_weight * criterion(aux_logits, pm, vm, im)
                else:
                    logits = model(x)
                    loss = criterion(logits, pm, vm, im)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)

        val_preds = predict_split(model, val_loader, device)
        val_m = compute_metrics(val_preds, threshold=0.5)
        val_score = 0.55 * val_m["pixel_pr_auc"] + 0.45 * val_m["pixel_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_pixel_f1": val_m["pixel_f1"],
                "val_pixel_iou": val_m["pixel_iou"],
                "val_pr_auc": val_m["pixel_pr_auc"],
                "val_fpr_infra_pct": val_m["fpr_infra_pct"],
            }
        )

        if val_score > best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "model_name": model_name}, ckpt_path)
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            elapsed = time.time() - t_start
            marker = " *" if epochs_no_improve == 0 else ""
            print(
                f"  Epoch {epoch:2d}/{epochs} | loss={train_loss:.4f} | val_F1={val_m['pixel_f1']:.4f} "
                f"| val_IoU={val_m['pixel_iou']:.4f} | val_PR-AUC={val_m['pixel_pr_auc']:.4f} "
                f"| val_FPR_infra={val_m['fpr_infra_pct']:.2f}% | {elapsed:.0f}s{marker}",
                flush=True,
            )

        if epochs_no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).", flush=True)
            break

    train_secs = round(time.time() - t_start, 1)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    val_preds = predict_split(model, val_loader, device)
    best_t, best_pt = tune_thresholds(val_preds)
    val_metrics = compute_metrics(val_preds, threshold=best_t, patch_threshold=best_pt)

    test_preds = predict_split(model, test_loader, device)
    test_metrics = compute_metrics(test_preds, threshold=best_t, patch_threshold=best_pt)

    print(
        f"  [TEST {model_name}] IoU={test_metrics['pixel_iou']:.4f} | F1={test_metrics['pixel_f1']:.4f} "
        f"| PR-AUC={test_metrics['pixel_pr_auc']:.4f} | PxBalAcc={test_metrics['pixel_bal_acc_pct']:.1f}% "
        f"| FPR_infra={test_metrics['fpr_infra_pct']:.2f}% | PatchAcc={test_metrics['patch_acc_pct']:.1f}% "
        f"| PatchROC={test_metrics['patch_roc_auc']:.4f} | PatchFAR_infra={test_metrics['patch_far_infra_pct']:.1f}%",
        flush=True,
    )

    return {
        "model_name": model_name,
        "params": n_params,
        "device": str(device),
        "best_epoch": best_epoch,
        "train_seconds": train_secs,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "test_preds": test_preds,
    }


def plot_training_curves(results: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    colors = {
        "multispectral_unet": "#ff7f0e",
        "hyperspectral_2d_unet": "#1f77b4",
        "spectral_spatial_hybrid": "#d62728",
    }
    labels = {
        "multispectral_unet": "Baseline A: Multispectral 2D U-Net",
        "hyperspectral_2d_unet": "Baseline B: Hyperspectral 2D U-Net",
        "spectral_spatial_hybrid": "Proposed: Beer-Lambert Spectral-Spatial Hybrid",
    }

    for name, res in results.items():
        hist = pd.DataFrame(res["history"])
        c = colors.get(name, "black")
        lbl = labels.get(name, name)
        axes[0].plot(hist["epoch"], hist["train_loss"], label=lbl, color=c, linewidth=2)
        axes[1].plot(hist["epoch"], hist["val_pr_auc"], label=lbl, color=c, linewidth=2)
        axes[2].plot(hist["epoch"], hist["val_fpr_infra_pct"], label=lbl, color=c, linewidth=2)

    axes[0].set_title("Training Loss (Focal + Dice)")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Validation Pixel PR-AUC (Higher = Better)")
    axes[1].set_ylabel("PR-AUC")
    axes[2].set_title("Validation Linear-Infra FPR % (Lower = Better)")
    axes[2].set_ylabel("FPR on Road Pixels (%)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("MELIS Training Dynamics (Beer-Lambert Spectral Residuals)", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_qualitative_comparison(
    results: dict[str, dict],
    test_meta: pd.DataFrame,
    out_path: Path,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    with open(processed_dir / "band_roles.json") as f:
        band_roles = json.load(f)["band_roles"]
    ctx_idx = [i for i, r in enumerate(band_roles) if r == "context"]

    def _rgb(rad):
        rgb = np.stack([rad[ctx_idx[2]], rad[ctx_idx[1]], rad[ctx_idx[0]]], axis=-1)
        out = np.zeros_like(rgb, dtype=np.float32)
        for ch in range(3):
            lo, hi = np.nanpercentile(rgb[..., ch], [2, 98])
            out[..., ch] = np.clip((rgb[..., ch] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return out

    plumes = test_meta[test_meta["sample_type"] == "plume"].sort_values("plume_pixels", ascending=False)
    mid_plumes = plumes[(plumes["plume_pixels"] >= 100) & (plumes["plume_pixels"] <= 900)]
    pick_plumes = (mid_plumes if len(mid_plumes) >= 2 else plumes).head(2)
    pick_infra = test_meta[test_meta["sample_type"] == "hard_neg_infra"].sort_values("enh_p98_ppm_m", ascending=False).head(2)
    picks = pd.concat([pick_plumes, pick_infra], ignore_index=True)

    model_order = ["multispectral_unet", "hyperspectral_2d_unet", "spectral_spatial_hybrid"]
    col_titles = [
        "RGB Composite",
        "L2B CH4 Enh\n(Matched Filter)",
        "GT Plume Mask\n(Red) + OSM Roads",
        "Baseline A:\nMultispectral",
        "Baseline B:\n2D Hyperspectral",
        "Proposed v2:\nSpectral-Spatial",
    ]

    fig, axes = plt.subplots(len(picks), 6, figsize=(18, 3.1 * len(picks)), constrained_layout=True)
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=10.5, fontweight="bold")

    ref_ids = results[model_order[0]]["test_preds"]["patch_ids"].tolist()

    for r, row in picks.iterrows():
        idx = ref_ids.index(row["patch_id"])
        npz = np.load(processed_dir / row["file_path"])
        rgb = _rgb(npz["radiance"])
        enh = npz["ch4_enh"].astype(np.float32)
        gt = npz["plume_mask"].astype(np.float32)
        infra = npz["infra_mask"].astype(np.float32)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(
            f"{row['sample_type']}\nplume={int(row['plume_pixels'])}px\ninfra={int(row['infra_pixels'])}px",
            fontsize=9,
        )
        axes[r, 1].imshow(enh, cmap="inferno", vmin=-100, vmax=600)

        overlay = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.float32)
        overlay[..., 0] = np.clip(gt, 0, 1)
        overlay[..., 2] = np.clip(infra * 0.9, 0, 1)
        overlay[..., 1] = np.clip(infra * 0.4, 0, 1)
        axes[r, 2].imshow(overlay)

        for m_i, m_name in enumerate(model_order):
            prob = results[m_name]["test_preds"]["probs"][idx]
            axes[r, 3 + m_i].imshow(prob, cmap="magma", vmin=0.0, vmax=1.0)

        for c in range(6):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle("MELIS v2 Held-Out Test Comparison — Plumes vs. Linear Infrastructure False Positives", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_benchmark(
    epochs: int = 55,
    batch_size: int = 16,
    base_ch: int = 16,
    run_name: str = "benchmark_v2",
    processed_dir: Path = PROCESSED_DIR,
    infra_fp_weight: float = 1.0,
    disk_stream: bool = False,
    nvme_cache: Path | None = None,
    num_workers: int = 0,
) -> pd.DataFrame:
    """Train and evaluate all 3 benchmark models with Beer-Lambert physics-informed preprocessing."""
    processed_dir = Path(processed_dir)
    out_dir = PROJECT_ROOT / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    if nvme_cache is not None:
        cache_root = Path(nvme_cache)
        bw = max(num_workers, 4)
        print(f"Preparing NVMe memmap cache at {cache_root} from {processed_dir} ...", flush=True)
        ms_train = MemmapMelisDataset("train", processed_dir=processed_dir, cache_root=cache_root, representation="swir_cr_plus_ctx", augment=True, build_workers=bw)
        ms_val = MemmapMelisDataset("val", processed_dir=processed_dir, cache_root=cache_root, representation="swir_cr_plus_ctx", augment=False, build_workers=bw)
        ms_test = MemmapMelisDataset("test", processed_dir=processed_dir, cache_root=cache_root, representation="swir_cr_plus_ctx", augment=False, build_workers=bw)

        hs_train = MemmapMelisDataset("train", processed_dir=processed_dir, cache_root=cache_root, representation="beer_lambert_plus_ctx", augment=True, build_workers=bw)
        hs_val = MemmapMelisDataset("val", processed_dir=processed_dir, cache_root=cache_root, representation="beer_lambert_plus_ctx", augment=False, build_workers=bw)
        hs_test = MemmapMelisDataset("test", processed_dir=processed_dir, cache_root=cache_root, representation="beer_lambert_plus_ctx", augment=False, build_workers=bw)
    else:
        ds_cls = DiskMelisDataset if disk_stream else InMemoryMelisDataset
        mode_lbl = "streaming from NVMe disk" if disk_stream else "preloading into RAM"
        print(f"Preparing splits ({mode_lbl}) from {processed_dir} ...", flush=True)

        ms_train = ds_cls("train", processed_dir=processed_dir, representation="swir_cr_plus_ctx", augment=True)
        ms_val = ds_cls("val", processed_dir=processed_dir, representation="swir_cr_plus_ctx", augment=False)
        ms_test = ds_cls("test", processed_dir=processed_dir, representation="swir_cr_plus_ctx", augment=False)

        hs_train = ds_cls("train", processed_dir=processed_dir, representation="beer_lambert_plus_ctx", augment=True)
        hs_val = ds_cls("val", processed_dir=processed_dir, representation="beer_lambert_plus_ctx", augment=False)
        hs_test = ds_cls("test", processed_dir=processed_dir, representation="beer_lambert_plus_ctx", augment=False)
    print(f"Loaded: train={len(hs_train):,}, val={len(hs_val):,}, test={len(hs_test):,}", flush=True)

    model_specs = [
        ("multispectral_unet", ms_train, ms_val, ms_test),
        ("hyperspectral_2d_unet", hs_train, hs_val, hs_test),
        ("spectral_spatial_hybrid", hs_train, hs_val, hs_test),
    ]
    results: dict[str, dict] = {}
    summary_rows = []

    for m_name, tr, va, te in model_specs:
        res = train_one_model(
            model_name=m_name,
            train_ds=tr,
            val_ds=va,
            test_ds=te,
            out_dir=out_dir,
            epochs=epochs,
            batch_size=batch_size,
            base_ch=base_ch,
            infra_fp_weight=infra_fp_weight,
            num_workers=num_workers,
        )
        results[m_name] = res
        row = {"model": m_name, "params": res["params"], "best_epoch": res["best_epoch"], "train_sec": res["train_seconds"]}
        row.update({f"test_{k}": v for k, v in res["test_metrics"].items()})
        row.update({f"val_{k}": v for k, v in res["val_metrics"].items()})
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    json_report = {k: {kk: vv for kk, vv in v.items() if kk != "test_preds"} for k, v in results.items()}
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(json_report, f, indent=2)

    plot_training_curves(results, PLOTS_DIR / f"{run_name}_training_curves.png")
    plot_qualitative_comparison(
        results, hs_test.meta, PLOTS_DIR / f"{run_name}_test_predictions.png", processed_dir=processed_dir
    )

    print(f"\n=== Final Held-Out Test Set Summary ({run_name}) ===", flush=True)
    cols = [
        "model",
        "params",
        "test_pixel_iou",
        "test_pixel_f1",
        "test_pixel_pr_auc",
        "test_pixel_bal_acc_pct",
        "test_fpr_infra_pct",
        "test_patch_acc_pct",
        "test_patch_roc_auc",
        "test_patch_far_infra_pct",
    ]
    print(summary_df[cols].to_string(index=False), flush=True)
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark MELIS methane segmentation models.")
    parser.add_argument("--data-dir", default=str(PROCESSED_DIR), help="Processed dataset directory")
    parser.add_argument("--run-name", default="aws_global_v1", help="Output run folder name under outputs/")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--base-ch", type=int, default=24, help="U-Net base channels (16 for 56 scenes, 24-32 for global)")
    parser.add_argument("--infra-fp-weight", type=float, default=1.5, help="Penalty weight on non-plume road pixels")
    parser.add_argument("--disk-stream", action="store_true", help="Stream patches lazily from NVMe SSD instead of RAM")
    parser.add_argument("--nvme-cache", default=None, help="Directory on fast NVMe SSD for float16 memmap pre-cache")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    run_benchmark(
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_ch=args.base_ch,
        run_name=args.run_name,
        processed_dir=Path(args.data_dir),
        infra_fp_weight=args.infra_fp_weight,
        disk_stream=args.disk_stream,
        nvme_cache=Path(args.nvme_cache) if args.nvme_cache else None,
        num_workers=args.num_workers,
    )
