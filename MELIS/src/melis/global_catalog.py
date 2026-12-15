"""Global NASA EMIT Methane Plume Catalog Discovery, Cross-Product Pairing & Spatial Splitting.

Discovers ALL confirmed EMITL2BCH4PLM v002 methane plume complexes globally (~3,600+ plumes),
pairs each plume to its parent EMITL1BRAD v001, EMITL2BCH4ENH v002, and EMITL2A_MASK v001
(capturing both external HTTPS URLs and direct AWS us-west-2 s3:// URIs), and assigns
leak-free spatially blocked train / val / test splits (70 / 15 / 15) across global 1.0-deg blocks.

Usage:
    .venv/bin/python -m melis.global_catalog
"""

from __future__ import annotations

import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

from melis.config import CMR_COLLECTIONS, INTERIM_DIR, RANDOM_SEED, SPLIT_RATIOS

CMR_UMM_URL = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
SCENE_TOKEN_RE = re.compile(r"(\d{8}T\d{6}_\d{7}_\d{3})")
TIMESTAMP_RE = re.compile(r"(\d{8}T\d{6})")


def _cmr_fetch_all(params: dict, session: requests.Session, page_size: int = 2000) -> list[dict]:
    """Paginate through NASA CMR UMM-JSON results using CMR-Search-After."""
    items: list[dict] = []
    headers = {"Accept": "application/vnd.nasa.cmr.umm_results+json"}
    q = dict(params)
    q["page_size"] = page_size

    while True:
        resp = session.get(CMR_UMM_URL, params=q, headers=headers, timeout=60)
        resp.raise_for_status()
        batch = resp.json().get("items", [])
        if not batch:
            break
        items.extend(batch)
        search_after = resp.headers.get("CMR-Search-After")
        if not search_after or len(batch) < page_size:
            break
        headers["CMR-Search-After"] = search_after
    return items


def _umm_bbox(umm: dict) -> tuple[float, float, float, float] | None:
    spatial = umm.get("SpatialExtent", {}).get("HorizontalSpatialDomain", {}).get("Geometry", {})
    boxes = spatial.get("BoundingRectangles")
    if boxes:
        b = boxes[0]
        return (
            float(b["WestBoundingCoordinate"]),
            float(b["SouthBoundingCoordinate"]),
            float(b["EastBoundingCoordinate"]),
            float(b["NorthBoundingCoordinate"]),
        )
    polys = spatial.get("GPolygons")
    if polys:
        pts = polys[0].get("Boundary", {}).get("Points", [])
        if pts:
            lons = [float(p["Longitude"]) for p in pts]
            lats = [float(p["Latitude"]) for p in pts]
            return (min(lons), min(lats), max(lons), max(lats))
    return None


def _umm_urls(umm: dict) -> tuple[list[str], list[str]]:
    """Return (https_urls, s3_urls) from a CMR UMM granule record."""
    https_urls, s3_urls = [], []
    for u in umm.get("RelatedUrls", []):
        href = u.get("URL", "")
        utype = u.get("Type", "")
        if not href:
            continue
        if href.startswith("s3://") and ("GET DATA" in utype or utype == ""):
            s3_urls.append(href)
        elif href.startswith("https://") and utype == "GET DATA":
            https_urls.append(href)
    return https_urls, s3_urls


def _pick(urls: list[str], suffix: str, contains: str = "") -> str:
    for u in urls:
        low = u.lower()
        if low.endswith(suffix.lower()) and (not contains or contains.lower() in low):
            return u
    return ""


def _bbox_overlaps(a, b) -> bool:
    if a is None or b is None:
        return True
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _batch_fetch_by_timestamps(
    short_name: str,
    version: str,
    ur_prefix: str,
    timestamps: list[str],
    session: requests.Session,
    batch_size: int = 80,
) -> dict[str, list[dict]]:
    """Query CMR for granules matching a list of YYYYMMDDTHHMMSS acquisition timestamps."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for i in range(0, len(timestamps), batch_size):
        chunk = timestamps[i : i + batch_size]
        params = [
            ("short_name", short_name),
            ("version", version),
            ("page_size", "2000"),
            ("options[readable_granule_name][pattern]", "true"),
        ]
        for ts in chunk:
            params.append(("readable_granule_name[]", f"{ur_prefix}{ts}*"))

        for attempt in range(4):
            try:
                resp = session.post(
                    CMR_UMM_URL,
                    data=params,
                    headers={"Accept": "application/vnd.nasa.cmr.umm_results+json"},
                    timeout=60,
                )
                resp.raise_for_status()
                items = resp.json().get("items", [])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2.0 * (attempt + 1))

        for item in items:
            umm = item.get("umm", {})
            ur = umm.get("GranuleUR", "")
            tok = SCENE_TOKEN_RE.search(ur)
            ts_m = TIMESTAMP_RE.search(ur)
            if tok:
                by_key[tok.group(1)].append(umm)
            if ts_m:
                by_key[ts_m.group(1)].append(umm)
    return by_key


def assign_global_spatial_splits(
    scenes_df: pd.DataFrame,
    block_deg: float = 1.0,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Assign leak-free train/val/test splits at the 1.0-deg (~110 km) geographic block level."""
    df = scenes_df.copy()
    df["block_lat"] = np.floor(df["center_lat"] / block_deg).astype(int)
    df["block_lon"] = np.floor(df["center_lon"] / block_deg).astype(int)
    df["spatial_block"] = df["block_lat"].astype(str) + "_" + df["block_lon"].astype(str)

    block_stats = (
        df.groupby("spatial_block")
        .agg(n_scenes=("scene_id", "count"), n_plumes=("plume_count", "sum"))
        .reset_index()
        .sample(frac=1.0, random_state=seed)
        .sort_values(["n_plumes", "n_scenes"], ascending=False)
    )

    tot_p = max(int(block_stats["n_plumes"].sum()), 1)
    tot_s = max(int(block_stats["n_scenes"].sum()), 1)
    targets = {k: (SPLIT_RATIOS[k] * tot_p, SPLIT_RATIOS[k] * tot_s) for k in ("train", "val", "test")}
    counts = {k: [0, 0] for k in ("train", "val", "test")}
    block_to_split: dict[str, str] = {}

    for _, row in block_stats.iterrows():
        b = row["spatial_block"]
        best = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s][0] - counts[s][0]) / max(targets[s][0], 1.0)
            + 0.5 * (targets[s][1] - counts[s][1]) / max(targets[s][1], 1.0),
        )
        block_to_split[b] = best
        counts[best][0] += int(row["n_plumes"])
        counts[best][1] += int(row["n_scenes"])

    df["split"] = df["spatial_block"].map(block_to_split)
    return df


def build_global_catalog(block_deg: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Query CMR for all global EMIT methane plumes, pair parent products, and assign spatial splits."""
    session = requests.Session()
    session.headers["User-Agent"] = "MELIS-Global-Catalog/1.0"

    t0 = time.time()
    print("1/4 Fetching ALL global EMITL2BCH4PLM v002 granules from NASA CMR...", flush=True)
    plm_cfg = CMR_COLLECTIONS["L2B_CH4PLM"]
    plm_items = _cmr_fetch_all({"short_name": plm_cfg["short_name"], "version": plm_cfg["version"]}, session)
    print(f"    Retrieved {len(plm_items):,} global plume complexes in {time.time() - t0:.1f}s", flush=True)

    # Collect unique acquisition timestamps across all global plumes
    unique_ts: set[str] = set()
    for item in plm_items:
        ur = item.get("umm", {}).get("GranuleUR", "")
        m = TIMESTAMP_RE.search(ur)
        if m:
            unique_ts.add(m.group(1))
    ts_list = sorted(unique_ts)
    print(f"    Unique acquisition timestamps: {len(ts_list):,}", flush=True)

    print("2/4 Batch-querying matching EMITL1BRAD v001 granules...", flush=True)
    rad_by_key = _batch_fetch_by_timestamps("EMITL1BRAD", "001", "EMIT_L1B_RAD_001_", ts_list, session)

    print("3/4 Batch-querying matching EMITL2BCH4ENH v002 granules...", flush=True)
    enh_by_key = _batch_fetch_by_timestamps("EMITL2BCH4ENH", "002", "EMIT_L2B_CH4ENH_002_", ts_list, session)

    print("4/4 Batch-querying matching EMITL2ARFL v001 (L2A_MASK) granules...", flush=True)
    rfl_by_key = _batch_fetch_by_timestamps("EMITL2ARFL", "001", "EMIT_L2A_RFL_001_", ts_list, session)

    plume_rows = []
    matched_scenes: dict[str, dict] = {}

    for item in plm_items:
        umm = item.get("umm", {})
        plm_ur = umm.get("GranuleUR", "")
        plm_bbox = _umm_bbox(umm)
        plm_time = umm.get("TemporalExtent", {}).get("RangeDateTime", {}).get("BeginningDateTime", "")
        plm_https, plm_s3 = _umm_urls(umm)

        tok_m = SCENE_TOKEN_RE.search(plm_ur)
        ts_m = TIMESTAMP_RE.search(plm_ur)
        cands = []
        if tok_m and tok_m.group(1) in rad_by_key:
            cands = rad_by_key[tok_m.group(1)]
        elif ts_m and ts_m.group(1) in rad_by_key:
            cands = rad_by_key[ts_m.group(1)]

        rad_umm = next((c for c in cands if _bbox_overlaps(plm_bbox, _umm_bbox(c))), None)
        if rad_umm is None and cands:
            rad_umm = cands[0]

        rad_ur = rad_umm.get("GranuleUR", "") if rad_umm else ""
        rad_tok = SCENE_TOKEN_RE.search(rad_ur)
        scene_id = rad_tok.group(1) if rad_tok else (ts_m.group(1) if ts_m else plm_ur)

        plume_rows.append(
            {
                "plume_granule": plm_ur,
                "scene_id": scene_id,
                "acq_datetime": plm_time,
                "west": plm_bbox[0] if plm_bbox else None,
                "south": plm_bbox[1] if plm_bbox else None,
                "east": plm_bbox[2] if plm_bbox else None,
                "north": plm_bbox[3] if plm_bbox else None,
                "plume_tif_url": _pick(plm_https, ".tif"),
                "plume_json_url": _pick(plm_https, ".json") or _pick(plm_https, ".geojson"),
                "plume_tif_s3": _pick(plm_s3, ".tif"),
                "plume_json_s3": _pick(plm_s3, ".json") or _pick(plm_s3, ".geojson"),
                "l1b_matched": rad_umm is not None,
                "l1b_granule": rad_ur,
            }
        )

        if rad_umm is not None and scene_id not in matched_scenes:
            rb = _umm_bbox(rad_umm)
            rad_https, rad_s3 = _umm_urls(rad_umm)
            rad_ts = TIMESTAMP_RE.search(rad_ur)
            enh_list = enh_by_key.get(scene_id, []) or (enh_by_key.get(rad_ts.group(1), []) if rad_ts else [])
            rfl_list = rfl_by_key.get(scene_id, []) or (rfl_by_key.get(rad_ts.group(1), []) if rad_ts else [])
            enh_u = enh_list[0] if enh_list else None
            rfl_u = rfl_list[0] if rfl_list else None

            enh_https, enh_s3 = _umm_urls(enh_u) if enh_u else ([], [])
            rfl_https, rfl_s3 = _umm_urls(rfl_u) if rfl_u else ([], [])

            matched_scenes[scene_id] = {
                "scene_id": scene_id,
                "acq_datetime": rad_umm.get("TemporalExtent", {}).get("RangeDateTime", {}).get("BeginningDateTime", ""),
                "l1b_granule": rad_ur,
                "l1b_rad_url": _pick(rad_https, ".nc", "L1B_RAD") or _pick(rad_https, ".nc"),
                "l1b_rad_s3": _pick(rad_s3, ".nc", "L1B_RAD") or _pick(rad_s3, ".nc"),
                "l2b_enh_tif_url": _pick(enh_https, ".tif"),
                "l2b_enh_tif_s3": _pick(enh_s3, ".tif"),
                "l2a_mask_url": _pick(rfl_https, ".nc", "L2A_MASK"),
                "l2a_mask_s3": _pick(rfl_s3, ".nc", "L2A_MASK"),
                "west": rb[0] if rb else None,
                "south": rb[1] if rb else None,
                "east": rb[2] if rb else None,
                "north": rb[3] if rb else None,
                "center_lon": round((rb[0] + rb[2]) / 2.0, 4) if rb else None,
                "center_lat": round((rb[1] + rb[3]) / 2.0, 4) if rb else None,
                "plume_count": 0,
            }

        if rad_umm is not None and scene_id in matched_scenes:
            matched_scenes[scene_id]["plume_count"] += 1

    plumes_df = pd.DataFrame(plume_rows)
    scenes_df = pd.DataFrame(list(matched_scenes.values()))
    scenes_df = scenes_df.dropna(subset=["center_lat", "center_lon"]).reset_index(drop=True)
    scenes_df = assign_global_spatial_splits(scenes_df, block_deg=block_deg)
    scenes_df = scenes_df.sort_values(["split", "plume_count", "acq_datetime"], ascending=[True, False, True]).reset_index(drop=True)

    # Propagate canonical scene split onto every plume row too
    scene_to_split = scenes_df.set_index("scene_id")["split"].to_dict()
    plumes_df["split"] = plumes_df["scene_id"].map(scene_to_split)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    scenes_path = INTERIM_DIR / "global_emit_scenes.csv"
    plumes_path = INTERIM_DIR / "global_emit_plumes.csv"
    scenes_df.to_csv(scenes_path, index=False)
    plumes_df.to_csv(plumes_path, index=False)

    print(f"\n=== Global NASA EMIT Plume Catalog Complete ({time.time() - t0:.1f}s) ===")
    print(f"Total confirmed plumes   : {len(plumes_df):,} ({int(plumes_df['l1b_matched'].sum()):,} matched to L1B)")
    print(f"Unique EMIT L1B scenes   : {len(scenes_df):,}")
    print(f"Unique 1.0-deg blocks    : {scenes_df['spatial_block'].nunique():,}")
    print(f"Paired L2B_CH4ENH (S3)   : {int((scenes_df['l2b_enh_tif_s3'] != '').sum()):,}/{len(scenes_df):,}")
    print(f"Paired L2A_MASK   (S3)   : {int((scenes_df['l2a_mask_s3'] != '').sum()):,}/{len(scenes_df):,}")
    print("\nGlobal Leak-Free Split Summary (1.0-deg spatial blocks):")
    summary = scenes_df.groupby("split").agg(
        scenes=("scene_id", "count"),
        spatial_blocks=("spatial_block", "nunique"),
        plumes=("plume_count", "sum"),
    )
    summary["scene_share_pct"] = (summary["scenes"] / len(scenes_df) * 100).round(1)
    summary["plume_share_pct"] = (summary["plumes"] / scenes_df["plume_count"].sum() * 100).round(1)
    print(summary.to_string())
    print(f"\nSaved:\n  {scenes_path}\n  {plumes_path}")
    return scenes_df, plumes_df


if __name__ == "__main__":
    build_global_catalog()
