"""Fetch and rasterize OpenStreetMap linear infrastructure (highways, roads, rails, runways)."""

from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation
from shapely import wkb as shapely_wkb
from shapely.geometry import LineString

from melis.config import OSM_INFRA_HIGHWAY_TYPES, OSM_INFRA_OTHER_TAGS

_OVERTURE_RELEASE_CACHE: str | None = None


def _get_latest_overture_release() -> str:
    global _OVERTURE_RELEASE_CACHE
    if _OVERTURE_RELEASE_CACHE:
        return _OVERTURE_RELEASE_CACHE
    try:
        r = requests.get("https://stac.overturemaps.org/catalog.json", timeout=15)
        r.raise_for_status()
        rel = r.json().get("latest")
        if rel:
            _OVERTURE_RELEASE_CACHE = str(rel)
            return _OVERTURE_RELEASE_CACHE
    except Exception:
        pass
    _OVERTURE_RELEASE_CACHE = "2026-11-18.0"
    return _OVERTURE_RELEASE_CACHE


def fetch_overture_linear_infrastructure(
    bbox_wgs84: tuple[float, float, float, float],
    release: str | None = None,
) -> gpd.GeoDataFrame:
    """Query Overture Maps Transportation GeoParquet directly in AWS us-west-2 S3 via DuckDB.

    Takes ~1-3 seconds per 1-deg EMIT scene inside AWS us-west-2 with zero rate limits.
    """
    import duckdb

    west, south, east, north = bbox_wgs84
    rel = release or _get_latest_overture_release()
    s3_glob = f"s3://overturemaps-us-west-2/release/{rel}/theme=transportation/type=segment/*"

    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")
    # Public unsigned bucket: ensure DuckDB does not send expired/scoped credentials
    con.execute("CREATE SECRET IF NOT EXISTS ov_anon (TYPE S3, REGION 'us-west-2');")

    sql = f"""
        SELECT
            class,
            subtype,
            ST_AsWKB(geometry) AS geom_wkb
        FROM read_parquet('{s3_glob}', hive_partitioning=1)
        WHERE bbox.xmin <= {east:.6f}
          AND bbox.xmax >= {west:.6f}
          AND bbox.ymin <= {north:.6f}
          AND bbox.ymax >= {south:.6f}
          AND (
              (subtype = 'road' AND class IN (
                  'motorway', 'trunk', 'primary', 'secondary',
                  'tertiary', 'unclassified', 'service', 'track'
              ))
              OR subtype = 'rail'
          )
    """
    rows = con.execute(sql).fetchall()
    con.close()

    if not rows:
        return gpd.GeoDataFrame(
            columns=["infra_class", "geometry"], geometry="geometry", crs="EPSG:4326"
        )

    records = []
    for cls, subtype, wkb_bytes in rows:
        if not wkb_bytes:
            continue
        geom = shapely_wkb.loads(bytes(wkb_bytes))
        if subtype == "rail":
            ic = "railway"
        elif cls in ("motorway", "trunk", "primary", "secondary"):
            ic = "paved_major"
        elif cls == "track":
            ic = "unpaved_track"
        else:
            ic = "road_minor"
        records.append({"infra_class": ic, "geometry": geom})

    if not records:
        return gpd.GeoDataFrame(
            columns=["infra_class", "geometry"], geometry="geometry", crs="EPSG:4326"
        )
    return gpd.GeoDataFrame(records, crs="EPSG:4326")

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def _classify_infra(tags: dict) -> str:
    hw = tags.get("highway", "")
    if hw in ("motorway", "trunk", "primary", "secondary"):
        return "paved_major"
    if hw in ("tertiary", "unclassified", "service"):
        return "road_minor"
    if hw == "track":
        return "unpaved_track"
    if "aeroway" in tags:
        return "runway"
    if "railway" in tags:
        return "railway"
    return "other_linear"


def _build_overpass_query(west: float, south: float, east: float, north: float) -> str:
    hw_regex = "|".join(OSM_INFRA_HIGHWAY_TYPES)
    bbox_str = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"
    parts = [f'way["highway"~"^({hw_regex})$"]({bbox_str});']
    for k, v in OSM_INFRA_OTHER_TAGS:
        parts.append(f'way["{k}"="{v}"]({bbox_str});')
    body = "\n  ".join(parts)
    return f"[out:json][timeout:90];\n(\n  {body}\n);\nout body;\n>;\nout skel qt;"


def fetch_osm_linear_infrastructure(
    bbox_wgs84: tuple[float, float, float, float],
    cache_path: str | Path | None = None,
    max_retries: int = 6,
) -> gpd.GeoDataFrame:
    """Query Overpass API for linear infrastructure within (west, south, east, north) and cache locally."""
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            try:
                return gpd.read_file(cache_path)
            except Exception:
                pass

    west, south, east, north = bbox_wgs84
    query = _build_overpass_query(west, south, east, north)

    data = None
    last_err = None
    for attempt in range(max_retries):
        endpoint = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        try:
            resp = requests.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": "MELIS-Research-Pipeline/0.1 (ECE5831)"},
                timeout=120,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code} from {endpoint}"
                time.sleep(5.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            time.sleep(1.5)  # Polite pacing between uncached Overpass queries
            break
        except Exception as exc:
            last_err = exc
            time.sleep(4.0 * (attempt + 1))

    if data is None:
        raise RuntimeError(f"Overpass query failed after {max_retries} attempts: {last_err}")

    nodes: dict[int, tuple[float, float]] = {}
    records = []
    for elem in data.get("elements", []):
        if elem.get("type") == "node":
            nodes[elem["id"]] = (elem["lon"], elem["lat"])

    for elem in data.get("elements", []):
        if elem.get("type") != "way":
            continue
        coords = [nodes[nid] for nid in elem.get("nodes", []) if nid in nodes]
        if len(coords) < 2:
            continue
        tags = elem.get("tags", {})
        records.append(
            {
                "osm_id": elem["id"],
                "highway": tags.get("highway", ""),
                "surface": tags.get("surface", ""),
                "infra_class": _classify_infra(tags),
                "geometry": LineString(coords),
            }
        )

    if records:
        gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    else:
        gdf = gpd.GeoDataFrame(
            columns=["osm_id", "highway", "surface", "infra_class", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(cache_path, driver="GeoJSON")

    return gdf


def rasterize_infra_mask(
    gdf: gpd.GeoDataFrame,
    shape: tuple[int, int],
    transform: Affine,
    crs: CRS,
    dilate_px: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize linear infrastructure onto the EMIT scene grid.

    Returns:
        infra_binary: bool array (H, W), True where any linear infrastructure crosses pixel.
        major_binary: bool array (H, W), True where major paved highway / runway crosses pixel.
    """
    H, W = shape
    if gdf.empty:
        empty = np.zeros((H, W), dtype=bool)
        return empty, empty

    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    all_geoms = [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]
    if all_geoms:
        infra_u8 = rasterize(
            all_geoms,
            out_shape=(H, W),
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
    else:
        infra_u8 = np.zeros((H, W), dtype=np.uint8)

    major_sub = gdf[gdf["infra_class"].isin(["paved_major", "runway"])]
    major_geoms = [(geom, 1) for geom in major_sub.geometry if geom is not None and not geom.is_empty]
    if major_geoms:
        major_u8 = rasterize(
            major_geoms,
            out_shape=(H, W),
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
    else:
        major_u8 = np.zeros((H, W), dtype=np.uint8)

    infra_bool = infra_u8.astype(bool)
    major_bool = major_u8.astype(bool)

    if dilate_px > 0:
        struct = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), dtype=bool)
        infra_bool = binary_dilation(infra_bool, structure=struct)
        major_bool = binary_dilation(major_bool, structure=struct)

    return infra_bool, major_bool
