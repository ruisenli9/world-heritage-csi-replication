"""Gaussian-kernel estimates on a one-degree geographic grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapefile
from rasterio.features import rasterize
from rasterio.transform import from_origin


RESOLUTION_DEG = 1.0


WEST, EAST = -180.0, 180.0


SOUTH, NORTH = -60.0, 85.0


BANDWIDTH_KM = 400.0


MAX_DISTANCE_KM = 700.0


MIN_EFFECTIVE_N = 2.0


EARTH_RADIUS_KM = 6371.0088


NODATA = -9999.0


DIMENSIONS = [
    "linguistic_silence",
    "documentation_silence",
    "institutional_silence",
    "governance_exposure",
]


REGIONS = [
    "Africa",
    "Arab States",
    "Asia and the Pacific",
    "Europe and North America",
    "Latin America and the Caribbean",
]


COHORTS = [
    ("1978-1989", 1978, 1989),
    ("1990-1999", 1990, 1999),
    ("2000-2009", 2000, 2009),
    ("2010-2019", 2010, 2019),
    ("2020-2025", 2020, 2025),
]


def grid_definition() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, rasterio.Affine]
):
    lon_centers = np.arange(WEST + RESOLUTION_DEG / 2, EAST, RESOLUTION_DEG)
    lat_centers = np.arange(NORTH - RESOLUTION_DEG / 2, SOUTH, -RESOLUTION_DEG)
    lon_edges = np.arange(WEST, EAST + RESOLUTION_DEG, RESOLUTION_DEG)
    lat_edges = np.arange(NORTH, SOUTH - RESOLUTION_DEG, -RESOLUTION_DEG)
    transform = from_origin(WEST, NORTH, RESOLUTION_DEG, RESOLUTION_DEG)
    return lon_centers, lat_centers, lon_edges, lat_edges, transform


def load_world_shapes(natural_earth) -> tuple[shapefile.Reader, list[dict]]:
    reader = shapefile.Reader(str(natural_earth), encoding="latin1")
    geometries = [shape.__geo_interface__ for shape in reader.shapes()]
    return reader, geometries


def build_land_mask(
    geometries: list[dict], shape: tuple[int, int], transform: rasterio.Affine
) -> np.ndarray:
    return rasterize(
        [(geom, 1) for geom in geometries],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)


def haversine_matrix(
    grid_lat_rad: np.ndarray,
    grid_lon_rad: np.ndarray,
    site_lat_rad: np.ndarray,
    site_lon_rad: np.ndarray,
) -> np.ndarray:
    dlat = site_lat_rad[None, :] - grid_lat_rad[:, None]
    dlon = site_lon_rad[None, :] - grid_lon_rad[:, None]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(grid_lat_rad[:, None])
        * np.cos(site_lat_rad[None, :])
        * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def kernel_surfaces(
    df: pd.DataFrame,
    variables: list[str],
    land_mask: np.ndarray,
    min_effective_n: float = MIN_EFFECTIVE_N,
) -> dict[str, np.ndarray]:
    lon_centers, lat_centers, _, _, _ = grid_definition()
    lon_grid, lat_grid = np.meshgrid(lon_centers, lat_centers)
    points = df.dropna(subset=["lat", "lon"]).copy()
    site_lat = np.deg2rad(points["lat"].to_numpy(float))
    site_lon = np.deg2rad(points["lon"].to_numpy(float))
    values = {var: points[var].to_numpy(float) for var in variables}

    shape = lon_grid.shape
    outputs = {var: np.full(shape, np.nan, dtype=np.float64) for var in variables}
    std_outputs = {var: np.full(shape, np.nan, dtype=np.float64) for var in variables}
    density = np.zeros(shape, dtype=np.float64)
    neff = np.zeros(shape, dtype=np.float64)
    nearest = np.full(shape, np.nan, dtype=np.float64)

    flat_lat = np.deg2rad(lat_grid.ravel())
    flat_lon = np.deg2rad(lon_grid.ravel())
    chunk = 1800
    for start in range(0, flat_lat.size, chunk):
        end = min(start + chunk, flat_lat.size)
        dist = haversine_matrix(
            flat_lat[start:end], flat_lon[start:end], site_lat, site_lon
        )
        weights = np.exp(-0.5 * (dist / BANDWIDTH_KM) ** 2)
        weights[dist > MAX_DISTANCE_KM] = 0.0
        sum_w = weights.sum(axis=1)
        sum_w2 = np.square(weights).sum(axis=1)
        local_neff = np.divide(
            np.square(sum_w), sum_w2, out=np.zeros_like(sum_w), where=sum_w2 > 0
        )
        local_nearest = dist.min(axis=1)

        density.ravel()[start:end] = sum_w
        neff.ravel()[start:end] = local_neff
        nearest.ravel()[start:end] = local_nearest

        for var in variables:
            vals = values[var]
            mean = np.divide(
                weights @ vals, sum_w, out=np.full_like(sum_w, np.nan), where=sum_w > 0
            )
            variance = np.divide(
                weights @ np.square(vals)
                - 2 * mean * (weights @ vals)
                + np.square(mean) * sum_w,
                sum_w,
                out=np.full_like(sum_w, np.nan),
                where=sum_w > 0,
            )
            outputs[var].ravel()[start:end] = mean
            std_outputs[var].ravel()[start:end] = np.sqrt(np.clip(variance, 0, None))

    support = (
        land_mask
        & (nearest <= MAX_DISTANCE_KM)
        & (neff >= min_effective_n)
        & (density > 0)
    )
    for var in variables:
        outputs[var][~support] = np.nan
        std_outputs[var][~support] = np.nan
    density[~support] = np.nan
    neff[~support] = np.nan
    nearest[~land_mask] = np.nan

    result = {
        **outputs,
        **{f"{var}_local_sd": arr for var, arr in std_outputs.items()},
        "kernel_density": density,
        "effective_n": neff,
        "nearest_distance_km": nearest,
        "support_mask": support,
    }
    return result


def write_float_tif(
    path: Path, array: np.ndarray, transform: rasterio.Affine, description: str
) -> None:
    data = np.where(np.isfinite(array), array, NODATA).astype("float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NODATA,
        compress="deflate",
        predictor=3,
        tiled=True,
    ) as dst:
        dst.write(data, 1)
        dst.set_band_description(1, description)
        dst.update_tags(
            source="UNESCO DataHub whc001 derived property records",
            method="Gaussian kernel weighted mean on observed property points",
            bandwidth_km=str(BANDWIDTH_KM),
            maximum_distance_km=str(MAX_DISTANCE_KM),
            minimum_effective_n=str(MIN_EFFECTIVE_N),
            generated="2026-06-14",
        )
