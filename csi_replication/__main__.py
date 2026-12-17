"""Reproduce the Cultural Silence Index for the 2025 World Heritage inventory."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import __version__, case_analysis, country, model, spatial
from .sensitivity import rank_sensitivity


CSI = "global_structural_csi_hybrid"


def file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load_snapshot(
    path: Path, expected_hash: str | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = path.read_bytes()
    if expected_hash and sha256(data).hexdigest() != expected_hash.lower():
        raise ValueError("The SHA-256 of the supplied snapshot does not match.")
    records = json.loads(data)
    if not isinstance(records, list) or len(records) != 1248:
        raise ValueError(
            "Supply the normalized 1,248-record 2025 archive, not the live UNESCO export."
        )
    properties = model.build_base_dataframe(records)
    properties["id"] = properties["id"].astype(int)
    if (
        not properties["id"].is_unique
        or not properties.inscription_year.between(1978, 2025).all()
        or properties.inscription_year.min() != 1978
        or properties.inscription_year.max() != 2025
        or properties.category.value_counts().to_dict()
        != {"Cultural": 972, "Natural": 235, "Mixed": 41}
        or properties[["lat", "lon"]].dropna().shape[0] != 1247
    ):
        raise ValueError(
            "The supplied records are inconsistent with the study inventory."
        )
    properties, weights = model.compute_global_csi(properties)
    dims = spatial.DIMENSIONS
    w = weights.set_index("dimension")["hybrid_weight"]
    excess = (properties[dims] - properties[dims].median()).mul(w, axis=1)
    properties["dominant_pressure"] = excess.idxmax(axis=1).where(
        excess.max(axis=1) > 0, "below_median_profile"
    )
    properties["csi_percentile"] = 100 * properties[CSI].rank(pct=True)
    return properties, weights


def require_shapefile(path: Path) -> None:
    if path.suffix.lower() != ".shp":
        raise ValueError(f"Expected a .shp file: {path}")
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        part = path if suffix == ".shp" else path.with_suffix(suffix)
        if not part.is_file():
            raise ValueError(f"Missing shapefile component: {part}")


def analyze(args: argparse.Namespace) -> None:
    if args.natural_earth:
        require_shapefile(args.natural_earth)
    if args.case_dir:
        for name in (case_analysis.MONTHLY_INPUT, case_analysis.ANNUAL_INPUT):
            if not (args.case_dir / name).is_file():
                raise ValueError(f"Missing case input: {name}")
    properties, weights = load_snapshot(args.snapshot, args.snapshot_sha256)
    _, expanded, national = country.aggregate_data(properties)
    if len(expanded) != 1354 or len(national) != 170:
        raise ValueError(
            "The inventory must cover 170 States Parties and 1,354 property–State Party assignments."
        )
    tables = args.output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    properties.to_csv(tables / "properties.csv", index=False)
    weights.to_csv(tables / "dimension_weights.csv", index=False)
    national.to_csv(tables / "state_parties.csv", index=False)
    alternatives, perturbations = rank_sensitivity(properties, weights)
    alternatives.to_csv(
        tables / "cross_dimension_sensitivity.csv", index_label="scenario"
    )
    perturbations.to_csv(tables / "within_dimension_sensitivity.csv", index=False)

    summary = {
        "snapshot_sha256": file_digest(args.snapshot),
        "properties": len(properties),
        "state_parties": len(national),
        "expanded_assignments": len(expanded),
        "inscription_years": [1978, 2025],
        "median_csi": float(properties[CSI].median()),
        "xixia": properties.set_index("id")
        .loc[1736, [CSI, "csi_percentile", *spatial.DIMENSIONS]]
        .to_dict(),
    }
    if args.natural_earth:
        enriched = country.add_natural_earth_context(national, args.natural_earth)
        enriched.to_csv(tables / "state_parties_natural_earth.csv", index=False)
        valid = enriched.dropna(subset=["gdp_pc"])
        s = spearmanr(valid.gdp_pc, valid.country_csi_mean)
        summary["gdp"] = {
            "n": len(valid),
            "rho": float(s.statistic),
            "p": float(s.pvalue),
        }
        _, geometries = spatial.load_world_shapes(args.natural_earth)
        lon, lat, _, _, transform = spatial.grid_definition()
        mask = spatial.build_land_mask(geometries, (len(lat), len(lon)), transform)
        grid = spatial.kernel_surfaces(properties, [CSI], mask)[CSI]
        summary["supported_global_cells"] = int(np.isfinite(grid).sum())
        rasters = args.output / "rasters"
        rasters.mkdir(exist_ok=True)
        spatial.write_float_tif(
            rasters / "global_csi.tif", grid, transform, "Global CSI"
        )
        summarize_spatial_groups(properties, mask, tables)
    if args.case_dir:
        estimates = case_analysis.attention_estimates(
            args.case_dir / case_analysis.MONTHLY_INPUT
        )
        estimates.to_csv(tables / "xixia_attention_model.csv", index=False)
        case_weights, case_correlations = case_analysis.weighting_results(
            args.case_dir / case_analysis.ANNUAL_INPUT
        )
        case_weights.to_csv(tables / "xixia_case_weights.csv", index_label="scheme")
        case_correlations.to_csv(
            tables / "xixia_weight_sensitivity.csv", index_label="scheme"
        )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def summarize_spatial_groups(properties, mask, tables):
    def summarize(subset):
        grid = spatial.kernel_surfaces(subset, [CSI], mask)[CSI]
        return {
            "properties": len(subset),
            "property_median_csi": subset[CSI].median(),
            "supported_cells": int(np.isfinite(grid).sum()),
        }

    regions = [
        {"region": name, **summarize(properties[properties.region.eq(name)])}
        for name in spatial.REGIONS
    ]
    cohorts = [
        {
            "cohort": name,
            "start_year": start,
            "end_year": end,
            **summarize(properties[properties.inscription_year.between(start, end)]),
        }
        for name, start, end in spatial.COHORTS
    ]
    pd.DataFrame(regions).to_csv(tables / "regions.csv", index=False)
    pd.DataFrame(cohorts).to_csv(tables / "cohorts.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="2025 UNESCO reference inventory (JSON)",
    )
    p.add_argument("--snapshot-sha256", help="Expected SHA-256 of the input archive")
    p.add_argument("--natural-earth", type=Path, help="Natural Earth Admin 0 shapefile")
    p.add_argument(
        "--case-dir",
        type=Path,
        help="Directory with the monthly and annual Xixia case tables",
    )
    p.add_argument("--output", type=Path, default=Path("output"))
    args = p.parse_args(argv)
    try:
        analyze(args)
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
