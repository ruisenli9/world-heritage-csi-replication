"""State Party aggregation and development covariates."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pycountry


MANUAL = {
    "Bolivia (Plurinational State of)": "Bolivia, Plurinational State of",
    "Iran (Islamic Republic of)": "Iran, Islamic Republic of",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Netherlands (Kingdom of the)": "Netherlands",
    "Viet Nam": "Vietnam",
    "Lao People's Democratic Republic": "Lao",
    "Republic of Moldova": "Moldova, Republic of",
    "Venezuela (Bolivarian Republic of)": "Venezuela, Bolivarian Republic of",
    "Micronesia (Federated States of)": "Micronesia, Federated States of",
    "Democratic Republic of the Congo": "Congo, The Democratic Republic of the",
    "Democratic People's Republic of Korea": "Korea, Democratic People's Republic of",
    "Republic of Korea": "Korea, Republic of",
    "United Republic of Tanzania": "Tanzania, United Republic of",
    "Palestine": "Palestine, State of",
    "State of Palestine": "Palestine, State of",
    "Jerusalem (Site proposed by Jordan)": "Jordan",
    "North Macedonia": "North Macedonia",
    "Holy See": "VAT",
}


def iso3(name: str) -> str:
    key = MANUAL.get(name.strip(), name.strip())
    if key == "VAT":
        return "VAT"
    return pycountry.countries.lookup(key).alpha_3


def aggregate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for _, row in df.iterrows():
        for country in str(row.country).split(";"):
            rows.append(
                {
                    "iso_a3": iso3(country),
                    "id": row.id,
                    "csi": row.global_structural_csi_hybrid,
                    "ling": row.linguistic_silence,
                    "doc": row.documentation_silence,
                    "inst": row.institutional_silence,
                    "gov": row.governance_exposure,
                    "dom": row.dominant_pressure,
                }
            )
    expanded = pd.DataFrame(rows)

    def mode(series: pd.Series):
        counts = series.value_counts()
        return counts.index[0] if len(counts) else np.nan

    agg = (
        expanded.groupby("iso_a3")
        .agg(
            country_csi_mean=("csi", "mean"),
            heritage_count=("id", "nunique"),
            linguistic_mean=("ling", "mean"),
            documentation_mean=("doc", "mean"),
            institutional_mean=("inst", "mean"),
            governance_mean=("gov", "mean"),
            country_dominant=("dom", mode),
        )
        .reset_index()
    )
    return df, expanded, agg


def add_natural_earth_context(agg: pd.DataFrame, natural_earth) -> pd.DataFrame:
    ne = gpd.read_file(natural_earth)
    ne["iso_a3"] = ne["ISO_A3"].where(ne["ISO_A3"].ne("-99"), ne["ADM0_A3"])
    attrs = ne[["iso_a3", "GDP_MD", "POP_EST", "INCOME_GRP"]].drop_duplicates("iso_a3")
    enriched = agg.merge(attrs, on="iso_a3", how="left")
    enriched["gdp_pc"] = enriched["GDP_MD"] * 1e6 / enriched["POP_EST"]
    return enriched
