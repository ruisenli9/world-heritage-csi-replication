"""Transform the archived UNESCO records into CSI scores and weights."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


REFERENCE_YEAR = 2026


OFFICIAL_LANGS = ("en", "fr", "es", "ru", "ar", "zh")


REGION_ORDER = [
    "Africa",
    "Arab States",
    "Asia and the Pacific",
    "Europe and North America",
    "Latin America and the Caribbean",
]


CATEGORY_ORDER = ["Cultural", "Natural", "Mixed"]


def clean_bool(value: Any) -> int:
    return int(str(value).strip().lower() in {"true", "1", "yes", "y"})


def split_urls(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_years(value: Any) -> list[int]:
    if value is None:
        return []
    years = []
    for match in re.finditer(r"\b(?:19|20)\d{2}\b", str(value)):
        years.append(int(match.group(0)))
    return sorted(set(years))


def word_count(text: str) -> int:
    if not text:
        return 0
    return len(re.findall(r"[\w'-]+", text, flags=re.UNICODE))


def minmax(series: pd.Series) -> pd.Series:
    values = series.astype(float)
    lo = values.min(skipna=True)
    hi = values.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or math.isclose(float(lo), float(hi)):
        return pd.Series(0.0, index=series.index)
    return (values - lo) / (hi - lo)


def entropy_weights(matrix: pd.DataFrame) -> pd.Series:
    x = matrix.astype(float).copy()
    x = x - x.min(axis=0)
    denom = x.sum(axis=0).replace(0, np.nan)
    p = x.divide(denom, axis=1).fillna(0)
    n = len(x)
    k = 1 / math.log(n) if n > 1 else 1
    entropy = -k * (p * np.log(p.replace(0, np.nan))).sum(axis=0).fillna(0)
    dispersion = 1 - entropy
    if math.isclose(float(dispersion.sum()), 0.0):
        return pd.Series(1 / len(matrix.columns), index=matrix.columns)
    return dispersion / dispersion.sum()


def pca_weights(matrix: pd.DataFrame) -> pd.Series:
    x = matrix.fillna(matrix.mean()).astype(float)
    if len(x) < 2:
        return pd.Series(1 / len(matrix.columns), index=matrix.columns)
    pca = PCA(n_components=1)
    pca.fit(x)
    loadings = np.abs(pca.components_[0])
    if math.isclose(float(loadings.sum()), 0.0):
        return pd.Series(1 / len(matrix.columns), index=matrix.columns)
    return pd.Series(loadings / loadings.sum(), index=matrix.columns)


def hybrid_weights(pca_w: pd.Series, entropy_w: pd.Series) -> pd.Series:
    combined = np.sqrt(pca_w * entropy_w)
    if math.isclose(float(combined.sum()), 0.0):
        return pd.Series(1 / len(combined), index=combined.index)
    return combined / combined.sum()


def build_base_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        meta = record.get("metadata") or {}
        name_langs = {
            k
            for k, v in (record.get("name_by_lang") or {}).items()
            if k in OFFICIAL_LANGS and str(v).strip()
        }
        desc_langs = {
            k
            for k, v in (record.get("description_by_lang") or {}).items()
            if k in OFFICIAL_LANGS and str(v).strip()
        }
        secondary_years = parse_years(meta.get("secondary_dates"))
        inscription_year = record.get("inscription_year")
        revision_years = [y for y in secondary_years if y != inscription_year]
        image_count = len(split_urls(meta.get("images_urls")))
        video_count = len(split_urls(meta.get("videos_urls")))
        countries = record.get("countries") or []
        area = pd.to_numeric(meta.get("area_hectares"), errors="coerce")

        rows.append(
            {
                "id": str(record.get("id")),
                "name": record.get("name"),
                "country": record.get("country"),
                "country_count": len(countries),
                "region": record.get("region"),
                "category": record.get("category"),
                "criteria": ",".join(record.get("criteria") or []),
                "criteria_count": len(record.get("criteria") or []),
                "inscription_year": inscription_year,
                "years_since_inscription": (
                    max(0, REFERENCE_YEAR - int(inscription_year))
                    if inscription_year
                    else np.nan
                ),
                "lat": record.get("lat"),
                "lon": record.get("lon"),
                "source_url": record.get("source_url"),
                "official_name_language_count": len(name_langs),
                "official_description_language_count": len(desc_langs),
                "official_language_coverage": (len(name_langs) + len(desc_langs))
                / (2 * len(OFFICIAL_LANGS)),
                "alias_count": len(record.get("aliases") or []),
                "description_word_count_en": word_count(
                    record.get("description") or ""
                ),
                "image_count": image_count,
                "video_count": video_count,
                "has_video": int(video_count > 0),
                "secondary_year_count": len(secondary_years),
                "revision_event_count": len(revision_years),
                "danger_flag": clean_bool(meta.get("danger")),
                "danger_since_year": (
                    parse_years(meta.get("danger_list"))[0]
                    if meta.get("danger_list")
                    else np.nan
                ),
                "transboundary_flag": clean_bool(meta.get("transboundary")),
                "area_hectares": area,
                "components_count": pd.to_numeric(
                    meta.get("components_count"), errors="coerce"
                ),
                "ingest_source": meta.get("ingest_source"),
            }
        )
    df = pd.DataFrame(rows)
    df["category"] = pd.Categorical(
        df["category"], categories=CATEGORY_ORDER, ordered=True
    )
    df["region"] = pd.Categorical(df["region"], categories=REGION_ORDER, ordered=True)
    return df


def compute_global_csi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()

    out["alias_fragmentation_norm"] = minmax(np.log1p(out["alias_count"]))
    out["language_visibility"] = out["official_language_coverage"].clip(0, 1)
    out["linguistic_silence"] = (
        0.75 * (1 - out["language_visibility"]) + 0.25 * out["alias_fragmentation_norm"]
    ).clip(0, 1)

    doc_words = minmax(np.log1p(out["description_word_count_en"]))
    doc_images = minmax(np.log1p(out["image_count"]))
    doc_video = out["has_video"].astype(float)
    out["documentation_visibility"] = (
        0.50 * doc_words + 0.35 * doc_images + 0.15 * doc_video
    ).clip(0, 1)
    out["documentation_silence"] = 1 - out["documentation_visibility"]

    system_age = minmax(np.log1p(out["years_since_inscription"]))
    revision_trace = minmax(np.log1p(out["revision_event_count"]))
    transnational_trace = out["transboundary_flag"].astype(float)
    out["institutional_visibility"] = (
        0.55 * system_age + 0.30 * revision_trace + 0.15 * transnational_trace
    ).clip(0, 1)
    out["institutional_silence"] = 1 - out["institutional_visibility"]

    component_complexity = minmax(np.log1p(out["components_count"].fillna(0)))
    spatial_extent = minmax(
        np.log1p(out["area_hectares"].fillna(out["area_hectares"].median()))
    )
    out["governance_exposure"] = (
        0.60 * out["danger_flag"].astype(float)
        + 0.25 * component_complexity
        + 0.15 * spatial_extent
    ).clip(0, 1)

    dimensions = [
        "linguistic_silence",
        "documentation_silence",
        "institutional_silence",
        "governance_exposure",
    ]
    matrix = out[dimensions]
    pca_w = pca_weights(matrix)
    entropy_w = entropy_weights(matrix)
    hybrid_w = hybrid_weights(pca_w, entropy_w)
    equal_w = pd.Series(1 / len(dimensions), index=dimensions)

    for scheme, weights in {
        "hybrid": hybrid_w,
        "pca": pca_w,
        "entropy": entropy_w,
        "equal": equal_w,
    }.items():
        out[f"global_structural_csi_{scheme}"] = sum(
            out[col] * weights[col] for col in dimensions
        )

    weight_table = pd.DataFrame(
        {
            "dimension": dimensions,
            "pca_weight": [pca_w[d] for d in dimensions],
            "entropy_weight": [entropy_w[d] for d in dimensions],
            "hybrid_weight": [hybrid_w[d] for d in dimensions],
            "equal_weight": [equal_w[d] for d in dimensions],
        }
    )
    return out, weight_table
