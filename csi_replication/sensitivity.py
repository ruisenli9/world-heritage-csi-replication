"""Rank agreement under alternative CSI specifications."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .model import minmax


def rank_sensitivity(d, weights):
    baseline = d.global_structural_csi_hybrid
    w = weights.set_index("dimension").hybrid_weight

    def scaled(column):
        return minmax(np.log1p(column))

    no_governance = (baseline - w.governance_exposure * d.governance_exposure) / (
        1 - w.governance_exposure
    )
    no_age_dimension = (
        1 - (2 / 3) * scaled(d.revision_event_count) - (1 / 3) * d.transboundary_flag
    )
    no_danger_dimension = (d.governance_exposure - 0.60 * d.danger_flag) / 0.40
    variants = {
        "equal": d.global_structural_csi_equal,
        "pca_only": d.global_structural_csi_pca,
        "entropy_only": d.global_structural_csi_entropy,
        "no_governance": no_governance,
        "no_inscription_age": baseline
        + w.institutional_silence * (no_age_dimension - d.institutional_silence),
        "no_danger_designation": baseline
        + w.governance_exposure * (no_danger_dimension - d.governance_exposure),
    }
    alternatives = pd.Series(
        {
            name: spearmanr(baseline, values).statistic
            for name, values in variants.items()
        },
        name="rho",
    )
    components = {
        "linguistic_silence": (
            ("language_coverage", "aliases"),
            np.array([0.75, 0.25]),
            np.column_stack([1 - d.official_language_coverage, scaled(d.alias_count)]),
            0,
            1,
        ),
        "documentation_silence": (
            ("english_words", "images", "video"),
            np.array([0.50, 0.35, 0.15]),
            np.column_stack(
                [
                    scaled(d.description_word_count_en),
                    scaled(d.image_count),
                    d.has_video,
                ]
            ),
            1,
            -1,
        ),
        "institutional_silence": (
            ("years_since_inscription", "revision_events", "shared_status"),
            np.array([0.55, 0.30, 0.15]),
            np.column_stack(
                [
                    scaled(d.years_since_inscription),
                    scaled(d.revision_event_count),
                    d.transboundary_flag,
                ]
            ),
            1,
            -1,
        ),
        "governance_exposure": (
            ("danger_status", "components", "area"),
            np.array([0.60, 0.25, 0.15]),
            np.column_stack(
                [
                    d.danger_flag,
                    scaled(d.components_count.fillna(0)),
                    scaled(d.area_hectares.fillna(d.area_hectares.median())),
                ]
            ),
            0,
            1,
        ),
    }
    rows = []
    for dim, (labels, nominal, inputs, offset, direction) in components.items():
        for index, name in enumerate(labels):
            for change in (-0.15, -0.10, -0.05, 0.05, 0.10, 0.15):
                updated = nominal.copy()
                new = nominal[index] * (1 + change)
                updated *= (1 - new) / (1 - nominal[index])
                updated[index] = new
                alternative = offset + direction * (inputs @ updated)
                score = baseline + w[dim] * (alternative - d[dim])
                rows.append(
                    (dim, name, change, float(spearmanr(baseline, score).statistic))
                )
    return alternatives, pd.DataFrame(
        rows, columns=["dimension", "indicator", "relative_change", "rho"]
    )
