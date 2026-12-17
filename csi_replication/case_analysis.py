"""Interrupted time-series and weighting analyses for the Xixia case study."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


MONTHLY_INPUT = "Dataset_Xixia_Monthly_Public_Media_Visibility.csv"
ANNUAL_INPUT = "Dataset_Xixia_Annual_Observed_CSI_2017_2025.csv"
CASE_COMPONENTS = [
    "academic_silence",
    "public_silence",
    "media_silence",
    "policy_silence",
]
CASE_INDICES = ["csi_pca", "csi_entropy", "csi_hybrid", "csi_equal", "csi_expert"]


def attention_estimates(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date"])
    data = data[
        data.site_id.eq("xixia") & data.date.between("2017-01-01", "2026-04-01")
    ].sort_values("date")
    expected = pd.date_range("2017-01-01", "2026-04-01", freq="MS")
    if not pd.DatetimeIndex(data.date).equals(expected):
        raise ValueError(
            "The Xixia attention series must have one record per month from January 2017 through April 2026."
        )
    month_index = np.arange(len(data))
    inscription_index = expected.get_loc(pd.Timestamp("2025-07-01"))
    design = np.column_stack(
        [
            np.ones(len(data)),
            month_index,
            month_index >= inscription_index,
            np.maximum(0, month_index - inscription_index + 1),
        ]
    )

    estimates = []
    for name in ("wiki_views", "media_mentions"):
        fit = sm.OLS(np.log1p(data[name].astype(float)), design).fit(
            cov_type="HAC", cov_kwds={"maxlags": 2}
        )
        indicator = fit.params.iloc[2]
        slope_change = fit.params.iloc[3]
        estimates.append(
            {
                "series": name,
                "beta2": indicator,
                "beta3": slope_change,
                "indicator_change_percent": 100 * np.expm1(indicator),
                "event_month_change_percent": 100 * np.expm1(indicator + slope_change),
            }
        )
    return pd.DataFrame(estimates)


def weighting_results(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    components = data[CASE_COMPONENTS]
    indices = data[CASE_INDICES]
    weights = np.linalg.lstsq(components, indices, rcond=None)[0].T
    if not (
        np.allclose(components @ weights.T, indices)
        and np.allclose(weights.sum(axis=1), 1)
    ):
        raise ValueError(
            "The case-index series do not match a unit-sum weighting of the four dimensions."
        )
    correlations = indices.corr(method="spearman")["csi_hybrid"].drop("csi_hybrid")
    return (
        pd.DataFrame(weights, index=CASE_INDICES, columns=CASE_COMPONENTS),
        correlations.sort_values(ascending=False).rename("rho"),
    )
