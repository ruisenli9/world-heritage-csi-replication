"""Unit tests for CSI scoring, spatial calculations and input validation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from csi_replication import case_analysis, country, model, spatial
from csi_replication.__main__ import require_shapefile


class ReplicationTests(unittest.TestCase):
    def test_auxiliary_numeric_helpers(self):
        self.assertEqual(model.parse_years("2001, 2001; 2017"), [2001, 2017])
        np.testing.assert_allclose(model.minmax(pd.Series([3, 4, 7])), [0, 0.25, 1])
        np.testing.assert_allclose(model.minmax(pd.Series([2, 2])), [0, 0])

    def test_csi_components_stay_bounded(self):
        frame = pd.DataFrame(
            {
                "alias_count": [0, 2],
                "official_language_coverage": [0.25, 0.5],
                "description_word_count_en": [5, 30],
                "image_count": [1, 6],
                "has_video": [0, 1],
                "years_since_inscription": [2, 8],
                "revision_event_count": [0, 1],
                "transboundary_flag": [0, 1],
                "components_count": [1, 4],
                "area_hectares": [12, 110],
                "danger_flag": [0, 1],
            }
        )
        out, weights = model.compute_global_csi(frame)
        for dim in spatial.DIMENSIONS:
            self.assertTrue(out[dim].between(0, 1).all())
        self.assertAlmostEqual(weights.hybrid_weight.sum(), 1)
        np.testing.assert_allclose(out.documentation_silence, [1, 0])
        np.testing.assert_allclose(out.governance_exposure, [0, 1])

    def test_shared_property_belongs_to_both_state_parties(self):
        row = dict(
            id=1,
            country="Kenya; Uganda",
            global_structural_csi_hybrid=0.4,
            linguistic_silence=0.2,
            documentation_silence=0.3,
            institutional_silence=0.4,
            governance_exposure=0.5,
            dominant_pressure="institutional_silence",
        )
        _, expanded, parties = country.aggregate_data(pd.DataFrame([row]))
        self.assertEqual(len(expanded), 2)
        self.assertEqual(set(parties.iso_a3), {"KEN", "UGA"})
        np.testing.assert_allclose(parties.country_csi_mean, [0.4, 0.4])

    def test_haversine_same_point_and_one_degree(self):
        degrees = np.deg2rad([0.0, 1.0])
        result = spatial.haversine_matrix(
            np.zeros(1), np.zeros(1), np.zeros(2), degrees
        )
        self.assertAlmostEqual(result[0, 0], 0)
        self.assertAlmostEqual(result[0, 1], 111.195, places=3)

    def test_land_mask_input_requires_shapefile_components(self):
        with TemporaryDirectory() as directory:
            layer = Path(directory) / "countries.shp"
            for suffix in (".shp", ".shx", ".dbf", ".prj"):
                layer.with_suffix(suffix).touch()
            require_shapefile(layer)
            layer.with_suffix(".prj").unlink()
            with self.assertRaisesRegex(ValueError, "Missing shapefile component"):
                require_shapefile(layer)

    def test_attention_requires_an_unbroken_monthly_series(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / case_analysis.MONTHLY_INPUT
            pd.DataFrame({"date": ["2017-01-01"], "site_id": ["xixia"]}).to_csv(
                path, index=False
            )
            with self.assertRaisesRegex(ValueError, "one record per month"):
                case_analysis.attention_estimates(path)


if __name__ == "__main__":
    unittest.main()
