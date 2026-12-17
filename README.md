# World Heritage Cultural Silence Index

The Cultural Silence Index (CSI) combines measures of linguistic silence, documentation silence, institutional silence and governance exposure for 1,248 properties on the 2025 UNESCO World Heritage List. The analysis combines principal component analysis and entropy weighting and compares results across alternative weighting schemes.

## Installation

Install the dependencies in a Python 3.13.5 virtual environment:

```sh
python -m pip install -r requirements.txt
```

## Data

Use the normalized 2025 UNESCO inventory described in [Data sources and input formats](INPUTS.md), which also specifies the inventory checksum and the spatial and case-study inputs.

## Analysis

```sh
python -m csi_replication --snapshot path/to/inventory.json --output output
```

The command returns property scores, dimension weights, State Party summaries and sensitivity estimates. The following options extend the analysis:

| Argument | Outputs |
| --- | --- |
| `--natural-earth countries.shp` | GDP per capita comparison, regional and inscription-cohort summaries, and a global 1° CSI grid (GeoTIFF). |
| `--case-dir path/to/xixia` | Interrupted time-series estimates of public and media attention and a comparison of annual case-index weighting schemes. |

## Licence

[MIT License](LICENSE)
