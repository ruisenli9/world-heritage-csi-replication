# Data sources and input formats

## Normalized UNESCO JSON

The study snapshot is a UTF-8 JSON array of 1,248 records in the original record order. The record fields are `id`, `name`, `country` (semicolon-separated State Party names), `countries` (array), `region`, `category`, `criteria`, `inscription_year` (integer), `lat`, `lon`, `source_url`, `description`, `name_by_lang`, `description_by_lang` and `aliases`.

The `metadata` object supplies `secondary_dates`, `images_urls`, `videos_urls`, `area_hectares`, `danger`, `danger_list`, `transboundary`, `components_count` and `ingest_source`. Language coverage uses the keys `en`, `fr`, `es`, `ru`, `ar` and `zh`. English description length counts words in the English-language field; language coverage measures the presence of fields across the six languages. The reference year for time since inscription is 2026; the latest inscription year in the inventory is 2025.

Source: UNESCO World Heritage Centre, [WHC001](https://data.unesco.org/explore/dataset/whc001/). The live export can differ in schema and coverage from the study snapshot. To verify the study snapshot, pass `--snapshot-sha256` with the value `839cf22202f71fb9e6e558da4a7826b422191ea6af0328340fb264b90d2a98ff`.

## Spatial and development inputs

[Natural Earth Admin 0 Countries, 1:110 million](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/), version 5.1.1, provides the analytical land mask and the fields `ISO_A3`, `ADM0_A3`, `GDP_MD`, `POP_EST` and `INCOME_GRP`. GDP per capita is `GDP_MD × 10⁶ / POP_EST`. Spatial estimates use a 1° grid, a Gaussian bandwidth of 400 km, a cutoff of 700 km and a minimum effective sample size of two.

Supply the Natural Earth `.shp` file alongside its `.shx`, `.dbf` and `.prj` files.

## Xixia case CSVs

| Filename | Fields used |
| --- | --- |
| `Dataset_Xixia_Monthly_Public_Media_Visibility.csv` | `date` (first day of each month), `site_id` (`xixia`), `wiki_views`, `media_mentions`. January 2017 to April 2026, inclusive (112 months). |
| `Dataset_Xixia_Annual_Observed_CSI_2017_2025.csv` | `academic_silence`, `public_silence`, `media_silence`, `policy_silence`, `csi_pca`, `csi_entropy`, `csi_hybrid`, `csi_equal`, `csi_expert`. |

The case tables draw on [Wikimedia Analytics](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html), the [GDELT Project](https://www.gdeltproject.org/data.html) and the [UNESCO Xixia property records](https://whc.unesco.org/en/list/1736/documents/). The monthly interrupted time series measures attention, not change in CSI. The transformed post-inscription indicator is 100 × (exp(β₂) − 1) on the count-plus-one scale. The fitted contrast for the event month also includes the slope-change term β₃.
