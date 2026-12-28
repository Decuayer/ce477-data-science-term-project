# Data

| File | Rows | Columns | Description |
| --- | --- | --- | --- |
| `afad_earthquake_data_raw.csv` | 164,940 | 15 | Catalogue as downloaded from AFAD |
| `afad_earthquake_data_preprocessed.csv` | 153,439 | 36 | Analysis set prepared with [notebook 01](../notebooks/01_dataset_analysis.ipynb) |

## Source and collection

The records come from the [AFAD earthquake catalogue](https://deprem.afad.gov.tr/event-catalog) and were requested from the AFAD event web service in CSV format, with a minimum magnitude of 2.5 and a start date of 1 January 1995. The latest event is dated 5 October 2026. [Notebook 00](../notebooks/00_afad_earthquake_data_collection.ipynb) loads the saved file; it does not download new data.

The data belong to AFAD and remain subject to its terms of use. AFAD asks users to name it as the source; see [NOTICE.md](../NOTICE.md).

Since October 2026 the [web service](https://deprem.afad.gov.tr/event-service) returns only the latest 1,000 events, so this file cannot be downloaded again through the service in the same way.

## Raw catalogue

| Column | Type | Description | Missing |
| --- | --- | --- | --- |
| `Rms` | numeric | Travel-time residual (s) | 0 |
| `EventID` | integer | AFAD event identifier | 0 |
| `Location` | text | Place description | 1 |
| `Latitude`, `Longitude` | text | Epicentre in degrees (WGS84); many values are malformed, see below | 0 |
| `Depth` | numeric | Focal depth (km) | 0 |
| `Type` | category | Magnitude type: `Md`, `ML`, `Ml`, `Mw`, `MW`, `Mwp`, `Ms(BB)` | 0 |
| `Magnitude` | numeric | Reported magnitude, 2.5 to 7.7 | 0 |
| `Country` | category | Country | 5,372 |
| `Province`, `District` | category | Administrative units | 9,952 each |
| `Neighborhood` | category | Settlement | 36,178 |
| `Date` | datetime | Origin time (UTC), `M/D/YYYY h:mm:ss AM/PM` | 0 |
| `isEventUpdate` | Boolean | Whether the record was revised | 0 |
| `lastUpdateDate` | datetime | Time of the revision | 164,004 |

## Preprocessed catalogue

No values are missing.

| Column | Type | Description |
| --- | --- | --- |
| `datetime`, `year` | datetime, integer | Origin time (UTC) and its year |
| `latitude`, `longitude` | numeric | Repaired epicentre, limited to 34–44° N and 24–46° E |
| `depth` | numeric | Focal depth (km), 0 to 262.5 |
| `magnitude` | numeric | Reported magnitude, 2.5 to 7.7 |
| `type` | category | Magnitude type as reported |
| `rms` | numeric | Travel-time residual (s), below 50 |
| `province` | category | Province; `Offshore / Sea` where the raw value is missing |
| `magnitude_class` | ordinal | `Micro (<3.0)`, `Minor (3.0-3.9)`, `Light (4.0-4.9)`, `Moderate (5.0-5.9)`, `Strong+ (>=6.0)` |
| `depth_class` | ordinal | `Shallow (0-30 km)`, `Intermediate (30-70 km)`, `Deep (>70 km)` |
| `*_norm` (5) | numeric | Min–max scaled latitude, longitude, depth, magnitude and rms |
| `*_std` (5) | numeric | Standardised versions of the same attributes |
| `type_grouped` | category | `type` with rare values grouped as `Other` |
| `type_ML`, `type_Md`, `type_Ml`, `type_Mw`, `type_Other` | binary | One-hot encoding of `type_grouped`; these five columns appear twice in the committed file |
| `PCA1`, `PCA2`, `PCA3` | numeric | First three principal components of the standardised attributes |
| `is_major` | binary | 1 if the magnitude is at least 5.0 |

## Known quality issues

- **Coordinates:** about 82% of the raw coordinates have a misplaced or repeated decimal separator. They are restored in notebook 01; 1,609 records outside the study area are removed.
- **Default depth:** 19.2% of the events in the analysis set have a depth of exactly 7.00 km, probably a value assigned when the depth could not be determined.
- **Magnitude type:** `Mw` and `MW` both denote moment magnitude, and `ML` and `Ml` local magnitude. The spelling depends on the period.
- **Residuals:** 14,082 `Rms` values have probably lost their decimal separator. The filter `rms < 50` therefore removed 9,892 events that were probably valid.
- **Coverage:** 1997 is missing completely, and few events are recorded before 1999.
- **Regeneration:** the current code of notebook 01 does not reproduce this file exactly. It keeps 801 events with unrecoverable coordinates at the median position and writes 154,240 rows and 31 columns.
- **Offshore label:** `Offshore / Sea` also includes events on land in neighbouring countries.

The [final report](../reports/final-report.pdf) (Sections III and IV) discusses these issues in detail.
