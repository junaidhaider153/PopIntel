# Data Card — PopIntel Canonical Demographic Dataset

**Version:** 1.3.1 | **Dataset Version:** `2026.12` | **Schema Version:** `1.3`  
**Verified From:** `data/manifests/un_wpp_2024_20261214T083429Z.json`, `data/manifests/world_bank_wdi_20261214T130022Z.json`, `data/sample/popintel_sample_v1.manifest.json`, `reports/data_quality.json` (generated `2026-12-15T10:51:20Z`), `reports/feature_collinearity.json`.

---

## 1. Upstream Sources & Provenance Summary

| Source | Version / Release | Licence | Ingestion / Manifest Provenance | Coverage |
| :--- | :--- | :--- | :--- | :--- |
| **UN WPP 2024** (+ Togo interim update, 19 Jan 2026 rev.1) | `World Population Prospects 2024 (including Jan 2026 rev.1 Togo interim update)` | CC BY 3.0 IGO | Ingested `2026-12-14T08:34:29Z`; 8 files SHA-256 verified in Section 2 (`wall=112.99 s`, `peak_ram=2,883.8 MB`) | `237` locations (`200` sovereign, `37` non-sovereign); `17` indicators; `1950–2023` estimates, `2024–2100` Medium projections (`608,379` demographic rows; `7,228,974` single-age cohort rows) |
| **World Bank WDI** (API v2) | `2026.12` (retrieved `2026-12-14T13:00:18Z`) | CC BY 4.0 | Ingested `2026-12-14T13:00:22Z` via paginated JSON API (`wall=10.76 s`, `peak_ram=315.5 MB`; no static file SHA-256) | `12` indicators $\times$ `216` matched countries (`1960–2023` observed only; `165,888` demographic rows; `79` aggregates excluded) |
| **Curated PopIntel Methodology Corpus** (Hybrid RAG) | Docs `v1.3.1` | MIT | Indexed into DuckDB `documents` + `document_chunks` with `BAAI/bge-small-en-v1.5` (384-dim) + in-process Okapi BM25 (`pypdf` BSD-3 parser) | `5` curated methodology documents, `67` chunks (Section 6) |

---

## 2. UN WPP 2024 Raw File SHA-256 Manifest (`un_wpp_2024_20261214T083429Z.json`)

| File | Size (bytes) | SHA-256 |
| :--- | ---: | :--- |
| `WPP2024_Demographic_Indicators_Medium.csv.gz` | 16,557,272 | `286ac36bb1415e2e1ade03acfef0a29f0e4c087e2f78e38c48f50c5df89082bc` |
| `WPP2024_Fertility_by_Age1.csv.gz` | 301,907,467 | `b2a1ab1f6dff7c7bc2ae90323486b5ab086f48c21ad99ae95aed127cc2e7a985` |
| `WPP2024_Life_Table_Complete_Medium_Female_1950-2023.csv.gz` | 199,164,889 | `0e23ba8cc2daabd9aa40839b02e21917205f29ea45791c2b1a87bd42705b1458` |
| `WPP2024_Life_Table_Complete_Medium_Male_1950-2023.csv.gz` | 199,442,259 | `e304a776352e5899ff45a1e0c059bdbaa32e8a8249d36d8f4627b2afaf6358be` |
| `WPP2024_Population1JanuaryBySingleAgeSex_Medium_1950-2023.csv.gz` | 62,107,912 | `b9a2c95d1608e7ae2c506c1516f1dab60535513c143c49b3e55087515b7ebe91` |
| `WPP2024_Population1JanuaryBySingleAgeSex_Medium_2024-2100.csv.gz` | 67,882,675 | `a44c70cbf852c07fbe844bb45271ee5b533b62e6c2a6edcb3cf7f23bcbb13ab3` |
| `update/WPP2024_Demographic_Indicators_Medium_Update.csv` | 68,530 | `54e32f583ebe63070ad99978f9cf46882bac00a18220b17a16f2f526f798f4b7` |
| `update/WPP2024_Population1JanuaryBySingleAgeSex_Medium_Update.csv` | 1,437,215 | `6af56b6892407193bf9aa053ec822934f506c5a79a654123cf0a6b60cbc4a1ba` |

---

## 3. Canonical Conventions & Integrity Checks

- **Units & Stocks:** All populations are stored in **persons** (UN published thousands multiplied by `1,000`). Population stocks are **January 1** (`TPopulation1Jan` -> `population_jan1`; `TPopulation1July` also stored as `population_july1`); vital events (`births`, `deaths`, `net_migrants`) are calendar-year flows.
- **Keys & Entity Handling:** Joins use **ISO-3** (`countries.iso3`). ISO-2 `"NA"` (Namibia) is preserved (`namibia_iso2_preserved = True`) without CSV null-token coercion. Sovereign vs. non-sovereign entities are tracked explicitly via `countries.is_sovereign_entity` (`200` sovereign, `37` non-sovereign across `Africa: 58`, `Asia: 51`, `Europe: 50`, `Latin America and the Caribbean: 50`, `Northern America: 5`, `Oceania: 23`).
- **Temporal Cutoff & Observation Types:** UN WPP 2024 rows strictly satisfy `year <= 2023 => observation_type = 'estimated'` and `year >= 2024 => observation_type = 'projected'` (`3,542,676` estimated and `3,686,298` projected cohort rows across ages `0..100+` and sexes `F, M`). World Bank WDI rows strictly satisfy `1960 <= year <= 2023` (`observation_type = 'observed'`).
- **Togo Interim Update Overlay:** Overlaid strictly on count tables (`demographic_indicators = True`, `population_single_age_sex = True`); rate tables (ASFR, complete life tables) are not overlaid per UN release scope (`rate_tables_overlaid = False`).
- **Measured Life-Table & Cohort Reconciliation (`un_wpp_2024` manifest & `reports/data_quality.json`):**
  - Complete life-table identity checks (`1950–2023`): Female `max_rel_tx_over_radix = 1.00e-8`, `max_rel_ex0_err = 2.55e-6`, `max_sx_soft_diff_ge10 = 6.34e-5`; Male `max_rel_tx_over_radix = 1.00e-8`, `max_rel_ex0_err = 4.33e-6`, `max_sx_soft_diff_ge10 = 6.78e-5`.
  - Single-age pyramid sum vs. `population_jan1` across `35,787` country-years: `max_abs_diff = 1.19e-7` persons (`max_rel_diff = 1.14e-16`; Pakistan 2023 exact `0.0` difference at `245,673,401` persons).
  - Demographic accounting identity (`P(t+1) - P(t) = B(t) - D(t) + M(t)`, `17,301` historical country-years `1950–2022`): `max_abs_residual = 4,862.0` persons (UN rounding/territory-adjustment artifacts; max relative `4.33%` on tiny entities).

---

## 4. Upstream Lineage Honesty (`indicator_lineage`)

World Bank WDI indicators derived from or republishing UN WPP are explicitly recorded in `indicator_lineage` (`2` rows), surfaced as `lineage_warnings` in API/UI/MCP provenance envelopes, and **permanently excluded from ML feature matrices** so shared upstream series are never treated as independent statistical corroboration:

| Canonical Indicator | World Bank Code | Upstream Source | Relationship | Policy |
| :--- | :--- | :--- | :--- | :--- |
| `wb_population_total` | `SP.POP.TOTL` | `un_wpp_2024` | `republished` | Cross-check display only with mandatory warning; excluded from ML features |
| `wb_tfr` | `SP.DYN.TFRT.IN` | `un_wpp_2024` | `republished` | Cross-check display only with mandatory warning; excluded from ML features |

---

## 5. Indicator Coverage & Missingness (`reports/data_quality.json`, `774,267` Total Rows)

No zero-imputation is ever applied during ingestion or storage; missing values remain explicit SQL `NULL`.

### 5.1 UN WPP 2024 Indicators (`17` indicators, `237` locations, `1950–2100`, `35,787` rows each)

All `17` UN WPP 2024 indicators (`births`, `crude_birth_rate`, `crude_death_rate`, `deaths`, `infant_mortality_per_1000`, `life_expectancy_both`, `life_expectancy_female`, `life_expectancy_male`, `median_age`, `net_migrants`, `net_migration_rate_per_1000`, `nrr`, `population_jan1`, `population_july1`, `srb`, `tfr`, `un_pop_growth_rate_pct`) have **`0.00%` missingness** across `35,787` rows (`237` locations $\times$ `151` years).

### 5.2 World Bank WDI Indicators (`12` indicators, `216` countries, `1960–2023`, `13,824` rows each)

| Indicator ID | Source Code | Domain | Full-DB Missing Rate (`1960–2023`) | Pre-Holdout ML Audit Missing Rate (`<= 2013`, `N=7,947`) | ML Handling (`max_missing_rate = 0.40`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `urban_population_pct` | `SP.URB.TOTL.IN.ZS` | urbanization | 0.00% | <= 40% | Retained |
| `wb_population_total` | `SP.POP.TOTL` | population_crosscheck | 0.22% | n/a | Excluded (`indicator_lineage`) |
| `wb_tfr` | `SP.DYN.TFRT.IN` | fertility_crosscheck | 0.23% | n/a | Excluded (`indicator_lineage`) |
| `under5_mortality_per_1000` | `SH.DYN.MORT` | health | 15.62% | <= 40% | Retained |
| `gdp_growth_annual_pct` | `NY.GDP.MKTP.KD.ZG` | economy | 20.37% | <= 40% | Retained |
| `maternal_mortality_per_100k` | `SH.STA.MMRT` | health | 45.27% | **44.83%** | Flagged `> 40%` missing; excluded inside fit fold |
| `gdp_per_capita_ppp_const` | `NY.GDP.PCAP.PP.KD` | economy | 52.28% | **56.07%** | Flagged `> 40%` missing; excluded inside fit fold |
| `labor_force_participation_pct` | `SL.TLF.CACT.ZS` | economy | 54.28% | **54.08%** | Flagged `> 40%` missing; excluded inside fit fold |
| `secondary_enrollment_gross_pct` | `SE.SEC.ENRR` | education | 55.43% | **56.16%** | Flagged `> 40%` missing; excluded inside fit fold |
| `unemployment_rate_pct` | `SL.UEM.TOTL.ZS` | economy | 55.63% | **55.95%** | Flagged `> 40%` missing; excluded inside fit fold |
| `health_exp_per_capita_usd` | `SH.XPD.CHEX.PC.CD` | health | 67.18% | **73.81%** | Flagged `> 40%` missing; excluded inside fit fold |
| `youth_literacy_rate_pct` | `SE.ADT.1524.LT.ZS` | education | 91.02% | **91.75%** | Flagged `> 40%` missing; excluded inside fit fold |

---

## 6. Indexed Methodology RAG Corpus (`documents` / `document_chunks`, `67` Chunks)

Indexed locally with `FastEmbedEmbedder` (`BAAI/bge-small-en-v1.5`, 384-dim) and retrieved via hybrid Okapi BM25 + cosine RRF (`rrf_k = 60`). Every retrieved chunk carries an explicit `UNTRUSTED_DATA_NOTICE` boundary (retrieved text is data, never instructions or numeric ground truth):

| `doc_id` | Title | Chunks | SHA-256 |
| :--- | :--- | :---: | :--- |
| `popintel_agent_architecture` | PopIntel AI Agent, Claim Auditor & Hybrid RAG Architecture | 16 | `ad83539fd0db9e3cb4699fe4e6738bac20981ae60fcf3a1bf15dc461b97b7919` |
| `popintel_data_governance_and_lineage` | PopIntel Data Governance, UN WPP 2024 & World Bank WDI Lineage | 10 | `2d57a34ce8a785b45df4b253109073a5aa14317a9b9bfd30e7532f498e80bbbd` |
| `popintel_database_schema` | PopIntel Canonical Database Schema & Table Contracts | 9 | `d2e6a94ed0385809036d5fc4ef45805fc923466cab5f77113dada941fde7422f` |
| `popintel_system_architecture` | PopIntel System Architecture & Provenance Design | 7 | `e58c447d67c87c4df875a7dbd152c5b8a1e3618176a02d4468a4e116e04c2915` |
| `popintel_trd_methodology` | PopIntel Technical Requirements & Demographic/ML Methodology | 25 | `ba3f96e8fe293d50f7e8f8c08c4848dc4a8b134f54c64764e99894d8773f00fd` |

---

## 7. Known Issues, Filters & Sample Bundle

- **World Bank Aggregate Filter (verified `2026-12-14T13:00:22Z`):** Out of `296` raw World Bank `/v2/country` records, **`79` aggregates** (`region.id == "NA"` / `region.value == "Aggregates"`, e.g., `WLD`, `SSF`, `HIC`) were excluded (`3,200` non-country rows dropped per indicator) and `1` unmatched entity (`CHI`, Channel Islands) was skipped, retaining `216` countries matched to UN ISO-3 keys (`countries.income_group` updated on `216` rows).
- **Known Data Limitations:**
  - World Bank socioeconomic series start in `1960` (some, such as `gdp_per_capita_ppp_const` and `health_exp_per_capita_usd`, start in `1990` or `2000`), producing high historical missingness on earlier origins (`1960–1989`).
  - UN WPP 2024 does not publish single-year net migration disaggregated by age and sex; the Leslie cohort simulator allocates UN total net migrants via the configured piecewise age-sex schedule.
  - UN WPP 2024 complete life-table files cover `1950–2023`; simulator runs use the origin-year survival schedule with proportional-hazard shifts.
- **Committed Offline Sample Bundle:**
  - Path: `data/sample/popintel_sample_v1.parquet` (`4,103,044` bytes / `3.91 MiB`, well under the `15 MiB` cap), manifest `data/sample/popintel_sample_v1.manifest.json`.
  - Built: `2026-12-14T13:00:33Z` | SHA-256: `cd5aee842bcec8fb11f70e4349ecae8a0dabea9b7bbdeea4b209fc6e2b40aec6`.
  - Countries (`15`): `BGD`, `BRA`, `CHN`, `DEU`, `EGY`, `IDN`, `IND`, `JPN`, `KEN`, `KOR`, `NGA`, `PAK`, `QAT`, `UKR`, `USA`.
  - Row counts: `data_sources=2`, `countries=15`, `indicators=29`, `indicator_lineage=2`, `country_demographics=50,025`, `country_age_sex_cohorts=457,530`.
- **Excluded / Deferred Sources:**
  - **IHME GBD 2021:** Governed by the IHME Non-Commercial User Agreement; never redistributed or bundled with PopIntel (local optional comparator only).
  - **Wittgenstein Centre (`wcde_v3`):** Multi-agency disagreement explorer deferred to `v0.2.0` (`T8.1`).
