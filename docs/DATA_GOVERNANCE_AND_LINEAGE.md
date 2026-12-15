# Data Governance, Source Inventory & Lineage — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Executable Config:** `configs/sources.yaml`

---

## 1. Authoritative Source Inventory

| Source ID | Publisher & Release | Coverage | License | Ingestion Mode | Role in PopIntel |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `un_wpp_2024` | UN DESA Population Division — **World Population Prospects 2024** (incl. **19 Jan 2026 rev.1** Togo interim update; next revision postponed to **11 July 2027**) | 237 countries/areas; `1950–2023` estimates, `2024–2100` projections | CC BY 3.0 IGO | Bulk CSV (zero auth) + optional UN Data Portal API (requires bearer token) | Primary demographic & single-year age-sex cohort ground truth |
| `world_bank_wdi` | World Bank Group — **World Development Indicators** (Indicators API v2) | ~217 sovereign economies (after filtering `region.id != "NA"`); `1960–2024+` | CC BY 4.0 | Keyless async REST API (`api.worldbank.org/v2`) | Socioeconomic, education, health & urbanization covariates |
| `wcde_v3` | Wittgenstein Centre / IIASA — **WIC 2023 v3.3 / Zenodo WIC3.005** (KC et al., 2024; V15 2025–2026) | 200 countries; `2020–2100` across SSP1–5 + migration variants | Open Access (`doi:10.5281/zenodo.20447835`) | Zenodo / WCDE CSV download (v0.2.0; pin exact version + md5) | Primary open-licensed comparator for the Multi-Agency Disagreement Explorer (deferred, ADR-015) |
| `ihme_gbd_2021` | IHME — **GBD 2021 Fertility & Population Forecasts** (*The Lancet*, 2024; `doi:10.6069/f659-na47`) | 204 countries/territories; `1950–2100` | **IHME Free-of-Charge Non-Commercial User Agreement** (non-commercial only; no redistribution) | User-supplied local CSV from GHDx (v0.2.0 optional) | Optional non-commercial scientific comparator (never bundled in MIT repo) |

---

## 2. Four Non-Negotiable Governance Rules

1. **The `<= 2023` Observation Ceiling (UN WPP 2024):**
   Because UN WPP 2024 historical estimates conclude in `2023` and WPP 2026 has been postponed to July 2027, values for `2024`, `2025`, and `2026` in WPP 2024 are *modeled UN projections*, not census counts. PopIntel tags all `year <= 2023` WPP records as `estimated` and all `year >= 2024` records as `projected`, sealing `projected` rows completely out of ML training and evaluation.
2. **World Bank Aggregate Exclusion (Verified):**
   World Bank's `/v2/country/all/indicator/{code}` mixes 47+ regional and income aggregates (`WLD`, `SSF`, `HIC`, `LMC`, `EAS`) directly with countries. Live verification of `/v2/country?format=json&per_page=400` confirms aggregates carry `region: {"id": "NA", "value": "Aggregates"}`. `world_bank.py` builds the authoritative sovereign whitelist where `region.id != "NA" and region.value != "Aggregates"` and drops all aggregate entities before ingestion (never match country-name substrings like `"Arab"`, which falsely removes United Arab Emirates).
3. **Upstream Lineage Tracking (Avoiding Double-Counting):**
   Our World in Data (OWID) and World Bank core population series (`SP.POP.TOTL`, `SP.DYN.TFRT.IN`) republish or reconcile UN WPP estimates. PopIntel records these links in `indicator_lineage` (`relationship_type = 'derived_from'`) and prohibits treating them as independent statistical corroboration. Note: OWID's legacy `github.com/owid/owid-datasets` repository is deprecated; any optional OWID editorial cross-check uses the modern Grapher Chart Data API (`ourworldindata.org/grapher/{slug}.csv`).
4. **Immutable Raw Snapshots & Missingness Honesty:**
   Raw files are stored unchanged in `data/raw/` with SHA-256 hashes logged to `data/manifests/`. Missing observations remain `NULL`/`NaN` in DuckDB and are handled solely via fold-isolated median imputation + explicit `_is_missing` binary indicators inside ML pipelines.

---

## 3. Curated 15-Country Quickstart Sample (`--sample`, ADR-016)

The sample is a **committed parquet** (`data/sample/popintel_sample_v1.parquet`, cap 15 MB, manifest with SHA-256) produced once by `popintel build-sample` after the first successful full ingest; UN (CC BY 3.0 IGO) and World Bank (CC BY 4.0) licences permit redistribution with attribution. Unit tests use synthetic fixtures instead. To guarantee `< 60 second` onboarding without multi-hundred-MB downloads, `configs/sources.yaml` defines 15 demographically diverse nations spanning every demographic transition stage and edge case:
- **Youth Momentum & Transition:** `PAK`, `NGA`, `EGY`, `KEN`, `IDN`, `BGD`, `IND`
- **Aging & Ultra-Low Fertility:** `JPN`, `KOR`, `CHN`, `DEU`, `BRA`
- **Migration-Supported & Outliers:** `USA`, `QAT` (extreme labor-migration outlier), `UKR` (exogenous conflict/displacement shock for honest ML error analysis)

---

## 4. Practical Ingestion Notes (verified 2026-12-11)
- **Files used (all `*.csv.gz`, UTF-8 BOM, about 0.6 GB):** `WPP2024_Demographic_Indicators_Medium`, `WPP2024_Population1JanuaryBySingleAgeSex_Medium_1950-2023` and `_2024-2100`, `WPP2024_Fertility_by_Age1`, `WPP2024_Life_Table_Complete_Medium_{Female,Male}_1950-2023`. Optional reference variants: see `un_reference_variants` in `configs/sources.yaml`.
- **Read with DuckDB, not pandas:** `read_csv` with explicit `names=[...]`, projection and `LocTypeName = 'Country/Area'` pushdown. The ASFR file has 25.2 M rows across all locations; the life tables 4.1 M rows each.
- **Case collision:** life tables have both `lx` (survivors) and `Lx` (person-years). DuckDB auto-detect silently renames the second to `Lx_1` (executed 2026-12-11). Name them explicitly (`Lx_person_years`).
- **Namibia:** `ISO2_code == "NA"` must not be NA-coerced; join on `ISO3_code`.
- **Units & stocks:** thousands to persons; Jan-1 stocks; flows are calendar-year (see `docs/TRD.md` §2.7). The Jan-1 projection file runs to `Time = 2101`; drop years above 2100.
- **Togo interim update (19 Jan 2026):** eleven `*_Medium_Update.csv` files (in `WPP2024_CSV_files_update.zip`). Overlay `TGO` in `WPP2024_Demographic_Indicators_Medium_Update.csv` and `WPP2024_Population1JanuaryBySingleAgeSex_Medium_Update.csv`. The zip also contains `WPP2024_Fertility_by_Age1_Medium_Update.csv` (revised birth counts; ASFR rates unchanged), which is not applied because PopIntel reads rates. Next full WPP revision: **11 July 2027**.
- **Official variants for validation:** UN publishes `Instant replacement zero migration`, `Momentum`, `Zero migration`, `Constant fertility`, `No change` single-age files for 2024–2100. They are projections: reference only, never ML ground truth.
- **IHME legal boundary:** MIT code, non-commercial non-redistributable IHME data; WCDE is the default open comparator when the explorer is built (v0.2.0). WCDE records are versioned (V14 to V15 in 2026): pin version and md5.
- **DuckDB FTS** needs network on first `INSTALL`; default retrieval is in-process BM25 (vector search is built in).
- **World Bank API** (adapter built in Phase 3, T4.0) was not re-verified from the v1.3 sandbox (no access); verify the aggregate filter and indicator coverage with the Phase 1 live probe and record results in `reports/data_quality.json`.
