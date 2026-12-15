# Data Card — PopIntel Dataset (TEMPLATE)

> Copy to `docs/DATA_CARD.md` in Phase 6. Fill from `data/manifests/` and `reports/data_quality.json`. No estimated numbers.

| Source | Version / release | Licence | Files and SHA-256 | Coverage |
| :--- | :--- | :--- | :--- | :--- |
| UN WPP 2024 (+ Togo interim update 19 Jan 2026) | `{release}` | CC BY 3.0 IGO | `{from manifest}` | 1950–2023 estimates; 2024–2100 projections |
| World Bank WDI | `{retrieved_at}` | CC BY 4.0 | `{from manifest}` | `{indicators x countries}` |

- **Conventions:** persons (UN thousands x 1000), Jan-1 stocks, calendar-year flows, ISO3 keys.
- **Lineage:** World Bank series derived from UN WPP are disclosed in `indicator_lineage` and not independent corroboration.
- **Missingness:** per-indicator missing rates (from the quality report); no zero-imputation.
- **Known issues:** `{from report}`; the World Bank aggregate filter and coverage verified on `{date}`.
- **Sample bundle:** `data/sample/popintel_sample_v1.parquet`, built `{date}`, SHA-256 `{hash}`, 15 countries.
- **Excluded/deferred:** IHME (non-commercial, never redistributed), WCDE (v0.2.0).
