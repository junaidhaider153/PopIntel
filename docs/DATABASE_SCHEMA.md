# Database Schema & Entity-Relationship Diagram — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Primary Engine:** DuckDB (`>=2.0`) + Parquet | **Executable DDL:** `sql/schema.sql`

---

## 1. Storage Architecture Rationale

At global scale (~237 countries × ~151 years × ~40 indicators $\approx$ 1.4M rows plus single-year cohorts), the entire canonical database occupies `< 250 MB` in DuckDB and `< 60 MB` as compressed Parquet. Embedding DuckDB eliminates Docker database orchestration while delivering sub-50 ms analytical window functions (`LAG`, rolling averages, embargo splits) and unified FTS + vector search. Every DDL statement in `sql/schema.sql` uses standard SQL types so the schema remains portable to PostgreSQL (`pgvector`) if multi-tenant cloud hosting is ever added in `v0.2+`.

---

## 2. Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    schema_meta {
        varchar key PK
        varchar value
    }
    data_sources ||--o{ indicators : publishes
    data_sources ||--o{ indicator_lineage : upstream_origin
    indicators ||--o{ indicator_lineage : has_lineage
    countries ||--o{ country_demographics : observed_for
    indicators ||--o{ country_demographics : measures
    data_sources ||--o{ country_demographics : sourced_from
    countries ||--o{ country_age_sex_cohorts : cohort_for
    data_sources ||--o{ country_age_sex_cohorts : sourced_from
    model_registry ||--o{ model_predictions : generates
    countries ||--o{ model_predictions : predicted_for
    countries ||--o{ forecast_results : simulated_for
    data_sources ||--o{ documents : publishes_doc
    documents ||--o{ document_chunks : split_into

    data_sources {
        varchar source_id PK
        varchar publisher
        varchar dataset_name
        varchar release_version
        timestamp retrieved_at_utc
        varchar source_url
        varchar license
        varchar file_sha256
    }

    countries {
        varchar iso3 PK
        varchar iso2
        int un_m49_code
        varchar country_name
        varchar region
        varchar subregion
        varchar income_group
        boolean is_sovereign_entity
    }

    indicators {
        varchar indicator_id PK
        varchar source_id FK
        varchar source_code
        varchar indicator_name
        varchar domain
        varchar unit
        boolean is_derived
        varchar formula
    }

    indicator_lineage {
        varchar indicator_id PK,FK
        varchar upstream_source_id PK,FK
        varchar relationship_type
        varchar notes
    }

    country_demographics {
        varchar iso3 PK,FK
        int year PK
        varchar indicator_id PK,FK
        double value
        varchar observation_type
        varchar variant PK
        varchar source_id PK,FK
        timestamp ingested_at_utc
    }

    country_age_sex_cohorts {
        varchar iso3 PK,FK
        int year PK
        int age_year PK
        varchar sex PK
        double population
        double asfr_per_1000
        double survival_ratio
        double net_migrants
        varchar observation_type
        varchar variant PK
        varchar source_id PK,FK
    }

    model_registry {
        varchar model_version PK
        varchar model_family
        varchar task_type
        varchar target_name
        int horizon_years
        varchar feature_schema_json
        varchar metrics_json
        int trained_cutoff_year
        varchar artifact_sha256
        boolean is_active
    }

    model_predictions {
        varchar prediction_id PK
        varchar model_version FK
        varchar iso3 FK
        int origin_year
        varchar target_name
        int horizon_years
        double point_estimate
        double pi80_lower
        double pi80_upper
        double pi90_lower
        double pi90_upper
        varchar predicted_class
        varchar shap_grouped_json
    }

    forecast_results {
        varchar scenario_id PK
        varchar iso3 PK,FK
        int origin_year
        int forecast_year PK
        varchar engine_name PK
        varchar assumptions_json
        double total_population
        double births
        double deaths
        double net_migration
        double median_age
        double working_age_share
        double dependency_ratio
    }

    documents {
        varchar doc_id PK
        varchar source_id FK
        varchar title
        varchar publisher
        varchar publication_date
        varchar file_sha256
    }

    document_chunks {
        varchar chunk_id PK
        varchar doc_id FK
        int page_number
        varchar section_heading
        varchar chunk_text
        float_384 embedding
    }
```

---

## 3. Critical Schema Constraints & Data Guards

1. **`observation_type` Enum Guard (`CHECK` constraint):** Strictly restricted to `'observed'`, `'estimated'`, `'projected'`, or `'derived'`. Every ML query uses a database view `v_ml_observed_panel` enforcing `observation_type IN ('observed', 'estimated') AND year <= 2023`.
2. **`trained_cutoff_year <= 2023` Guard:** Enforced directly on `model_registry` at the database level so no training script can accidentally register a model trained on UN WPP projected years.
3. **Single-Year Age-Sex Cohort Table (`country_age_sex_cohorts`):** Stores ages `0..100` (`age_year = 100` represents `100+`), `sex IN ('M', 'F')`, fertility schedules (`asfr_per_1000` for females `15..49`), cohort survival probabilities (`survival_ratio`), and net migration—providing direct input to `simulation/leslie.py`.
4. **Upstream Lineage Table (`indicator_lineage`):** Explicitly marks republished/derived series (e.g., World Bank `wb_population_total` -> `un_wpp_2024`, `relationship_type = 'derived_from'`) so statistical tools warn against double-counting.
5. **Conventions (ADR-017):** values are persons; stocks are Jan-1; flows are calendar-year; `net_migrants` in the cohort table is the UN *total* split by the configured age schedule (an assumption); `survival_ratio` is the stock-to-stock ratio `Lx(x+1)/Lx(x)` (ages 99 and 100: `Tx(100)/Tx(99)`), ADR-023. `schema_meta` records `schema_version`, `dataset_version`, `ingest_mode`.
6. **Executable guards:** `tests/unit/test_schema.py` runs `sql/schema.sql` in DuckDB and proves the enum guard, the `trained_cutoff_year` guard, duplicate-key rejection and that `v_ml_observed_panel` excludes projected and non-sovereign rows.
7. **Parquet Snapshot Layout:**
   ```text
   data/processed/parquet/
   ├── country_demographics/source_id=.../part-0.parquet
   ├── country_age_sex_cohorts/variant=medium/part-0.parquet
   └── sample_15_countries/popintel_sample.parquet
   ```
