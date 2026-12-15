-- PopIntel Canonical Relational & Analytical Schema (DuckDB primary / PostgreSQL portable)
-- Enforces observation_type separation, source provenance, upstream lineage, and cohort storage.
-- Conventions (ADR-017): population values are PERSONS (UN thousands x 1000 at ingestion); `year` is the UN `Time`
-- value; population stocks are Jan-1 stocks, flows (births, deaths, ASFR, migrants) are calendar-year-`year` values.

CREATE TABLE IF NOT EXISTS schema_meta (
    key                 VARCHAR PRIMARY KEY,   -- 'schema_version' | 'dataset_version' | 'ingest_mode' (sample|full) | 'built_at_utc'
    value               VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS data_sources (
    source_id           VARCHAR PRIMARY KEY,
    publisher           VARCHAR NOT NULL,
    dataset_name        VARCHAR NOT NULL,
    release_version     VARCHAR NOT NULL,
    retrieved_at_utc    TIMESTAMP NOT NULL,
    source_url          VARCHAR NOT NULL,
    license             VARCHAR NOT NULL,
    file_sha256         VARCHAR,
    notes               VARCHAR
);

CREATE TABLE IF NOT EXISTS countries (
    iso3                VARCHAR(3) PRIMARY KEY,
    iso2                VARCHAR(2),
    un_m49_code         INTEGER,
    country_name        VARCHAR NOT NULL,
    region              VARCHAR NOT NULL,
    subregion           VARCHAR,
    income_group        VARCHAR,
    is_sovereign_entity BOOLEAN NOT NULL DEFAULT TRUE,  -- pragmatic ML-eligibility flag; rule in configs/sources.yaml country_filters
    valid_from_year     INTEGER DEFAULT 1950,
    valid_to_year       INTEGER
);

CREATE TABLE IF NOT EXISTS indicators (
    indicator_id        VARCHAR PRIMARY KEY,
    source_id           VARCHAR NOT NULL REFERENCES data_sources(source_id),
    source_code         VARCHAR NOT NULL,
    indicator_name      VARCHAR NOT NULL,
    domain              VARCHAR NOT NULL,
    unit                VARCHAR NOT NULL,
    frequency           VARCHAR NOT NULL DEFAULT 'annual',
    definition          VARCHAR,
    is_derived          BOOLEAN NOT NULL DEFAULT FALSE,
    formula             VARCHAR
);

CREATE TABLE IF NOT EXISTS indicator_lineage (
    indicator_id        VARCHAR NOT NULL REFERENCES indicators(indicator_id),
    upstream_source_id  VARCHAR NOT NULL REFERENCES data_sources(source_id),
    relationship_type   VARCHAR NOT NULL, -- 'republished' | 'derived_from' | 'reconciled_with'
    notes               VARCHAR,
    PRIMARY KEY (indicator_id, upstream_source_id)
);

CREATE TABLE IF NOT EXISTS country_demographics (
    iso3                VARCHAR(3) NOT NULL REFERENCES countries(iso3),
    year                INTEGER NOT NULL,
    indicator_id        VARCHAR NOT NULL REFERENCES indicators(indicator_id),
    value               DOUBLE,
    observation_type    VARCHAR NOT NULL CHECK (observation_type IN ('observed', 'estimated', 'projected', 'derived')),
    variant             VARCHAR NOT NULL DEFAULT 'medium',
    source_id           VARCHAR NOT NULL REFERENCES data_sources(source_id),
    ingested_at_utc     TIMESTAMP NOT NULL,
    PRIMARY KEY (iso3, year, indicator_id, variant, source_id)
);

CREATE TABLE IF NOT EXISTS country_age_sex_cohorts (
    iso3                VARCHAR(3) NOT NULL REFERENCES countries(iso3),
    year                INTEGER NOT NULL,
    age_year            INTEGER NOT NULL CHECK (age_year >= 0 AND age_year <= 100),
    sex                 VARCHAR(1) NOT NULL CHECK (sex IN ('M', 'F')),
    population          DOUBLE NOT NULL CHECK (population >= 0),
    asfr_per_1000       DOUBLE,           -- Populated for sex='F', ages 15..49 (calendar-year `year` rate)
    survival_ratio      DOUBLE,           -- Stock ratio S(x)=Lx(x+1)/Lx(x) for x<=98; ages 99 and 100: Tx(100)/Tx(99) (combined 99+ closure); ADR-023
    net_migrants        DOUBLE,           -- UN TOTAL net migrants split by the config age-sex schedule (an assumption, not UN data)
    observation_type    VARCHAR NOT NULL CHECK (observation_type IN ('observed', 'estimated', 'projected')),
    variant             VARCHAR NOT NULL DEFAULT 'medium',
    source_id           VARCHAR NOT NULL REFERENCES data_sources(source_id),
    PRIMARY KEY (iso3, year, age_year, sex, variant, source_id)
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_version       VARCHAR PRIMARY KEY,
    model_family        VARCHAR NOT NULL,
    task_type           VARCHAR NOT NULL CHECK (task_type IN ('regression', 'classification', 'clustering', 'cohort_sim')),
    target_name         VARCHAR NOT NULL,
    horizon_years       INTEGER,
    feature_schema_json VARCHAR NOT NULL,
    hyperparams_json    VARCHAR NOT NULL,
    metrics_json        VARCHAR NOT NULL,
    dataset_version     VARCHAR NOT NULL,
    trained_cutoff_year INTEGER NOT NULL CHECK (trained_cutoff_year <= 2023),
    artifact_sha256     VARCHAR NOT NULL,
    artifact_path       VARCHAR NOT NULL,
    created_at_utc      TIMESTAMP NOT NULL,
    is_active           BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS model_predictions (
    prediction_id       VARCHAR PRIMARY KEY,
    model_version       VARCHAR NOT NULL REFERENCES model_registry(model_version),
    iso3                VARCHAR(3) NOT NULL REFERENCES countries(iso3),
    origin_year         INTEGER NOT NULL,
    target_name         VARCHAR NOT NULL,
    horizon_years       INTEGER NOT NULL,
    point_estimate      DOUBLE NOT NULL,
    pi80_lower          DOUBLE,
    pi80_upper          DOUBLE,
    pi90_lower          DOUBLE,
    pi90_upper          DOUBLE,
    predicted_class     VARCHAR,
    class_probs_json    VARCHAR,
    shap_grouped_json   VARCHAR,
    created_at_utc      TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS forecast_results (
    scenario_id         VARCHAR NOT NULL,
    iso3                VARCHAR(3) NOT NULL REFERENCES countries(iso3),
    origin_year         INTEGER NOT NULL,
    forecast_year       INTEGER NOT NULL,
    engine_name         VARCHAR NOT NULL, -- 'leslie_cohort' | 'un_wpp_medium' | 'wcde_v3_ssp2' | 'ihme_gbd_2021'
    assumptions_json    VARCHAR NOT NULL,
    total_population    DOUBLE NOT NULL,
    births              DOUBLE,
    deaths              DOUBLE,
    net_migration       DOUBLE,
    median_age          DOUBLE,
    working_age_share   DOUBLE,
    dependency_ratio    DOUBLE,
    created_at_utc      TIMESTAMP NOT NULL,
    PRIMARY KEY (scenario_id, iso3, forecast_year, engine_name)
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id              VARCHAR PRIMARY KEY,
    source_id           VARCHAR REFERENCES data_sources(source_id),
    title               VARCHAR NOT NULL,
    publisher           VARCHAR NOT NULL,
    publication_date    VARCHAR,
    source_url          VARCHAR,
    file_sha256         VARCHAR NOT NULL,
    ingested_at_utc     TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id            VARCHAR PRIMARY KEY,
    doc_id              VARCHAR NOT NULL REFERENCES documents(doc_id),
    page_number         INTEGER,
    section_heading     VARCHAR,
    chunk_text          VARCHAR NOT NULL,
    embedding           FLOAT[384]        -- BAAI/bge-small-en-v1.5 (384 dims)
);

-- Indexes for analytical query speed
CREATE INDEX IF NOT EXISTS idx_demo_iso_year ON country_demographics(iso3, year);
CREATE INDEX IF NOT EXISTS idx_demo_obs_type ON country_demographics(observation_type, indicator_id);
CREATE INDEX IF NOT EXISTS idx_cohorts_iso_year ON country_age_sex_cohorts(iso3, year, variant);
CREATE INDEX IF NOT EXISTS idx_preds_iso_origin ON model_predictions(iso3, origin_year, model_version);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(doc_id);

-- Canonical ML view enforcing hard <=2023 observed/estimated cutoff and sovereign-only filter
CREATE OR REPLACE VIEW v_ml_observed_panel AS
SELECT
    cd.iso3,
    c.country_name,
    c.region,
    c.income_group,
    cd.year,
    cd.indicator_id,
    cd.value,
    cd.observation_type,
    cd.variant,
    cd.source_id
FROM country_demographics cd
JOIN countries c ON cd.iso3 = c.iso3
WHERE c.is_sovereign_entity = TRUE
  AND cd.observation_type IN ('observed', 'estimated')
  AND cd.year <= 2023;
