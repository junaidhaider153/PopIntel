"""Reproducible data-quality summary report generator (T1.8 / DATA-06)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from popintel.config import load_modeling_config
from popintel.db.store import PopIntelStore


class DataSourceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    publisher: str
    dataset_name: str
    release_version: str
    license: str
    file_sha256: str | None = None
    notes: str | None = None


class CountryCoverageStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_countries: int
    sovereign_countries: int
    non_sovereign_entities: int
    regions: dict[str, int]
    namibia_iso2_preserved: bool | None = None


class IndicatorQualityStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    indicator_id: str
    source_id: str
    domain: str
    unit: str
    country_count: int
    year_min: int | None = None
    year_max: int | None = None
    total_rows: int
    missing_rows: int
    missing_rate: float


class DemographicsQualityStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_rows: int
    year_min: int | None = None
    year_max: int | None = None
    estimated_max_year: int | None = None
    projected_min_year: int | None = None
    projected_max_year: int | None = None
    observation_type_counts: dict[str, int]
    indicators: tuple[IndicatorQualityStats, ...]


class CohortsQualityStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_rows: int
    country_count: int
    year_min: int | None = None
    year_max: int | None = None
    age_min: int | None = None
    age_max: int | None = None
    sexes: tuple[str, ...]
    observation_type_counts: dict[str, int]
    pyramid_vs_indicator_compared_country_years: int
    pyramid_vs_indicator_max_abs_diff_persons: float
    pyramid_vs_indicator_max_rel_diff: float


class AccountingIdentitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_estimated_identity_year: int
    checked_country_years: int
    max_abs_residual_persons: float
    max_residual_pct_of_pop: float


class LineageRecordSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    indicator_id: str
    upstream_source_id: str
    relationship_type: str
    notes: str | None = None


class DataQualityReport(BaseModel):
    """Canonical reports/data_quality.json payload (DATA-06)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    schema_meta: dict[str, str]
    sources: tuple[DataSourceSummary, ...]
    country_coverage: CountryCoverageStats
    demographics: DemographicsQualityStats
    cohorts: CohortsQualityStats
    accounting_identity: AccountingIdentitySummary
    indicator_lineage: tuple[LineageRecordSummary, ...]


def generate_data_quality_report(
    store: PopIntelStore,
    *,
    output_path: Path | None = None,
    max_estimated_identity_year: int | None = None,
) -> DataQualityReport:
    """Compute a deterministic data-quality report from a PopIntelStore (read-only safe)."""
    schema_meta = store.get_schema_meta()

    src_rows = store.execute(
        """
        SELECT source_id, publisher, dataset_name, release_version, license, file_sha256, notes
        FROM data_sources
        ORDER BY source_id
        """
    ).fetchall()
    sources = tuple(
        DataSourceSummary(
            source_id=str(r[0]),
            publisher=str(r[1]),
            dataset_name=str(r[2]),
            release_version=str(r[3]),
            license=str(r[4]),
            file_sha256=None if r[5] is None else str(r[5]),
            notes=None if r[6] is None else str(r[6]),
        )
        for r in src_rows
    )

    c_row = store.execute(
        """
        SELECT
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE is_sovereign_entity) AS sovereign,
            COUNT(*) FILTER (WHERE NOT is_sovereign_entity) AS non_sovereign
        FROM countries
        """
    ).fetchone()
    reg_rows = store.execute(
        "SELECT region, COUNT(*) FROM countries GROUP BY region ORDER BY region"
    ).fetchall()
    nam_row = store.execute("SELECT iso2 FROM countries WHERE iso3 = 'NAM'").fetchone()
    namibia_ok: bool | None = None if nam_row is None else (nam_row[0] == "NA")

    country_coverage = CountryCoverageStats(
        total_countries=int(c_row[0]) if c_row else 0,
        sovereign_countries=int(c_row[1]) if c_row else 0,
        non_sovereign_entities=int(c_row[2]) if c_row else 0,
        regions={str(r[0]): int(r[1]) for r in reg_rows},
        namibia_iso2_preserved=namibia_ok,
    )

    demo_span = store.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            MIN(year) AS year_min,
            MAX(year) AS year_max,
            MAX(year) FILTER (WHERE observation_type IN ('observed', 'estimated')) AS est_max,
            MIN(year) FILTER (WHERE observation_type = 'projected') AS proj_min,
            MAX(year) FILTER (WHERE observation_type = 'projected') AS proj_max
        FROM country_demographics
        """
    ).fetchone()
    demo_obs_rows = store.execute(
        """
        SELECT observation_type, COUNT(*)
        FROM country_demographics
        GROUP BY observation_type
        ORDER BY observation_type
        """
    ).fetchall()
    ind_rows = store.execute(
        """
        SELECT
            i.indicator_id,
            i.source_id,
            i.domain,
            i.unit,
            COUNT(DISTINCT cd.iso3) AS country_count,
            MIN(cd.year) AS year_min,
            MAX(cd.year) AS year_max,
            COUNT(cd.iso3) AS total_rows,
            COUNT(*) FILTER (WHERE cd.iso3 IS NOT NULL AND cd.value IS NULL) AS missing_rows
        FROM indicators i
        LEFT JOIN country_demographics cd
            ON i.indicator_id = cd.indicator_id AND i.source_id = cd.source_id
        GROUP BY i.indicator_id, i.source_id, i.domain, i.unit
        ORDER BY i.indicator_id, i.source_id
        """
    ).fetchall()

    ind_stats: list[IndicatorQualityStats] = []
    for r in ind_rows:
        tot = int(r[7])
        miss = int(r[8])
        rate = (float(miss) / float(tot)) if tot > 0 else 0.0
        ind_stats.append(
            IndicatorQualityStats(
                indicator_id=str(r[0]),
                source_id=str(r[1]),
                domain=str(r[2]),
                unit=str(r[3]),
                country_count=int(r[4]),
                year_min=None if r[5] is None else int(r[5]),
                year_max=None if r[6] is None else int(r[6]),
                total_rows=tot,
                missing_rows=miss,
                missing_rate=round(rate, 6),
            )
        )

    demographics = DemographicsQualityStats(
        total_rows=int(demo_span[0]) if demo_span else 0,
        year_min=None if (not demo_span or demo_span[1] is None) else int(demo_span[1]),
        year_max=None if (not demo_span or demo_span[2] is None) else int(demo_span[2]),
        estimated_max_year=None if (not demo_span or demo_span[3] is None) else int(demo_span[3]),
        projected_min_year=None if (not demo_span or demo_span[4] is None) else int(demo_span[4]),
        projected_max_year=None if (not demo_span or demo_span[5] is None) else int(demo_span[5]),
        observation_type_counts={str(r[0]): int(r[1]) for r in demo_obs_rows},
        indicators=tuple(ind_stats),
    )

    coh_span = store.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT iso3) AS country_count,
            MIN(year) AS year_min,
            MAX(year) AS year_max,
            MIN(age_year) AS age_min,
            MAX(age_year) AS age_max
        FROM country_age_sex_cohorts
        """
    ).fetchone()
    coh_sexes = store.execute(
        "SELECT DISTINCT sex FROM country_age_sex_cohorts ORDER BY sex"
    ).fetchall()
    coh_obs = store.execute(
        """
        SELECT observation_type, COUNT(*)
        FROM country_age_sex_cohorts
        GROUP BY observation_type
        ORDER BY observation_type
        """
    ).fetchall()
    rec_row = store.execute(
        """
        WITH pyr AS (
            SELECT iso3, year, variant, source_id, SUM(population) AS pyr_pop
            FROM country_age_sex_cohorts
            GROUP BY iso3, year, variant, source_id
        ),
        ind AS (
            SELECT iso3, year, variant, source_id, value AS ind_pop
            FROM country_demographics
            WHERE indicator_id = 'population_jan1' AND value IS NOT NULL
        )
        SELECT
            COUNT(*) AS compared,
            MAX(ABS(pyr.pyr_pop - ind.ind_pop)) AS max_abs,
            MAX(ABS(pyr.pyr_pop - ind.ind_pop) / NULLIF(ind.ind_pop, 0)) AS max_rel
        FROM pyr
        JOIN ind
          ON pyr.iso3 = ind.iso3
         AND pyr.year = ind.year
         AND pyr.variant = ind.variant
         AND pyr.source_id = ind.source_id
        """
    ).fetchone()

    cohorts = CohortsQualityStats(
        total_rows=int(coh_span[0]) if coh_span else 0,
        country_count=int(coh_span[1]) if coh_span else 0,
        year_min=None if (not coh_span or coh_span[2] is None) else int(coh_span[2]),
        year_max=None if (not coh_span or coh_span[3] is None) else int(coh_span[3]),
        age_min=None if (not coh_span or coh_span[4] is None) else int(coh_span[4]),
        age_max=None if (not coh_span or coh_span[5] is None) else int(coh_span[5]),
        sexes=tuple(str(r[0]) for r in coh_sexes),
        observation_type_counts={str(r[0]): int(r[1]) for r in coh_obs},
        pyramid_vs_indicator_compared_country_years=int(rec_row[0]) if rec_row else 0,
        pyramid_vs_indicator_max_abs_diff_persons=(
            float(rec_row[1]) if rec_row and rec_row[1] is not None else 0.0
        ),
        pyramid_vs_indicator_max_rel_diff=(
            float(rec_row[2]) if rec_row and rec_row[2] is not None else 0.0
        ),
    )

    max_est_yr = (
        load_modeling_config().temporal_protocol.hard_observed_cutoff_year - 1
        if max_estimated_identity_year is None
        else max_estimated_identity_year
    )
    acct_row = store.execute(
        """
        WITH wide AS (
            SELECT
                iso3,
                year,
                MAX(CASE WHEN indicator_id = 'population_jan1' THEN value END) AS pop,
                MAX(CASE WHEN indicator_id = 'births' THEN value END) AS births,
                MAX(CASE WHEN indicator_id = 'deaths' THEN value END) AS deaths,
                MAX(CASE WHEN indicator_id = 'net_migrants' THEN value END) AS net_mig
            FROM country_demographics
            WHERE observation_type IN ('observed', 'estimated')
              AND year <= ?
              AND variant = 'medium'
              AND source_id = 'un_wpp_2024'
            GROUP BY iso3, year
        ),
        paired AS (
            SELECT
                cur.iso3,
                cur.year,
                cur.pop AS p_start,
                nxt.pop AS p_end,
                cur.births,
                cur.deaths,
                cur.net_mig
            FROM wide cur
            JOIN wide nxt ON cur.iso3 = nxt.iso3 AND cur.year + 1 = nxt.year
            WHERE cur.year <= ?
              AND cur.pop IS NOT NULL AND cur.pop > 0
              AND nxt.pop IS NOT NULL AND nxt.pop > 0
              AND cur.births IS NOT NULL
              AND cur.deaths IS NOT NULL
              AND cur.net_mig IS NOT NULL
        )
        SELECT
            COUNT(*) AS checked,
            MAX(ABS(p_end - (p_start + births - deaths + net_mig))) AS max_abs_res,
            MAX(100.0 * ABS(p_end - (p_start + births - deaths + net_mig)) / p_start) AS max_pct_res
        FROM paired
        """,
        [max_est_yr + 1, max_est_yr],
    ).fetchone()

    accounting_identity = AccountingIdentitySummary(
        max_estimated_identity_year=max_est_yr,
        checked_country_years=int(acct_row[0]) if acct_row else 0,
        max_abs_residual_persons=(
            float(acct_row[1]) if acct_row and acct_row[1] is not None else 0.0
        ),
        max_residual_pct_of_pop=(
            float(acct_row[2]) if acct_row and acct_row[2] is not None else 0.0
        ),
    )

    lin_rows = store.execute(
        """
        SELECT indicator_id, upstream_source_id, relationship_type, notes
        FROM indicator_lineage
        ORDER BY indicator_id, upstream_source_id
        """
    ).fetchall()
    lineage = tuple(
        LineageRecordSummary(
            indicator_id=str(r[0]),
            upstream_source_id=str(r[1]),
            relationship_type=str(r[2]),
            notes=None if r[3] is None else str(r[3]),
        )
        for r in lin_rows
    )

    report = DataQualityReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        schema_meta=schema_meta,
        sources=sources,
        country_coverage=country_coverage,
        demographics=demographics,
        cohorts=cohorts,
        accounting_identity=accounting_identity,
        indicator_lineage=lineage,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)

    return report
