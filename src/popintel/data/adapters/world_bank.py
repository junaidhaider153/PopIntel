"""World Bank WDI API v2 asynchronous adapter (T4.0 / DATA-02 / DATA-05).

Fetches configured World Bank Development Indicators over HTTP/JSON with:
- Complete pagination across ``1..meta["pages"]`` for both ``/country`` and every indicator
- Strict dual aggregate exclusion via ``region.id == "NA"`` and ``region.value == "Aggregates"``
  (never filtering by country-name substrings; Namibia ``iso2Code == "NA"`` is preserved)
- Hard historical cutoff enforcement (``1950 <= year <= 2023``) and null preservation (zero
  coercion of ``null -> 0.0``)
- Exponential backoff on HTTP 429/5xx and transient network errors
- Explicit ``indicator_lineage`` registration for UN-derived World Bank cross-check series
  (``wb_population_total``, ``wb_tfr`` -> ``un_wpp_2024``)
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd  # type: ignore[import-untyped]

from popintel.config import (
    ModelingConfig,
    SourcesConfig,
    WorldBankIndicatorSpec,
    load_modeling_config,
    load_sources_config,
)
from popintel.data.base import IngestManifest, IngestMetrics, get_peak_rss_mb, write_manifest
from popintel.data.contracts import (
    WORLD_BANK_AGGREGATE_CODES,
    assert_no_zero_imputation,
    validate_country_demographics,
    validate_world_bank_countries,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError

_ISO3_RE = re.compile(r"^[A-Z]{3}$")
_ISO2_RE = re.compile(r"^[A-Z]{2}$")
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_NON_CLASS_INCOME_VALUES: frozenset[str] = frozenset({"", "Aggregates", "Not classified"})

_MIN_OBSERVED_YEAR = 1950


@dataclass(frozen=True, slots=True)
class WorldBankFetchResult:
    """Normalized World Bank API v2 payload ready for Pandera validation and DuckDB load."""

    countries_df: pd.DataFrame
    demographics_df: pd.DataFrame
    raw_country_records_total: int
    excluded_aggregates_count: int
    skipped_unmatched_iso3_count: int
    indicator_pages_fetched: dict[str, int]
    per_indicator_stats: dict[str, dict[str, int]]


def _normalize_optional_str(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text else None


def _parse_numeric_or_nan(raw: Any) -> float:
    """Parse a World Bank value preserving missing values as NaN (never 0.0)."""
    if raw is None:
        return float("nan")
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return float("nan")
        try:
            val = float(stripped)
        except ValueError:
            return float("nan")
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return float("nan")
    return val if math.isfinite(val) else float("nan")


def _extract_wb_pages_and_records(payload: Any, *, endpoint_label: str) -> tuple[int, list[Any]]:
    """Validate World Bank API v2 2-element JSON envelope [meta, records]."""
    if (
        isinstance(payload, list)
        and len(payload) == 1
        and isinstance(payload[0], dict)
        and "message" in payload[0]
    ):
        raise ValueError(f"World Bank API error on {endpoint_label}: {payload[0]['message']}")
    if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[0], dict):
        raise ValueError(
            f"Unexpected World Bank API v2 response shape on {endpoint_label}: "
            f"{type(payload).__name__}"
        )
    meta = payload[0]
    records = payload[1]
    total_pages = int(meta.get("pages", 0) or 0)
    if records is None:
        return total_pages, []
    if not isinstance(records, list):
        raise ValueError(
            f"Expected list of records from {endpoint_label}, got {type(records).__name__}"
        )
    return total_pages, records


class WorldBankAdapter:
    """Async httpx adapter for World Bank Development Indicators (API v2)."""

    def __init__(
        self,
        *,
        sources_cfg: SourcesConfig | None = None,
        modeling_cfg: ModelingConfig | None = None,
        max_concurrency: int = 4,
        max_retries: int = 5,
        backoff_base_seconds: float = 0.5,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.sources_cfg = sources_cfg or load_sources_config()
        self.modeling_cfg = modeling_cfg or load_modeling_config()
        self.wb_cfg = self.sources_cfg.world_bank_wdi
        self.source_id = self.wb_cfg.source_id
        self.hard_cutoff_year = self.modeling_cfg.temporal_protocol.hard_observed_cutoff_year
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_retries = max(1, int(max_retries))
        self.backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._transport = transport

    async def _get_json_with_backoff(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: dict[str, Any],
    ) -> Any:
        """Issue an async GET request with exponential backoff on 429/5xx/network errors."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = await client.get(path, params=params)
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    retry_after_hdr = response.headers.get("Retry-After")
                    delay = self.backoff_base_seconds * (2**attempt)
                    if retry_after_hdr is not None:
                        with contextlib.suppress(ValueError):
                            delay = max(delay, float(retry_after_hdr))
                    if attempt + 1 < self.max_retries:
                        await asyncio.sleep(delay)
                        continue
                    response.raise_for_status()
                response.raise_for_status()
                return response.json()
            except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
                last_error = exc
                is_retryable_status = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in _RETRYABLE_STATUS_CODES
                )
                is_network_err = isinstance(exc, httpx.RequestError)
                if (is_retryable_status or is_network_err) and attempt + 1 < self.max_retries:
                    await asyncio.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise

        assert last_error is not None
        raise last_error

    async def _fetch_paginated(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: dict[str, Any],
        *,
        endpoint_label: str,
    ) -> tuple[list[dict[str, Any]], int]:
        """Fetch every page (1..meta['pages']) of a World Bank API v2 paginated endpoint."""
        first_payload = await self._get_json_with_backoff(
            client,
            path,
            {**params, "page": 1},
        )
        total_pages, first_records = _extract_wb_pages_and_records(
            first_payload,
            endpoint_label=f"{endpoint_label}[page=1]",
        )
        all_records: list[dict[str, Any]] = [rec for rec in first_records if isinstance(rec, dict)]
        pages_fetched = 1

        if total_pages > 1:
            for page_num in range(2, total_pages + 1):
                payload = await self._get_json_with_backoff(
                    client,
                    path,
                    {**params, "page": page_num},
                )
                _, page_records = _extract_wb_pages_and_records(
                    payload,
                    endpoint_label=f"{endpoint_label}[page={page_num}]",
                )
                all_records.extend(rec for rec in page_records if isinstance(rec, dict))
                pages_fetched += 1

        return all_records, pages_fetched

    async def fetch_country_metadata_async(
        self,
        client: httpx.AsyncClient,
    ) -> tuple[pd.DataFrame, int, int]:
        """Fetch /v2/country across all pages and exclude every WB regional/income aggregate."""
        records, _ = await self._fetch_paginated(
            client,
            "/country",
            {"format": "json", "per_page": 1000},
            endpoint_label="/country",
        )
        excluded_aggregates = 0
        rows_by_iso3: dict[str, dict[str, Any]] = {}

        excl_reg_id = self.wb_cfg.exclude_aggregate_region_id
        excl_reg_val = self.wb_cfg.exclude_aggregate_region_value

        for rec in records:
            iso3 = str(rec.get("id") or "").strip().upper()
            raw_region = rec.get("region")
            region_obj: dict[str, Any] = raw_region if isinstance(raw_region, dict) else {}
            region_id = str(region_obj.get("id") or "").strip()
            region_val = str(region_obj.get("value") or "").strip()

            # Dual aggregate filter per configs/sources.yaml + DATA-02 (never name substrings)
            if (
                region_id == excl_reg_id
                or region_val == excl_reg_val
                or iso3 in WORLD_BANK_AGGREGATE_CODES
            ):
                excluded_aggregates += 1
                continue

            if not _ISO3_RE.match(iso3) or not region_id or not region_val:
                excluded_aggregates += 1
                continue

            name = _normalize_optional_str(rec.get("name"))
            if name is None:
                continue

            raw_iso2 = _normalize_optional_str(rec.get("iso2Code"))
            iso2 = (
                raw_iso2.upper()
                if raw_iso2 is not None and _ISO2_RE.match(raw_iso2.upper())
                else None
            )

            raw_income_obj = rec.get("incomeLevel")
            income_obj: dict[str, Any] = raw_income_obj if isinstance(raw_income_obj, dict) else {}
            raw_income = _normalize_optional_str(income_obj.get("value"))
            income_group = (
                raw_income
                if raw_income is not None and raw_income not in _NON_CLASS_INCOME_VALUES
                else None
            )

            rows_by_iso3[iso3] = {
                "iso3": iso3,
                "iso2": iso2,
                "country_name": name,
                "region_id": region_id,
                "region_value": region_val,
                "income_group": income_group,
            }

        ordered = [rows_by_iso3[k] for k in sorted(rows_by_iso3)]
        if ordered:
            df = pd.DataFrame(ordered)
        else:
            df = pd.DataFrame(
                {
                    "iso3": pd.Series(dtype="object"),
                    "iso2": pd.Series(dtype="object"),
                    "country_name": pd.Series(dtype="object"),
                    "region_id": pd.Series(dtype="object"),
                    "region_value": pd.Series(dtype="object"),
                    "income_group": pd.Series(dtype="object"),
                }
            )
        validated = validate_world_bank_countries(df)
        return validated, len(records), excluded_aggregates

    async def _fetch_single_indicator_async(
        self,
        client: httpx.AsyncClient,
        spec: WorldBankIndicatorSpec,
        *,
        valid_iso3: frozenset[str],
        semaphore: asyncio.Semaphore,
        ingested_at_utc: datetime,
    ) -> tuple[str, list[dict[str, Any]], int, dict[str, int]]:
        """Fetch all pages for one World Bank indicator and enforce cutoff + null hygiene."""
        async with semaphore:
            records, pages_fetched = await self._fetch_paginated(
                client,
                f"/country/all/indicator/{spec.code}",
                {
                    "format": "json",
                    "per_page": self.wb_cfg.per_page,
                    "date": f"{_MIN_OBSERVED_YEAR}:{self.hard_cutoff_year}",
                },
                endpoint_label=f"/indicator/{spec.code}",
            )

        deduped: dict[tuple[str, int], dict[str, Any]] = {}
        non_null_count = 0
        null_count = 0
        dropped_non_country = 0
        dropped_out_of_range_year = 0

        for rec in records:
            iso3 = str(rec.get("countryiso3code") or "").strip().upper()
            if iso3 not in valid_iso3:
                dropped_non_country += 1
                continue

            raw_year = rec.get("date")
            try:
                year = int(str(raw_year).strip())
            except (TypeError, ValueError):
                dropped_out_of_range_year += 1
                continue

            if year < _MIN_OBSERVED_YEAR or year > self.hard_cutoff_year:
                dropped_out_of_range_year += 1
                continue

            parsed_val = _parse_numeric_or_nan(rec.get("value"))
            key = (iso3, year)
            # If duplicate key appears across page boundaries, prefer a non-null observation.
            existing = deduped.get(key)
            if (
                existing is not None
                and not math.isnan(existing["value"])
                and math.isnan(parsed_val)
            ):
                continue

            deduped[key] = {
                "iso3": iso3,
                "year": year,
                "indicator_id": spec.canonical_id,
                "value": parsed_val,
                "observation_type": "observed",
                "variant": "medium",
                "source_id": self.source_id,
                "ingested_at_utc": ingested_at_utc,
            }

        ordered_rows = [deduped[k] for k in sorted(deduped)]
        for row in ordered_rows:
            if math.isnan(row["value"]):
                null_count += 1
            else:
                non_null_count += 1

        stats = {
            "total_rows": len(ordered_rows),
            "non_null_rows": non_null_count,
            "missing_rows": null_count,
            "dropped_non_country": dropped_non_country,
            "dropped_out_of_range_year": dropped_out_of_range_year,
            "pages_fetched": pages_fetched,
        }
        return spec.canonical_id, ordered_rows, pages_fetched, stats

    async def fetch_all_async(
        self,
        *,
        allowed_iso3: frozenset[str] | None = None,
    ) -> WorldBankFetchResult:
        """Fetch WB country metadata and all configured WDI indicators asynchronously."""
        ingested_at_utc = datetime.now(UTC).replace(tzinfo=None)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async with httpx.AsyncClient(
            base_url=self.wb_cfg.api_base_url,
            timeout=self.timeout_seconds,
            transport=self._transport,
            follow_redirects=True,
        ) as client:
            (
                countries_df,
                raw_country_total,
                excluded_aggregates,
            ) = await self.fetch_country_metadata_async(client)
            wb_iso3 = frozenset(str(code) for code in countries_df["iso3"].tolist())
            if allowed_iso3 is not None:
                valid_iso3 = wb_iso3 & allowed_iso3
                skipped_unmatched = len(wb_iso3 - allowed_iso3)
            else:
                valid_iso3 = wb_iso3
                skipped_unmatched = 0

            tasks = [
                self._fetch_single_indicator_async(
                    client,
                    spec,
                    valid_iso3=valid_iso3,
                    semaphore=semaphore,
                    ingested_at_utc=ingested_at_utc,
                )
                for spec in self.wb_cfg.indicators
            ]
            results = await asyncio.gather(*tasks)

        all_rows: list[dict[str, Any]] = []
        pages_by_ind: dict[str, int] = {}
        stats_by_ind: dict[str, dict[str, int]] = {}
        for canonical_id, rows, pages, stats in results:
            all_rows.extend(rows)
            pages_by_ind[canonical_id] = pages
            stats_by_ind[canonical_id] = stats

        if all_rows:
            demo_df = pd.DataFrame(all_rows)
            demo_df["year"] = demo_df["year"].astype("int64")
            demo_df["value"] = demo_df["value"].astype("float64")
        else:
            demo_df = pd.DataFrame(
                {
                    "iso3": pd.Series(dtype="object"),
                    "year": pd.Series(dtype="int64"),
                    "indicator_id": pd.Series(dtype="object"),
                    "value": pd.Series(dtype="float64"),
                    "observation_type": pd.Series(dtype="object"),
                    "variant": pd.Series(dtype="object"),
                    "source_id": pd.Series(dtype="object"),
                    "ingested_at_utc": pd.Series(dtype="datetime64[ns]"),
                }
            )

        raw_values = demo_df["value"].copy()
        validated_demo = validate_country_demographics(demo_df)
        assert_no_zero_imputation(raw_values, validated_demo["value"], label="world_bank_value")

        return WorldBankFetchResult(
            countries_df=countries_df,
            demographics_df=validated_demo,
            raw_country_records_total=raw_country_total,
            excluded_aggregates_count=excluded_aggregates,
            skipped_unmatched_iso3_count=skipped_unmatched,
            indicator_pages_fetched=pages_by_ind,
            per_indicator_stats=stats_by_ind,
        )

    def ingest_to_store(
        self,
        store: PopIntelStore,
        *,
        manifests_dir: Path | None = None,
    ) -> IngestManifest:
        """Fetch World Bank WDI indicators and load idempotently into an existing PopIntelStore."""
        t0 = time.perf_counter()

        existing_country_rows = store.execute("SELECT iso3 FROM countries").fetchall()
        if not existing_country_rows:
            raise NotReadyError(
                "Cannot ingest World Bank WDI before the canonical UN WPP country catalog exists. "
                "Run `popintel ingest --full` (or `--sample`) first."
            )
        allowed_iso3 = frozenset(str(r[0]) for r in existing_country_rows)

        existing_sources = {
            str(r[0]) for r in store.execute("SELECT source_id FROM data_sources").fetchall()
        }

        fetch_result = asyncio.run(self.fetch_all_async(allowed_iso3=allowed_iso3))

        conn = store.connection
        store.execute("BEGIN TRANSACTION")
        try:
            store.register_data_source(
                source_id=self.wb_cfg.source_id,
                publisher=self.wb_cfg.publisher,
                dataset_name=self.wb_cfg.release_name,
                release_version=self.sources_cfg.dataset_version,
                source_url=self.wb_cfg.api_base_url,
                license_name=self.wb_cfg.license,
                notes=(
                    "World Bank WDI API v2; aggregates filtered via region.id != 'NA' "
                    "and region.value != 'Aggregates'; historical cutoff <= 2023."
                ),
            )

            # Delete prior World Bank demographic facts first for idempotent re-ingest
            store.execute(
                "DELETE FROM country_demographics WHERE source_id = ?",
                [self.source_id],
            )

            # Enrich countries.income_group for matching ISO-3 entries (non-PK column update)
            updated_income_groups = 0
            for rec in fetch_result.countries_df.to_dict(orient="records"):
                iso3_val = str(rec["iso3"])
                inc_val = rec["income_group"]
                if iso3_val in allowed_iso3 and isinstance(inc_val, str) and inc_val:
                    store.execute(
                        "UPDATE countries SET income_group = ? WHERE iso3 = ?",
                        [inc_val, iso3_val],
                    )
                    updated_income_groups += 1

            # Register WB indicators (DuckDB FK-safe ON CONFLICT DO NOTHING)
            for spec in self.wb_cfg.indicators:
                store.execute(
                    """
                    INSERT INTO indicators (
                        indicator_id, source_id, source_code, indicator_name,
                        domain, unit, frequency, definition, is_derived, formula
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'annual', ?, FALSE, NULL)
                    ON CONFLICT (indicator_id) DO NOTHING
                    """,
                    [
                        spec.canonical_id,
                        self.source_id,
                        spec.code,
                        f"{spec.canonical_id} (World Bank {spec.code})",
                        spec.domain,
                        spec.unit,
                        f"World Bank WDI indicator {spec.code}",
                    ],
                )

            # Register mandatory upstream lineage rows (wb_population_total, wb_tfr -> un_wpp_2024)
            lineage_registered = 0
            for spec in self.wb_cfg.indicators:
                if (
                    spec.upstream_source_id is not None
                    and spec.upstream_source_id in existing_sources
                ):
                    store.register_indicator_lineage(
                        indicator_id=spec.canonical_id,
                        upstream_source_id=spec.upstream_source_id,
                        relationship_type="republished",
                        notes=(
                            f"World Bank WDI series {spec.code} republishes/derives from "
                            f"{spec.upstream_source_id}; do not treat as independent corroboration."
                        ),
                    )
                    lineage_registered += 1

            # Bulk-insert validated WB demographic rows
            if not fetch_result.demographics_df.empty:
                conn.register("_wb_demo_stage", fetch_result.demographics_df)
                try:
                    store.execute(
                        """
                        INSERT INTO country_demographics (
                            iso3, year, indicator_id, value, observation_type,
                            variant, source_id, ingested_at_utc
                        )
                        SELECT
                            iso3,
                            CAST(year AS INTEGER),
                            indicator_id,
                            CAST(value AS DOUBLE),
                            observation_type,
                            variant,
                            source_id,
                            CAST(ingested_at_utc AS TIMESTAMP)
                        FROM _wb_demo_stage
                        """
                    )
                finally:
                    with contextlib.suppress(Exception):
                        conn.unregister("_wb_demo_stage")

            wb_demo_count_row = store.execute(
                "SELECT COUNT(*) FROM country_demographics WHERE source_id = ?",
                [self.source_id],
            ).fetchone()
            wb_demo_count = int(wb_demo_count_row[0]) if wb_demo_count_row is not None else 0

            wb_ind_count_row = store.execute(
                "SELECT COUNT(*) FROM indicators WHERE source_id = ?",
                [self.source_id],
            ).fetchone()
            wb_ind_count = int(wb_ind_count_row[0]) if wb_ind_count_row is not None else 0

            nam_preserved = bool(
                (
                    (fetch_result.countries_df["iso3"] == "NAM")
                    & (fetch_result.countries_df["iso2"] == "NA")
                ).any()
            )
            store.execute("COMMIT")
        except Exception:
            store.execute("ROLLBACK")
            raise

        wall_seconds = round(time.perf_counter() - t0, 3)
        peak_ram_mb = round(get_peak_rss_mb(), 2)
        manifest = IngestManifest(
            source_id=self.source_id,
            publisher=self.wb_cfg.publisher,
            release_version=self.sources_cfg.dataset_version,
            license=self.wb_cfg.license,
            dataset_version=self.sources_cfg.dataset_version,
            schema_version=self.sources_cfg.schema_version,
            ingested_at_utc=datetime.now(UTC).isoformat(),
            files=(),
            metrics=IngestMetrics(
                wall_seconds=wall_seconds,
                peak_ram_mb=peak_ram_mb,
                row_counts={
                    "wb_country_metadata_valid": int(len(fetch_result.countries_df)),
                    "wb_indicators": wb_ind_count,
                    "wb_indicator_lineage": lineage_registered,
                    "wb_country_demographics": wb_demo_count,
                    "countries_income_group_updated": updated_income_groups,
                },
                diagnostics={
                    "raw_country_records_total": fetch_result.raw_country_records_total,
                    "excluded_aggregates_count": fetch_result.excluded_aggregates_count,
                    "skipped_unmatched_iso3_count": fetch_result.skipped_unmatched_iso3_count,
                    "namibia_iso2_preserved": nam_preserved,
                    "hard_cutoff_year": self.hard_cutoff_year,
                    "indicator_pages_fetched": fetch_result.indicator_pages_fetched,
                    "per_indicator_stats": fetch_result.per_indicator_stats,
                },
            ),
            notes="World Bank WDI API v2 ingest (T4.0).",
        )
        if manifests_dir is not None:
            write_manifest(manifest, manifests_dir)
        return manifest
