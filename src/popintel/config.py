"""Typed configuration loader for PopIntel YAML configs and runtime environment settings."""

from __future__ import annotations

import functools
import math
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ISO3_RE = re.compile(r"^[A-Z]{3}$")


def resolve_repo_root() -> Path:
    """Resolve the PopIntel repository root across editable installs and serverless bundles.

    Resolution order:
    1. Explicit ``POPINTEL_REPO_ROOT`` environment variable (if set and existing).
    2. Editable source tree parent (``Path(__file__).resolve().parents[2]``) when ``configs/``
       exists.
    3. ``Path.cwd()`` and up to 3 parent directories containing ``configs/sources.yaml``.
    4. Fallback to ``Path(__file__).resolve().parents[2]``.
    """
    env_root = os.environ.get("POPINTEL_REPO_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).resolve()
        if candidate.is_dir():
            return candidate

    editable_root = Path(__file__).resolve().parents[2]
    if (editable_root / "configs" / "sources.yaml").is_file():
        return editable_root

    cwd = Path.cwd().resolve()
    for ancestor in (cwd, *cwd.parents[:3]):
        if (ancestor / "configs" / "sources.yaml").is_file():
            return ancestor

    return editable_root


DEFAULT_CONFIG_DIR = resolve_repo_root() / "configs"
DEFAULT_ENV_FILE = Path(".env")


class _StrictYamlModel(BaseModel):
    """Immutable base model for all YAML configuration blocks (rejects unknown keys)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_iso3(code: str) -> str:
    if not ISO3_RE.match(code):
        raise ValueError(f"Expected 3-letter uppercase ISO3 code, got {code!r}")
    return code


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}, got {type(loaded).__name__}")
    return loaded


# ---------------------------------------------------------------------------
# configs/sources.yaml
# ---------------------------------------------------------------------------


class UnDownloadConfig(_StrictYamlModel):
    base_url: str
    update_zip_url: str
    dest_dir: str
    url_status: str

    @field_validator("base_url", "update_zip_url")
    @classmethod
    def _must_be_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"Download URL must use https://, got {value!r}")
        return value


class UnFileSpec(_StrictYamlModel):
    filename: str
    update_filename: str | None = None
    update_filename_not_applied: str | None = None
    observation_type: Literal["observed", "estimated", "projected"] | None = None
    observation_type_rule: str | None = None

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        if not value.endswith(".csv.gz"):
            raise ValueError(f"UN WPP file must be gzipped .csv.gz, got {value!r}")
        if "Abridged" in value:
            raise ValueError(f"Abridged life tables are forbidden; use Complete ({value!r})")
        return value


class UnWppConfig(_StrictYamlModel):
    source_id: str
    publisher: str
    release_name: str
    license: str
    portal_url: str
    methodology_pdf_url: str
    historical_cutoff_year: int = Field(le=2023)
    projection_start_year: int
    projection_end_year: int
    location_type_filter: str
    download: UnDownloadConfig
    files: dict[str, UnFileSpec]

    @model_validator(mode="after")
    def _validate_un_invariants(self) -> UnWppConfig:
        if self.projection_start_year != self.historical_cutoff_year + 1:
            raise ValueError(
                "projection_start_year must equal historical_cutoff_year + 1 "
                f"({self.projection_start_year} != {self.historical_cutoff_year + 1})"
            )
        if self.projection_end_year < self.projection_start_year:
            raise ValueError("projection_end_year must be >= projection_start_year")
        for key, spec in self.files.items():
            if key.startswith(("fertility_", "mortality_")) and spec.update_filename is not None:
                raise ValueError(
                    f"Rate table '{key}' must not apply an interim update overlay "
                    f"({spec.update_filename!r})"
                )
        return self


class WorldBankIndicatorSpec(_StrictYamlModel):
    code: str
    canonical_id: str
    domain: str
    unit: str
    upstream_source_id: str | None = None


class WorldBankConfig(_StrictYamlModel):
    source_id: str
    publisher: str
    release_name: str
    license: str
    api_base_url: str
    exclude_aggregate_region_id: str
    exclude_aggregate_region_value: str
    per_page: int = Field(gt=0)
    indicators: tuple[WorldBankIndicatorSpec, ...] = Field(min_length=1)


class WcdeConfig(_StrictYamlModel):
    source_id: str
    publisher: str
    release_name: str
    license: str
    portal_url: str
    zenodo_doi: str
    scenarios: tuple[str, ...] = Field(min_length=1)
    tier: str
    pin_required: bool
    doi_status: str
    base_year: int


class IhmeConfig(_StrictYamlModel):
    source_id: str
    publisher: str
    release_name: str
    license: str
    redistributable: Literal[False]
    required_attribution: str
    portal_url: str
    tier: str

    @field_validator("license")
    @classmethod
    def _validate_non_commercial_license(cls, value: str) -> str:
        if "CC BY" in value.upper() or "Non-Commercial" not in value:
            raise ValueError("ihme_gbd_2021 license must reflect IHME Non-Commercial terms")
        return value


class SampleBundleConfig(_StrictYamlModel):
    description: str
    path: str
    manifest_path: str
    max_size_mb: int = Field(gt=0, le=15)
    build_command: str
    countries_iso3: tuple[str, ...]

    @field_validator("countries_iso3")
    @classmethod
    def _validate_countries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != 15:
            raise ValueError(
                f"sample_bundle.countries_iso3 must have 15 countries, got {len(value)}"
            )
        validated = tuple(_validate_iso3(code) for code in value)
        if len(set(validated)) != len(validated):
            raise ValueError("sample_bundle.countries_iso3 must not contain duplicates")
        return validated


class UnIndicatorSpec(_StrictYamlModel):
    un_column: str
    canonical_id: str
    unit: str
    scale: float = Field(gt=0.0)
    domain: str


class DerivedIndicatorSpec(_StrictYamlModel):
    canonical_id: str
    source: str
    formula: str


class CountryFiltersConfig(_StrictYamlModel):
    non_sovereign_iso3: tuple[str, ...]
    min_population_for_ml_persons: int = Field(ge=0)

    @field_validator("non_sovereign_iso3")
    @classmethod
    def _validate_iso3_list(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_validate_iso3(code) for code in value)


class UnReferenceVariantsConfig(_StrictYamlModel):
    reference_only: Literal[True]
    files: dict[str, str]


class SourcesConfig(_StrictYamlModel):
    dataset_version: str
    schema_version: str
    un_wpp_2024: UnWppConfig
    world_bank_wdi: WorldBankConfig
    wcde_v3: WcdeConfig
    ihme_gbd_2021: IhmeConfig
    sample_bundle: SampleBundleConfig
    un_indicator_map: tuple[UnIndicatorSpec, ...] = Field(min_length=1)
    derived_indicators: tuple[DerivedIndicatorSpec, ...] = Field(min_length=1)
    country_filters: CountryFiltersConfig
    un_reference_variants: UnReferenceVariantsConfig

    @model_validator(mode="after")
    def _validate_required_un_columns(self) -> SourcesConfig:
        columns = {item.un_column for item in self.un_indicator_map}
        required = {"TPopulation1Jan", "TFR", "NRR", "SRB", "NetMigrations"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(f"un_indicator_map missing required columns: {missing}")
        return self


# ---------------------------------------------------------------------------
# configs/modeling.yaml
# ---------------------------------------------------------------------------


class RollingOriginFold(_StrictYamlModel):
    fold_id: str
    eval_origin: int
    train_origin_end: int
    calibration_origins: tuple[int, int]
    fit_origin_end: int

    @model_validator(mode="after")
    def _validate_order(self) -> RollingOriginFold:
        cal_lo, cal_hi = self.calibration_origins
        if cal_lo > cal_hi:
            raise ValueError(f"{self.fold_id}: calibration start ({cal_lo}) > end ({cal_hi})")
        return self


class TemporalProtocolConfig(_StrictYamlModel):
    hard_observed_cutoff_year: int = Field(le=2023)
    allowed_observation_types: tuple[Literal["observed", "estimated"], ...] = Field(min_length=1)
    forecast_horizon_years: int = Field(ge=1)
    population_stock: Literal["jan1"]
    embargo_gap_years: int = Field(ge=1)
    first_origin_year: int
    rolling_origin_folds: tuple[RollingOriginFold, ...] = Field(min_length=1)
    country_holdout_folds: int = Field(ge=2)

    @model_validator(mode="after")
    def _validate_embargo_arithmetic(self) -> TemporalProtocolConfig:
        if self.embargo_gap_years < self.forecast_horizon_years:
            raise ValueError(
                f"embargo_gap_years ({self.embargo_gap_years}) must be >= "
                f"forecast_horizon_years ({self.forecast_horizon_years})"
            )
        seen_ids: set[str] = set()
        for fold in self.rolling_origin_folds:
            if fold.fold_id in seen_ids:
                raise ValueError(f"Duplicate fold_id: {fold.fold_id!r}")
            seen_ids.add(fold.fold_id)
            cal_lo, cal_hi = fold.calibration_origins
            if fold.train_origin_end + self.embargo_gap_years > fold.eval_origin:
                raise ValueError(
                    f"{fold.fold_id}: outer embargo violated "
                    f"(train_origin_end={fold.train_origin_end} + {self.embargo_gap_years} "
                    f"> eval_origin={fold.eval_origin})"
                )
            if cal_hi > fold.train_origin_end:
                raise ValueError(
                    f"{fold.fold_id}: calibration window end ({cal_hi}) exceeds "
                    f"train_origin_end ({fold.train_origin_end})"
                )
            if fold.fit_origin_end + self.embargo_gap_years > cal_lo:
                raise ValueError(
                    f"{fold.fold_id}: inner embargo violated "
                    f"(fit_origin_end={fold.fit_origin_end} + {self.embargo_gap_years} "
                    f"> calibration_start={cal_lo})"
                )
            if fold.eval_origin + self.forecast_horizon_years > self.hard_observed_cutoff_year:
                raise ValueError(
                    f"{fold.fold_id}: eval_origin + horizon "
                    f"({fold.eval_origin + self.forecast_horizon_years}) exceeds "
                    f"hard_observed_cutoff_year ({self.hard_observed_cutoff_year})"
                )
        return self


class TargetSpec(_StrictYamlModel):
    name: str
    formula: str
    unit: str


class GrowthClassThresholds(_StrictYamlModel):
    negative_lt: float
    low_lt: float
    moderate_lt: float

    @model_validator(mode="after")
    def _validate_strict_order(self) -> GrowthClassThresholds:
        if not (self.negative_lt < self.low_lt < self.moderate_lt):
            raise ValueError(
                "growth_class_thresholds must satisfy negative_lt < low_lt < moderate_lt"
            )
        return self


class TargetsConfig(_StrictYamlModel):
    primary_regression: TargetSpec
    secondary_regression: TargetSpec
    growth_class_thresholds: GrowthClassThresholds


class BootstrapConfig(_StrictYamlModel):
    enabled: bool
    n_resamples: int = Field(ge=100)
    resample_unit: str
    ci_level: float = Field(gt=0.0, lt=1.0)


class KnownShockSpec(_StrictYamlModel):
    id: str
    years: tuple[int, ...] = Field(min_length=1)
    scope: str
    affects: tuple[str, ...] = Field(min_length=1)


class EvaluationConfig(_StrictYamlModel):
    reported_metrics: tuple[str, ...] = Field(min_length=1)
    headline_metric: str
    bootstrap: BootstrapConfig
    worst_error_table_size: int = Field(ge=1)
    known_shocks: tuple[KnownShockSpec, ...] = Field(min_length=1)
    report_sensitivity_excluding_flagged_shocks: bool
    vintage_caveat: str

    @model_validator(mode="after")
    def _validate_metrics(self) -> EvaluationConfig:
        if any("mase" in m.lower() for m in self.reported_metrics):
            raise ValueError("reported_metrics must not use 'mase'; use 'rel_mae_vs_persistence'")
        if self.headline_metric not in self.reported_metrics:
            raise ValueError(
                f"headline_metric {self.headline_metric!r} must be listed in reported_metrics"
            )
        return self


class ModelSelectionPolicyConfig(_StrictYamlModel):
    tuning_folds: tuple[str, ...] = Field(min_length=1)
    sealed_holdout_fold: str
    tuning_method: str
    max_grid_points_per_model: int = Field(ge=1)
    selection_metric: str
    freeze_before_holdout: bool
    holdout_evaluations_allowed: Literal[1]


class FeatureGovernanceConfig(_StrictYamlModel):
    max_missing_rate_for_feature: float = Field(gt=0.0, lt=1.0)
    max_vif_warning_threshold: float = Field(gt=1.0)
    imputation_strategy: str
    lag_years: tuple[int, ...] = Field(min_length=1)
    rolling_window_years: tuple[int, ...] = Field(min_length=1)
    shap_domain_groups: dict[str, tuple[str, ...]]


class ClassificationCandidatesConfig(_StrictYamlModel):
    mode: str
    baselines: tuple[str, ...] = Field(min_length=1)
    extended_standalone: tuple[str, ...]


class CandidatesConfig(_StrictYamlModel):
    regression: tuple[str, ...] = Field(min_length=1)
    classification: ClassificationCandidatesConfig

    @field_validator("regression")
    @classmethod
    def _must_include_dual_baselines(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        required = {"persistence_baseline", "demographic_momentum_baseline"}
        missing = sorted(required - set(value))
        if missing:
            raise ValueError(f"candidates.regression missing mandatory baselines: {missing}")
        return value


class UncertaintyConfig(_StrictYamlModel):
    conformal_method: str
    target_coverage_levels: tuple[float, ...] = Field(min_length=1)
    coverage_reported_as: str

    @field_validator("target_coverage_levels")
    @classmethod
    def _validate_levels(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        for level in value:
            if not (0.0 < level < 1.0):
                raise ValueError(f"Coverage level must be in (0, 1), got {level}")
        return value


class ExplainabilityConfig(_StrictYamlModel):
    shap_model_selection: str
    additivity_tolerance: float = Field(gt=0.0)

    @field_validator("shap_model_selection")
    @classmethod
    def _must_not_use_holdout(cls, value: str) -> str:
        if "holdout" in value.lower():
            raise ValueError("shap_model_selection must not select on the sealed holdout")
        return value


class ClusteringConfig(_StrictYamlModel):
    preprocessing: str
    algorithms: tuple[str, ...] = Field(min_length=1)
    kmeans_k_range: tuple[int, ...] = Field(min_length=1)
    twin_trajectory_window_years: int = Field(ge=1)
    twin_metric: str
    twin_features: tuple[str, ...] = Field(min_length=1)
    twin_exclude_same_country: bool
    twin_max_end_year: int


class MigrationAgeScheduleConfig(_StrictYamlModel):
    method: str
    band_shares: dict[str, float]
    band_shape: dict[str, str]
    sex_split: dict[str, float]

    @model_validator(mode="after")
    def _validate_shares(self) -> MigrationAgeScheduleConfig:
        if any(share < 0.0 for share in self.band_shares.values()):
            raise ValueError("migration_age_schedule.band_shares values must be non-negative")
        band_total = sum(self.band_shares.values())
        if not math.isclose(band_total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"migration_age_schedule.band_shares must sum to 1.0, got {band_total}"
            )
        if any(share < 0.0 for share in self.sex_split.values()):
            raise ValueError("migration_age_schedule.sex_split values must be non-negative")
        sex_total = sum(self.sex_split.values())
        if not math.isclose(sex_total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"migration_age_schedule.sex_split must sum to 1.0, got {sex_total}")
        return self


class ReplacementTfrConfig(_StrictYamlModel):
    method: str
    fallback: float = Field(gt=0.0)


class DividendWindowConfig(_StrictYamlModel):
    peak_tolerance_pp: float = Field(gt=0.0)
    max_total_dependency_ratio: float = Field(gt=0.0)


class SimulatorInputBoundsConfig(_StrictYamlModel):
    tfr_target: tuple[float, float]
    life_expectancy_delta_years: tuple[float, float]
    annual_migration_shock_persons: tuple[int, int]
    migration_multiplier: tuple[float, float]
    tfr_convergence_years: tuple[int, int]

    @model_validator(mode="after")
    def _validate_bounds(self) -> SimulatorInputBoundsConfig:
        for field_name in (
            "tfr_target",
            "life_expectancy_delta_years",
            "annual_migration_shock_persons",
            "migration_multiplier",
            "tfr_convergence_years",
        ):
            lo, hi = getattr(self, field_name)
            if lo >= hi:
                raise ValueError(f"input_bounds.{field_name} requires low < high, got ({lo}, {hi})")
        return self


class UnVariantCrosscheckConfig(_StrictYamlModel):
    enabled: bool
    pairs: dict[str, str]


class CohortSimulatorConfig(_StrictYamlModel):
    age_max: int = Field(ge=1)
    sex_ratio_at_birth_default: float = Field(gt=0.0)
    use_country_srb: bool
    default_horizon_years: int = Field(ge=1)
    max_horizon_years: int = Field(ge=1)
    tfr_path: Literal["linear_to_target"]
    tfr_default_convergence_years: int = Field(ge=1)
    asfr_shape: str
    mortality_shift_method: str
    mortality_default_convergence_years: int = Field(ge=1)
    migration_baseline_window_years: int = Field(ge=1)
    migration_timing: str
    migration_age_schedule: MigrationAgeScheduleConfig
    replacement_tfr: ReplacementTfrConfig
    dividend_window: DividendWindowConfig
    input_bounds: SimulatorInputBoundsConfig
    backtest_validation_origins: tuple[int, ...] = Field(min_length=1)
    backtest_horizon_years: int = Field(ge=1)
    backtest_modes: dict[str, str]
    oracle_mode_max_mape_total_pop_pct: float = Field(gt=0.0)
    un_variant_crosscheck: UnVariantCrosscheckConfig

    @model_validator(mode="after")
    def _validate_horizons(self) -> CohortSimulatorConfig:
        if self.default_horizon_years > self.max_horizon_years:
            raise ValueError("default_horizon_years must be <= max_horizon_years")
        if 2023 + self.max_horizon_years > 2100:
            raise ValueError("2023 + max_horizon_years must not exceed UN projection end (2100)")
        return self


class PerformanceConfig(_StrictYamlModel):
    sim_latency_design_ms: int = Field(gt=0)
    sim_latency_p95_slo_ms: int = Field(gt=0)
    sim_latency_ci_guard_ms: int = Field(gt=0)
    api_p95_slo_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_latency_order(self) -> PerformanceConfig:
        if not (
            self.sim_latency_design_ms < self.sim_latency_p95_slo_ms < self.sim_latency_ci_guard_ms
        ):
            raise ValueError(
                "performance must satisfy sim_latency_design_ms < "
                "sim_latency_p95_slo_ms < sim_latency_ci_guard_ms"
            )
        return self


class ModelingConfig(_StrictYamlModel):
    random_seed: int
    temporal_protocol: TemporalProtocolConfig
    targets: TargetsConfig
    evaluation: EvaluationConfig
    model_selection_policy: ModelSelectionPolicyConfig
    feature_governance: FeatureGovernanceConfig
    candidates: CandidatesConfig
    uncertainty: UncertaintyConfig
    explainability: ExplainabilityConfig
    clustering: ClusteringConfig
    cohort_simulator: CohortSimulatorConfig
    performance: PerformanceConfig

    @model_validator(mode="after")
    def _validate_cross_section_invariants(self) -> ModelingConfig:
        cutoff = self.temporal_protocol.hard_observed_cutoff_year
        fold_ids = [f.fold_id for f in self.temporal_protocol.rolling_origin_folds]
        pol = self.model_selection_policy
        if pol.sealed_holdout_fold != fold_ids[-1] or pol.sealed_holdout_fold in pol.tuning_folds:
            raise ValueError(
                "model_selection_policy: sealed_holdout_fold must be the last fold "
                "and excluded from tuning_folds"
            )
        if not set(pol.tuning_folds) <= set(fold_ids):
            raise ValueError("model_selection_policy: tuning_folds must exist in rolling folds")
        for origin in self.cohort_simulator.backtest_validation_origins:
            if origin + self.cohort_simulator.backtest_horizon_years > cutoff:
                raise ValueError(
                    f"Backtest origin {origin} + horizon "
                    f"{self.cohort_simulator.backtest_horizon_years} exceeds cutoff {cutoff}"
                )
        twin_end = self.clustering.twin_max_end_year + self.clustering.twin_trajectory_window_years
        if twin_end > cutoff:
            raise ValueError(
                f"twin_max_end_year + twin_trajectory_window_years ({twin_end}) "
                f"exceeds cutoff {cutoff}"
            )
        return self


# ---------------------------------------------------------------------------
# configs/agent.yaml
# ---------------------------------------------------------------------------


class SpikeConfig(_StrictYamlModel):
    prompts: int = Field(ge=1)
    min_schema_valid_rate: float = Field(gt=0.0, le=1.0)


class OrchestratorConfig(_StrictYamlModel):
    framework: str
    default_provider: Literal["ollama", "gemini", "openai", "anthropic"]
    default_model: str
    temperature: float = Field(ge=0.0, le=2.0)
    max_tool_calls_per_turn: int = Field(ge=1)
    timeout_seconds: dict[str, int]
    output_mode: Literal["tool", "prompted", "native"]
    output_mode_fallback: Literal["tool", "prompted", "native"]
    spike: SpikeConfig


class RetrievalConfig(_StrictYamlModel):
    engine: str
    bm25_backend: str
    bm25_backend_optional: str
    pdf_parser: Literal["pypdf"]
    embedding_model: str
    embedding_dim: int = Field(gt=0)
    embedding_test_stub: str
    chunk_size_chars: int = Field(gt=0)
    chunk_overlap_chars: int = Field(ge=0)
    bm25_top_k: int = Field(ge=1)
    vector_top_k: int = Field(ge=1)
    rrf_k: int = Field(ge=1)
    final_top_k: int = Field(ge=1)
    treat_retrieved_text_as_untrusted: bool


class ClaimAuditorConfig(_StrictYamlModel):
    enabled: bool
    evidence_bound_key_figures: bool
    precision_aware_matching: bool
    approximate_qualifiers: tuple[str, ...] = Field(min_length=1)
    numeric_tolerance_rel: float = Field(ge=0.0)
    numeric_tolerance_abs: float = Field(ge=0.0)
    max_unverified_numeric_claims: Literal[0]
    max_repair_retries: int = Field(ge=0, le=3)
    year_must_appear_in_ledger_or_prompt: bool
    forbid_causal_phrases_without_design: tuple[str, ...] = Field(min_length=1)
    require_source_citation: bool
    require_year_range_disclosure: bool
    require_observation_type_disclosure: bool
    false_abstention_review_threshold: float = Field(gt=0.0, lt=1.0)


class McpServerConfig(_StrictYamlModel):
    name: str
    mount_path: str
    transport_cli: str
    bind_host: str
    auth: str


class AgentConfig(_StrictYamlModel):
    orchestrator: OrchestratorConfig
    retrieval: RetrievalConfig
    claim_auditor: ClaimAuditorConfig
    mcp_server: McpServerConfig


# ---------------------------------------------------------------------------
# Runtime settings (.env + process environment)
# ---------------------------------------------------------------------------


class RuntimeSettings(BaseSettings):
    """Runtime environment settings loaded from process env and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    popintel_env: Literal["development", "test", "production"] = "development"
    popintel_data_dir: Path = Path("./data")
    popintel_db_path: Path = Path("./data/processed/popintel.duckdb")
    popintel_artifacts_dir: Path = Path("./artifacts")

    un_dataportal_token: SecretStr | None = None

    popintel_llm_provider: Literal["ollama", "gemini", "openai", "anthropic"] = "ollama"
    popintel_llm_model: str = "qwen2.5:7b-instruct"
    popintel_llm_timeout_seconds: int = Field(default=240, ge=1)
    popintel_llm_output_mode: Literal["tool", "prompted", "native"] = "tool"
    ollama_base_url: str = "http://localhost:11434/v1"

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    popintel_embedding_model: str = "BAAI/bge-small-en-v1.5"

    popintel_api_host: str = "127.0.0.1"
    popintel_api_port: int = Field(default=8000, ge=1, le=65535)
    popintel_api_url: str = "http://127.0.0.1:8000"

    @field_validator(
        "un_dataportal_token",
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


# ---------------------------------------------------------------------------
# Combined bundle and loaders
# ---------------------------------------------------------------------------


class PopIntelConfig(_StrictYamlModel):
    """Immutable top-level configuration bundle combining YAML specs and runtime settings."""

    sources: SourcesConfig
    modeling: ModelingConfig
    agent: AgentConfig
    runtime: RuntimeSettings

    @model_validator(mode="after")
    def _validate_cross_file_invariants(self) -> PopIntelConfig:
        src_cutoff = self.sources.un_wpp_2024.historical_cutoff_year
        mod_cutoff = self.modeling.temporal_protocol.hard_observed_cutoff_year
        if src_cutoff != mod_cutoff:
            raise ValueError(
                f"Cutoff mismatch between sources.yaml ({src_cutoff}) "
                f"and modeling.yaml ({mod_cutoff})"
            )
        return self


@functools.lru_cache(maxsize=1)
def _load_default_sources_config() -> SourcesConfig:
    return SourcesConfig.model_validate(
        _load_yaml_mapping(resolve_repo_root() / "configs" / "sources.yaml")
    )


@functools.lru_cache(maxsize=1)
def _load_default_modeling_config() -> ModelingConfig:
    return ModelingConfig.model_validate(
        _load_yaml_mapping(resolve_repo_root() / "configs" / "modeling.yaml")
    )


@functools.lru_cache(maxsize=1)
def _load_default_agent_config() -> AgentConfig:
    return AgentConfig.model_validate(
        _load_yaml_mapping(resolve_repo_root() / "configs" / "agent.yaml")
    )


def load_sources_config(path: Path | None = None) -> SourcesConfig:
    """Load and validate configs/sources.yaml."""
    if path is None:
        return _load_default_sources_config()
    return SourcesConfig.model_validate(_load_yaml_mapping(path))


def load_modeling_config(path: Path | None = None) -> ModelingConfig:
    """Load and validate configs/modeling.yaml."""
    if path is None:
        return _load_default_modeling_config()
    return ModelingConfig.model_validate(_load_yaml_mapping(path))


def load_agent_config(path: Path | None = None) -> AgentConfig:
    """Load and validate configs/agent.yaml."""
    if path is None:
        return _load_default_agent_config()
    return AgentConfig.model_validate(_load_yaml_mapping(path))


def load_runtime_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> RuntimeSettings:
    """Load runtime settings from process env and optional .env file.

    Pass ``env_file=None`` in tests to remain isolated from any local ``.env`` file.
    """
    return RuntimeSettings(_env_file=env_file)


def load_config(
    config_dir: Path | None = None,
    env_file: Path | None = DEFAULT_ENV_FILE,
) -> PopIntelConfig:
    """Load and cross-validate all three YAML configs plus runtime settings."""
    root = config_dir or DEFAULT_CONFIG_DIR
    return PopIntelConfig(
        sources=load_sources_config(root / "sources.yaml"),
        modeling=load_modeling_config(root / "modeling.yaml"),
        agent=load_agent_config(root / "agent.yaml"),
        runtime=load_runtime_settings(env_file=env_file),
    )
