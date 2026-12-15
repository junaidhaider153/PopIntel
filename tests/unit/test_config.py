"""Unit tests for typed YAML and environment configuration loading (T1.1)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from popintel.config import (
    DEFAULT_CONFIG_DIR,
    AgentConfig,
    ModelingConfig,
    PopIntelConfig,
    SourcesConfig,
    load_agent_config,
    load_config,
    load_modeling_config,
    load_runtime_settings,
    load_sources_config,
)


def _raw_yaml(name: str) -> dict[str, Any]:
    data = yaml.safe_load((DEFAULT_CONFIG_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_load_all_real_configs_and_runtime_settings() -> None:
    cfg = load_config(env_file=None)
    assert isinstance(cfg, PopIntelConfig)
    assert cfg.sources.un_wpp_2024.historical_cutoff_year == 2023
    assert cfg.modeling.temporal_protocol.hard_observed_cutoff_year == 2023
    assert cfg.modeling.temporal_protocol.embargo_gap_years == 5
    assert len(cfg.sources.sample_bundle.countries_iso3) == 15
    assert cfg.agent.claim_auditor.max_unverified_numeric_claims == 0
    assert cfg.agent.retrieval.pdf_parser == "pypdf"
    assert cfg.runtime.popintel_llm_provider == "ollama"
    assert cfg.runtime.popintel_api_port == 8000


def test_config_models_are_frozen_immutable() -> None:
    cfg = load_config(env_file=None)
    with pytest.raises(ValidationError):
        cfg.sources.dataset_version = "9999.01"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.modeling.random_seed = 99  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.agent.retrieval.pdf_parser = "pypdf"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.runtime.popintel_api_port = 9999  # type: ignore[misc]


def test_runtime_settings_env_file_isolation_extra_ignore_and_secret_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "POPINTEL_LLM_PROVIDER",
        "POPINTEL_API_PORT",
        "GEMINI_API_KEY",
        "UN_DATAPORTAL_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)

    env_path = tmp_path / "custom.env"
    env_path.write_text(
        "POPINTEL_LLM_PROVIDER=gemini\n"
        "POPINTEL_API_PORT=8123\n"
        "GEMINI_API_KEY=super-secret-token-value\n"
        "UN_DATAPORTAL_TOKEN=   \n"
        "UNRELATED_EXTRA_VAR=ignored\n",
        encoding="utf-8",
    )

    isolated = load_runtime_settings(env_file=None)
    assert isolated.popintel_llm_provider == "ollama"
    assert isolated.popintel_api_port == 8000
    assert isolated.gemini_api_key is None

    loaded = load_runtime_settings(env_file=env_path)
    assert loaded.popintel_llm_provider == "gemini"
    assert loaded.popintel_api_port == 8123
    assert loaded.un_dataportal_token is None
    assert loaded.gemini_api_key is not None
    assert loaded.gemini_api_key.get_secret_value() == "super-secret-token-value"
    assert "super-secret-token-value" not in repr(loaded)
    assert "super-secret-token-value" not in str(loaded)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_sources_config(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError):
        load_modeling_config(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError):
        load_agent_config(tmp_path / "missing.yaml")


def test_yaml_models_forbid_unknown_keys() -> None:
    raw_src = _raw_yaml("sources.yaml")
    raw_src["unexpected_typo_key"] = True
    with pytest.raises(ValidationError):
        SourcesConfig.model_validate(raw_src)

    raw_mod = _raw_yaml("modeling.yaml")
    raw_mod["unexpected_typo_key"] = True
    with pytest.raises(ValidationError):
        ModelingConfig.model_validate(raw_mod)

    raw_agent = _raw_yaml("agent.yaml")
    raw_agent["unexpected_typo_key"] = True
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(raw_agent)


def test_rejects_cutoff_after_2023_and_projected_observation_type() -> None:
    raw_src = _raw_yaml("sources.yaml")
    raw_src["un_wpp_2024"]["historical_cutoff_year"] = 2024
    raw_src["un_wpp_2024"]["projection_start_year"] = 2025
    with pytest.raises(ValidationError):
        SourcesConfig.model_validate(raw_src)

    raw_mod = _raw_yaml("modeling.yaml")
    raw_mod["temporal_protocol"]["hard_observed_cutoff_year"] = 2024
    with pytest.raises(ValidationError):
        ModelingConfig.model_validate(raw_mod)

    raw_mod_proj = _raw_yaml("modeling.yaml")
    raw_mod_proj["temporal_protocol"]["allowed_observation_types"] = ["estimated", "projected"]
    with pytest.raises(ValidationError):
        ModelingConfig.model_validate(raw_mod_proj)


def test_rejects_embargo_and_backtest_violations() -> None:
    # Inner embargo violation: fit_origin_end + 5 > calibration_start
    raw_inner = _raw_yaml("modeling.yaml")
    raw_inner["temporal_protocol"]["rolling_origin_folds"][0]["fit_origin_end"] = 1995
    with pytest.raises(ValidationError, match="inner embargo"):
        ModelingConfig.model_validate(raw_inner)

    # Outer embargo violation: train_origin_end + 5 > eval_origin
    raw_outer = _raw_yaml("modeling.yaml")
    raw_outer["temporal_protocol"]["rolling_origin_folds"][0]["train_origin_end"] = 2004
    with pytest.raises(ValidationError, match="outer embargo"):
        ModelingConfig.model_validate(raw_outer)

    # Backtest origin + horizon > 2023
    raw_bt = _raw_yaml("modeling.yaml")
    raw_bt["cohort_simulator"]["backtest_validation_origins"] = [2000, 2015]
    with pytest.raises(ValidationError, match="Backtest origin"):
        ModelingConfig.model_validate(raw_bt)


def test_migration_schedule_shares_sum_to_one_with_tolerance() -> None:
    raw_ok = _raw_yaml("modeling.yaml")
    raw_ok["cohort_simulator"]["migration_age_schedule"]["band_shares"] = {
        "0-14": 0.15,
        "15-39": 0.70,
        "40-64": 0.14,
        "65-100": 0.01 + 5e-7,
    }
    parsed = ModelingConfig.model_validate(raw_ok)
    assert parsed.cohort_simulator.age_max == 100

    raw_bad_band = copy.deepcopy(raw_ok)
    raw_bad_band["cohort_simulator"]["migration_age_schedule"]["band_shares"]["65-100"] = 0.02
    with pytest.raises(ValidationError, match="band_shares"):
        ModelingConfig.model_validate(raw_bad_band)

    raw_bad_sex = _raw_yaml("modeling.yaml")
    raw_bad_sex["cohort_simulator"]["migration_age_schedule"]["sex_split"] = {"M": 0.6, "F": 0.5}
    with pytest.raises(ValidationError, match="sex_split"):
        ModelingConfig.model_validate(raw_bad_sex)


def test_rejects_invalid_agent_and_source_governance_rules() -> None:
    raw_agent_claims = _raw_yaml("agent.yaml")
    raw_agent_claims["claim_auditor"]["max_unverified_numeric_claims"] = 1
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(raw_agent_claims)

    raw_agent_pdf = _raw_yaml("agent.yaml")
    raw_agent_pdf["retrieval"]["pdf_parser"] = "pymupdf"
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(raw_agent_pdf)

    raw_src_abridged = _raw_yaml("sources.yaml")
    raw_src_abridged["un_wpp_2024"]["files"]["mortality_life_table_female"]["filename"] = (
        "WPP2024_Life_Table_Abridged_Medium_Female_1950-2023.csv.gz"
    )
    with pytest.raises(ValidationError, match="Abridged"):
        SourcesConfig.model_validate(raw_src_abridged)

    raw_src_rate_overlay = _raw_yaml("sources.yaml")
    raw_src_rate_overlay["un_wpp_2024"]["files"]["fertility_asfr"]["update_filename"] = (
        "WPP2024_Fertility_by_Age1_Medium_Update.csv"
    )
    with pytest.raises(ValidationError, match="Rate table"):
        SourcesConfig.model_validate(raw_src_rate_overlay)


def test_rejects_cross_config_cutoff_mismatch() -> None:
    raw_src = _raw_yaml("sources.yaml")
    raw_src["un_wpp_2024"]["historical_cutoff_year"] = 2022
    raw_src["un_wpp_2024"]["projection_start_year"] = 2023
    src = SourcesConfig.model_validate(raw_src)
    mod = load_modeling_config()
    agent = load_agent_config()
    runtime = load_runtime_settings(env_file=None)

    with pytest.raises(ValidationError, match="Cutoff mismatch"):
        PopIntelConfig(sources=src, modeling=mod, agent=agent, runtime=runtime)
