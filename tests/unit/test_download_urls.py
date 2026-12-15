"""URL construction for the UN downloader (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "download_un_wpp", ROOT / "scripts" / "download_un_wpp.py"
)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_core_urls_follow_the_documented_pattern() -> None:
    cfg = mod.load_config()
    urls = dict((n, u) for u, n in mod.build_urls(cfg))
    assert len(urls) == 6  # indicators, 2 population files, ASFR, 2 complete life tables
    for name, url in urls.items():
        assert name.endswith(".csv.gz")
        assert url.startswith("https://population.un.org/wpp/assets/")
        assert "/CSV_FILES/" in url and url.endswith(name)


def test_reference_variant_names_with_spaces_are_percent_encoded() -> None:
    cfg = mod.load_config()
    variants = [u for u, n in mod.build_urls(cfg, variants=True) if "Instant replacement" in n]
    assert variants
    assert " " not in variants[0]
    assert "Instant%20replacement%20zero%20migration" in variants[0]


def test_update_csvs_are_the_two_count_tables_only() -> None:
    names = set(mod.update_csv_names(mod.load_config()))
    assert names == {
        "WPP2024_Demographic_Indicators_Medium_Update.csv",
        "WPP2024_Population1JanuaryBySingleAgeSex_Medium_Update.csv",
    }
