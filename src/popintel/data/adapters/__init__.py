"""External data source adapters and offline sample bundle helpers for PopIntel."""

from __future__ import annotations

from popintel.data.adapters.sample_builder import (
    SampleBundleManifest,
    SampleLoadResult,
    build_sample_bundle,
    load_sample_bundle,
)
from popintel.data.adapters.un_wpp import UnWppAdapter
from popintel.data.adapters.world_bank import WorldBankAdapter, WorldBankFetchResult

__all__ = [
    "SampleBundleManifest",
    "SampleLoadResult",
    "UnWppAdapter",
    "WorldBankAdapter",
    "WorldBankFetchResult",
    "build_sample_bundle",
    "load_sample_bundle",
]
