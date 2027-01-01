"""Feature extractor protocol and registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from lob_classifier.domain import NormalizedImage

if TYPE_CHECKING:
    from lob_classifier.features.context import FeatureContext


@runtime_checkable
class FeatureExtractor(Protocol):
    """Protocol implemented by lazy feature extractors."""

    @property
    def name(self) -> str:
        """Unique logical feature name."""
        ...

    @property
    def version(self) -> str:
        """Version string used in cache keys."""
        ...

    def compute(self, image: NormalizedImage, ctx: FeatureContext) -> Any:
        """Compute the feature value for ``image`` using ``ctx``."""
        ...


class FeatureRegistry:
    """In-memory registry mapping feature names to extractor instances."""

    def __init__(self) -> None:
        self._extractors: dict[str, FeatureExtractor] = {}

    def register(self, extractor: FeatureExtractor) -> None:
        """Register an extractor, rejecting duplicate names with ValueError."""
        if extractor.name in self._extractors:
            raise ValueError(f"Feature extractor {extractor.name!r} is already registered")
        self._extractors[extractor.name] = extractor

    def get(self, name: str) -> FeatureExtractor:
        """Return the extractor registered under ``name`` or raise KeyError."""
        return self._extractors[name]

    def names(self) -> tuple[str, ...]:
        """Return registered extractor names in insertion order."""
        return tuple(self._extractors.keys())

    def contains(self, name: str) -> bool:
        """Return True if an extractor named ``name`` is registered."""
        return name in self._extractors
