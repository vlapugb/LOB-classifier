"""Extensible registry for instantiating hypotheses from configuration."""

from __future__ import annotations

from collections.abc import Callable

from lob_classifier.domain import HypothesisSpecConfig
from lob_classifier.hypotheses.base import BaseHypothesis


class HypothesisRegistry:
    """Maps string keys to BaseHypothesis subclasses and instantiates them."""

    def __init__(self) -> None:
        self._classes: dict[str, type[BaseHypothesis]] = {}

    def register(self, key: str, cls: type[BaseHypothesis]) -> None:
        """Register a BaseHypothesis subclass under a unique string key."""
        if not key:
            raise ValueError("Hypothesis registry key must not be empty")
        if not isinstance(cls, type) or not issubclass(cls, BaseHypothesis):
            raise ValueError(
                f"Hypothesis class for key {key!r} must be a subclass of BaseHypothesis"
            )
        if key in self._classes:
            raise ValueError(f"Hypothesis key {key!r} is already registered")
        self._classes[key] = cls

    def decorator(self, key: str) -> Callable[[type[BaseHypothesis]], type[BaseHypothesis]]:
        """Return a class decorator that registers a hypothesis under key."""

        def _register(cls: type[BaseHypothesis]) -> type[BaseHypothesis]:
            self.register(key, cls)
            return cls

        return _register

    def get(self, key: str) -> type[BaseHypothesis]:
        """Return the hypothesis class registered under key."""
        if key not in self._classes:
            raise KeyError(f"Unknown hypothesis key: {key!r}")
        return self._classes[key]

    def keys(self) -> tuple[str, ...]:
        """Return all registered hypothesis keys."""
        return tuple(self._classes.keys())

    def contains(self, key: str) -> bool:
        """Return whether key is registered."""
        return key in self._classes

    def create(self, spec: HypothesisSpecConfig) -> BaseHypothesis:
        """Instantiate a configured hypothesis using its registered key."""
        cls = self.get(spec.key)
        return cls(name=spec.name, **spec.params)


default_registry = HypothesisRegistry()


def register_hypothesis(key: str) -> Callable[[type[BaseHypothesis]], type[BaseHypothesis]]:
    """Register a BaseHypothesis subclass on the module-level default_registry."""
    return default_registry.decorator(key)
