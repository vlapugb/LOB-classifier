"""Thread-safe telemetry sinks for persisting execution traces."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, TextIO, runtime_checkable

from lob_classifier.domain import ExecutionTrace
from lob_classifier.telemetry.trace import trace_to_dict


@runtime_checkable
class TelemetrySink(Protocol):
    """Protocol implemented by destinations that record execution traces."""

    def emit(self, trace: ExecutionTrace) -> None:
        """Record a single execution trace."""
        ...

    def close(self) -> None:
        """Release any resources held by the sink."""
        ...


class NullTelemetrySink:
    """No-op sink used when telemetry recording is disabled."""

    def emit(self, trace: ExecutionTrace) -> None:
        """Discard the trace."""

    def close(self) -> None:
        """No resources to release."""


class InMemoryTelemetrySink:
    """Thread-safe sink storing emitted traces in memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._traces: list[ExecutionTrace] = []

    def emit(self, trace: ExecutionTrace) -> None:
        """Append a trace to the internal buffer."""
        with self._lock:
            self._traces.append(trace)

    @property
    def traces(self) -> list[ExecutionTrace]:
        """Return a shallow copy of all recorded traces."""
        with self._lock:
            return list(self._traces)

    def clear(self) -> None:
        """Remove all recorded traces."""
        with self._lock:
            self._traces.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._traces)

    def close(self) -> None:
        """No resources to release."""


class JsonlTelemetrySink:
    """Thread-safe sink appending sanitized traces as line-delimited JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file: TextIO | None = self.path.open("a", encoding="utf-8")

    def emit(self, trace: ExecutionTrace) -> None:
        """Serialize and append one compact JSON line, flushing immediately."""
        line = json.dumps(trace_to_dict(trace), ensure_ascii=False, allow_nan=False)
        with self._lock:
            if self._file is None:
                raise ValueError("JsonlTelemetrySink is closed")
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        """Close the underlying file handle (idempotent)."""
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class CompositeTelemetrySink:
    """Fan-out sink forwarding ``emit`` and ``close`` to all child sinks."""

    def __init__(self, sinks: Sequence[TelemetrySink]) -> None:
        self._sinks: tuple[TelemetrySink, ...] = tuple(sinks)

    def emit(self, trace: ExecutionTrace) -> None:
        """Forward the trace to every child sink in order."""
        for sink in self._sinks:
            sink.emit(trace)

    def close(self) -> None:
        """Close every child sink, re-raising the first encountered error."""
        first_error: BaseException | None = None
        for sink in self._sinks:
            try:
                sink.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
