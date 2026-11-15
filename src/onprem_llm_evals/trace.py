"""Spans for one run: a tree per request, timed on a monotonic clock.

Every span time is nanoseconds since the run's origin, read from
`time.perf_counter_ns`. Wall-clock timestamps are derived from one wall-clock
reading taken at the origin, so a clock adjustment during the run cannot
change a duration or reorder spans.
"""

import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

AttributeValue = str | int | float | bool | None


@dataclass(frozen=True)
class Event:
    name: str
    since_request_start_ns: int
    attributes: dict[str, AttributeValue]


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_ns: int
    end_ns: int | None = None
    status: str = "ok"
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)


def mark_error(span: Span, error: BaseException) -> None:
    span.status = "error"
    span.attributes["error.type"] = type(error).__name__
    span.attributes["error.message"] = str(error)


class Tracer:
    def __init__(self) -> None:
        self.origin_wall_ns = time.time_ns()
        self._origin_mono_ns = time.perf_counter_ns()
        self.spans: list[Span] = []

    def now_ns(self) -> int:
        return time.perf_counter_ns() - self._origin_mono_ns

    def started_at(self) -> str:
        return self.wall_time(0)

    def wall_time(self, since_origin_ns: int) -> str:
        instant = datetime.fromtimestamp(
            (self.origin_wall_ns + since_origin_ns) / 1e9, tz=UTC
        )
        return instant.isoformat(timespec="microseconds")

    @contextmanager
    def span(
        self,
        name: str,
        parent: Span | None = None,
        attributes: dict[str, AttributeValue] | None = None,
    ) -> Iterator[Span]:
        span = Span(
            trace_id=parent.trace_id if parent else secrets.token_hex(16),
            span_id=secrets.token_hex(8),
            parent_id=parent.span_id if parent else None,
            name=name,
            start_ns=self.now_ns(),
            attributes=dict(attributes or {}),
        )
        self.spans.append(span)
        try:
            yield span
        except Exception as error:
            mark_error(span, error)
            raise
        finally:
            span.end_ns = self.now_ns()

    def record_span(self, name: str, parent: Span, start_ns: int, end_ns: int) -> None:
        """Add a finished child span whose times were observed elsewhere."""
        self.spans.append(
            Span(
                trace_id=parent.trace_id,
                span_id=secrets.token_hex(8),
                parent_id=parent.span_id,
                name=name,
                start_ns=start_ns,
                end_ns=end_ns,
            )
        )

    def event(
        self,
        span: Span,
        name: str,
        *,
        request: Span,
        at_ns: int,
        attributes: dict[str, AttributeValue],
    ) -> None:
        """Record an instant on `span`, timed from the start of `request`."""
        span.events.append(Event(name, at_ns - request.start_ns, attributes))

    def to_jsonl_records(self) -> list[dict[str, Any]]:
        return [
            {
                "trace_id": span.trace_id,
                "span_id": span.span_id,
                "parent_id": span.parent_id,
                "name": span.name,
                "start_time": self.wall_time(span.start_ns),
                "end_time": self.wall_time(span.end_ns) if span.end_ns is not None else None,
                "start_ns": span.start_ns,
                "end_ns": span.end_ns,
                "status": span.status,
                "attributes": span.attributes,
                "events": [
                    {
                        "name": event.name,
                        "since_request_start_ns": event.since_request_start_ns,
                        "attributes": event.attributes,
                    }
                    for event in span.events
                ],
            }
            for span in self.spans
        ]
