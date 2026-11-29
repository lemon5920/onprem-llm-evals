"""Running time and estimated cost of the G2 VM, from the scripts/gcp/*.sh log.

Each line of the log is `<UTC time>\t<event>\t<instance>\t<zone>`, where the
event is `start`, `stop`, or `delete` and the time is the one GCP recorded.
The machine is billed from each start to the next stop. Each boot disk is billed
from its creation to its deletion, whether the VM runs or not; creation is the
first event after the previous deletion, the start that create.sh logs.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LOG = Path(".gcp/usage.tsv")
# On-demand prices in us-central1 (Iowa), the region in scripts/gcp/common.sh,
# read from cloud.google.com/compute/all-pricing on 2026-11-29. The
# g2-standard-8 price includes its one L4 GPU.
MACHINE_USD_PER_HOUR = 0.853624312
DISK_USD_PER_GIB_HOUR = 0.000136986
# scripts/gcp/common.sh BOOT_DISK_SIZE.
DISK_GIB = 100


@dataclass(frozen=True)
class Event:
    at: datetime
    kind: str
    instance: str


@dataclass(frozen=True)
class Interval:
    start: datetime
    end: datetime
    # True when no stop is logged yet; `end` is then the time of the report.
    open: bool

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600


def parse(text: str) -> list[Event]:
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        at, kind, instance, _zone = line.split("\t")
        events.append(Event(datetime.fromisoformat(at), kind, instance))
    return sorted(events, key=lambda event: event.at)


def running(events: list[Event], now: datetime) -> list[Interval]:
    """Start-to-stop intervals. A second start without a stop in between is
    ignored, since the VM was already running."""
    intervals = []
    started: datetime | None = None
    for event in events:
        if event.kind == "start" and started is None:
            started = event.at
        elif event.kind in ("stop", "delete") and started is not None:
            intervals.append(Interval(started, event.at, open=False))
            started = None
    if started is not None:
        intervals.append(Interval(started, now, open=True))
    return intervals


def disks(events: list[Event], now: datetime) -> list[Interval]:
    """Creation-to-deletion spans, one per boot disk. The last runs until now
    when it has no deletion yet."""
    spans = []
    created: datetime | None = None
    for event in events:
        if event.kind == "delete":
            if created is not None:
                spans.append(Interval(created, event.at, open=False))
            created = None
        elif created is None:
            created = event.at
    if created is not None:
        spans.append(Interval(created, now, open=True))
    return spans


def report(events: list[Event], now: datetime) -> list[str]:
    intervals = running(events, now)
    lines = ["START (UTC)                END (UTC)                  HOURS"]
    for interval in intervals:
        end = "still running" if interval.open else interval.end.isoformat()
        lines.append(f"{interval.start.isoformat():<25}  {end:<25}  {interval.hours:6.3f}")
    machine_hours = sum(interval.hours for interval in intervals)
    lines.append(
        f"machine: {machine_hours:.3f} h x US${MACHINE_USD_PER_HOUR}/h = "
        f"US${machine_hours * MACHINE_USD_PER_HOUR:.2f}"
    )
    disk_spans = disks(events, now)
    disk_hours = sum(span.hours for span in disk_spans)
    disk_cost = disk_hours * DISK_GIB * DISK_USD_PER_GIB_HOUR
    lines.append(
        f"disk:    {DISK_GIB} GiB x {disk_hours:.3f} h x US${DISK_USD_PER_GIB_HOUR}/GiB-h = "
        f"US${disk_cost:.2f}" + (" (disk still exists)" if disk_spans and disk_spans[-1].open else "")
    )
    lines.append(f"total:   US${machine_hours * MACHINE_USD_PER_HOUR + disk_cost:.2f}")
    if intervals and intervals[-1].open:
        lines.append(
            "note: the last start has no logged stop; the VM is running, or stopped "
            "without scripts/gcp/stop.sh (rerun it to log the stop)"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args(argv)
    try:
        events = parse(args.log.read_text())
    except FileNotFoundError:
        print(f"error: {args.log} not found; scripts/gcp/*.sh write it", file=sys.stderr)
        return 2
    for line in report(events, datetime.now(UTC)):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
