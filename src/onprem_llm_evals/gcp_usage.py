"""Running time and estimated cost of the G2 VM, from the scripts/gcp/*.sh log.

Each line of the log is `<UTC time>\t<event>\t<instance>\t<zone>`, where the
event is `start`, `stop`, or `delete` and the time is the one GCP recorded.
The machine is billed from each start to the next stop. Each boot disk is billed
from its creation to its deletion, whether the VM runs or not. A disk belongs to
one zone: it is created by the first event in its zone after that zone's
previous deletion (the start that create.sh logs) and ends at a deletion in its
zone, so a disk left in one zone while the VM runs in another (moved by a
snapshot) is billed until its own deletion is logged. Both are priced in the
region of the zone the log names, since a stockout can mean recreating the VM in
another region.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LOG = Path(".gcp/usage.tsv")
# scripts/gcp/common.sh BOOT_DISK_SIZE.
DISK_GIB = 100


@dataclass(frozen=True)
class Price:
    # On-demand g2-standard-8, including its one L4 GPU.
    machine_usd_per_hour: float
    # pd-balanced.
    disk_usd_per_gib_hour: float
    # False when the disk price is another region's, assumed rather than read.
    disk_confirmed: bool = True


# Machine prices: the g2-standard-8 row of
# cloud.google.com/products/compute/pricing/accelerator-optimized, read per
# region on 2026-12-02 (us-central1 first read from
# cloud.google.com/compute/all-pricing on 2026-11-29, same value). Disk: the
# pd-balanced price read for us-central1 on 2026-11-29; the other regions'
# disk prices were not looked up, so they carry us-central1's and say so.
_DISK_US_CENTRAL1 = 0.000136986
PRICES = {
    "us-central1": Price(0.853624312, _DISK_US_CENTRAL1),
    "us-east1": Price(0.853624312, _DISK_US_CENTRAL1, disk_confirmed=False),
    "us-west1": Price(0.853624312, _DISK_US_CENTRAL1, disk_confirmed=False),
    "us-east4": Price(0.850829188, _DISK_US_CENTRAL1, disk_confirmed=False),
    # Read from the same page on 2026-12-05.
    "us-west4": Price(0.96143698, _DISK_US_CENTRAL1, disk_confirmed=False),
    "northamerica-northeast1": Price(0.939925708, _DISK_US_CENTRAL1, disk_confirmed=False),
    "northamerica-northeast2": Price(0.939925708, _DISK_US_CENTRAL1, disk_confirmed=False),
}


def region(zone: str) -> str:
    """`us-east1-b` -> `us-east1`."""
    return zone.rsplit("-", 1)[0]


@dataclass(frozen=True)
class Event:
    at: datetime
    kind: str
    instance: str
    zone: str


@dataclass(frozen=True)
class Interval:
    start: datetime
    end: datetime
    # True when no stop is logged yet; `end` is then the time of the report.
    open: bool
    # The region of the event that opened the interval.
    region: str

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600


def parse(text: str) -> list[Event]:
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        at, kind, instance, zone = line.split("\t")
        events.append(Event(datetime.fromisoformat(at), kind, instance, zone))
    return sorted(events, key=lambda event: event.at)


def running(events: list[Event], now: datetime) -> list[Interval]:
    """Start-to-stop intervals. A second start without a stop in between is
    ignored, since the VM was already running. A deletion ends a run only in
    the run's zone: start.sh deletes the old zone's disk after the VM started
    in the new one."""
    intervals = []
    started: Event | None = None
    for event in events:
        if event.kind == "start" and started is None:
            started = event
        elif started is not None and (event.kind == "stop" or event.kind == "delete" and event.zone == started.zone):
            intervals.append(Interval(started.at, event.at, open=False, region=region(started.zone)))
            started = None
    if started is not None:
        intervals.append(Interval(started.at, now, open=True, region=region(started.zone)))
    return intervals


def disks(events: list[Event], now: datetime) -> list[Interval]:
    """Creation-to-deletion spans, one per boot disk, at most one open per zone,
    in order of creation. A disk with no deletion yet runs until now."""
    spans = []
    created: dict[str, Event] = {}
    for event in events:
        if event.kind == "delete":
            first = created.pop(event.zone, None)
            if first is not None:
                spans.append(Interval(first.at, event.at, open=False, region=region(first.zone)))
        elif event.zone not in created:
            created[event.zone] = event
    spans += [Interval(first.at, now, open=True, region=region(first.zone)) for first in created.values()]
    return sorted(spans, key=lambda span: span.start)


def _price(name: str) -> Price:
    if name not in PRICES:
        raise ValueError(f"no price for region {name}; add it to gcp_usage.PRICES")
    return PRICES[name]


def _by_region(intervals: list[Interval]) -> dict[str, float]:
    hours: dict[str, float] = {}
    for interval in intervals:
        hours[interval.region] = hours.get(interval.region, 0.0) + interval.hours
    return hours


def _disk_flag(name: str) -> str:
    return "" if _price(name).disk_confirmed else ", disk price assumed: us-central1's"


def report(events: list[Event], now: datetime) -> list[str]:
    intervals = running(events, now)
    lines = ["START (UTC)                END (UTC)                  HOURS   REGION"]
    for interval in intervals:
        end = "still running" if interval.open else interval.end.isoformat()
        lines.append(f"{interval.start.isoformat():<25}  {end:<25}  {interval.hours:6.3f}  {interval.region}")
    total = 0.0
    for name, hours in _by_region(intervals).items():
        price = _price(name).machine_usd_per_hour
        total += hours * price
        lines.append(f"machine: {hours:.3f} h x US${price}/h = US${hours * price:.2f} ({name})")
    disk_spans = disks(events, now)
    for name, hours in _by_region(disk_spans).items():
        price = _price(name).disk_usd_per_gib_hour
        cost = hours * DISK_GIB * price
        total += cost
        lines.append(
            f"disk:    {DISK_GIB} GiB x {hours:.3f} h x US${price}/GiB-h = US${cost:.2f} ({name}{_disk_flag(name)})"
        )
    for span in disk_spans:
        if span.open:
            lines.append(f"note: the disk in {span.region} still exists and is billed until deleted")
    lines.append(f"total:   US${total:.2f}")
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
