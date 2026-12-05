from datetime import datetime

import pytest

from onprem_llm_evals import gcp_usage

LOG = (
    "2026-11-29T01:00:00+00:00\tstart\tvm\tus-central1-a\n"
    "2026-11-29T02:30:00+00:00\tstop\tvm\tus-central1-a\n"
    "2026-11-29T03:00:00+00:00\tstart\tvm\tus-central1-a\n"
    "2026-11-29T03:00:00+00:00\tstart\tvm\tus-central1-a\n"
    "2026-11-29T04:00:00+00:00\tstop\tvm\tus-central1-a\n"
)
NOW = datetime.fromisoformat("2026-11-29T11:00:00+00:00")


def test_machine_is_billed_from_each_start_to_the_next_stop_and_disk_until_now():
    lines = gcp_usage.report(gcp_usage.parse(LOG), NOW)

    assert lines[1].split() == ["2026-11-29T01:00:00+00:00", "2026-11-29T02:30:00+00:00", "1.500", "us-central1"]
    assert lines[2].split() == ["2026-11-29T03:00:00+00:00", "2026-11-29T04:00:00+00:00", "1.000", "us-central1"]
    assert lines[3] == "machine: 2.500 h x US$0.853624312/h = US$2.13 (us-central1)"
    assert lines[4] == "disk:    100 GiB x 10.000 h x US$0.000136986/GiB-h = US$0.14 (us-central1)"
    assert lines[5] == "note: the disk in us-central1 still exists and is billed until deleted"
    assert lines[6] == "total:   US$2.27"


def test_start_without_stop_runs_until_now_and_says_so():
    events = gcp_usage.parse(LOG + "2026-11-29T10:00:00+00:00\tstart\tvm\tus-central1-a\n")

    lines = gcp_usage.report(events, NOW)

    assert "still running" in lines[3]
    assert lines[4].startswith("machine: 3.500 h")
    assert lines[-1].startswith("note: the last start has no logged stop")


def test_disk_billing_ends_at_delete():
    events = gcp_usage.parse(LOG + "2026-11-29T05:00:00+00:00\tdelete\tvm\tus-central1-a\n")

    lines = gcp_usage.report(events, NOW)
    assert lines[4] == "disk:    100 GiB x 4.000 h x US$0.000136986/GiB-h = US$0.05 (us-central1)"
    assert not any("still exists" in line for line in lines)


# The log of 2026-12-03 to 2026-12-05, shortened: the VM in us-central1-c, moved
# by a snapshot to northamerica-northeast2-a, where create.sh logged a start
# while the us-central1-c disk still existed; that disk was deleted on 2026-12-05.
MOVED = (
    "2026-12-03T18:00:00+00:00\tstart\tvm\tus-central1-c\n"
    "2026-12-03T19:00:00+00:00\tstop\tvm\tus-central1-c\n"
    "2026-12-04T17:00:00+00:00\tstart\tvm\tnorthamerica-northeast2-a\n"
    "2026-12-04T20:00:00+00:00\tstop\tvm\tnorthamerica-northeast2-a\n"
)
MOVED_NOW = datetime.fromisoformat("2026-12-05T18:00:00+00:00")


def test_a_disk_left_in_another_zone_is_billed_until_its_own_deletion():
    lines = gcp_usage.report(gcp_usage.parse(MOVED), MOVED_NOW)
    # Before the deletion is logged both disks exist: 48 h in us-central1, 25 h in Toronto.
    assert "disk:    100 GiB x 48.000 h x US$0.000136986/GiB-h = US$0.66 (us-central1)" in lines
    assert any(line.startswith("disk:    100 GiB x 25.000 h") and "(northamerica-northeast2" in line for line in lines)
    notes = [line for line in lines if "still exists" in line]
    assert notes == ["note: the disk in us-central1 still exists and is billed until deleted",
                     "note: the disk in northamerica-northeast2 still exists and is billed until deleted"]

    deleted = MOVED + "2026-12-05T12:00:00+00:00\tdelete\tvm\tus-central1-c\n"
    lines = gcp_usage.report(gcp_usage.parse(deleted), MOVED_NOW)
    assert "disk:    100 GiB x 42.000 h x US$0.000136986/GiB-h = US$0.58 (us-central1)" in lines
    assert any(line.startswith("disk:    100 GiB x 25.000 h") and "(northamerica-northeast2" in line for line in lines)
    assert [line for line in lines if "still exists" in line] == [
        "note: the disk in northamerica-northeast2 still exists and is billed until deleted"]
    machine = 1 * 0.853624312 + 3 * 0.939925708
    disk = (42 + 25) * 100 * 0.000136986
    assert lines[-1] == f"total:   US${machine + disk:.2f}"


def test_stops_logged_by_failed_starts_add_no_machine_time():
    # A start that fails for lack of capacity moves GCP's lastStopTimestamp,
    # so the next start.sh or stop.sh logs a stop with no start before it.
    failed = (
        "2026-11-29T05:00:00+00:00\tstop\tvm\tus-central1-a\n"
        "2026-11-29T05:10:00+00:00\tstop\tvm\tus-central1-a\n"
    )

    lines = gcp_usage.report(gcp_usage.parse(LOG + failed), NOW)

    assert lines[3] == "machine: 2.500 h x US$0.853624312/h = US$2.13 (us-central1)"
    assert lines[4].startswith("disk:    100 GiB x 10.000 h")


def test_a_deletion_in_another_zone_does_not_end_the_run():
    # start.sh moved the VM to us-east4 and then deleted the old disk in us-central1-c.
    moved = (
        "2026-12-06T01:00:00+00:00\tstart\tvm\tus-central1-c\n"
        "2026-12-06T02:00:00+00:00\tstop\tvm\tus-central1-c\n"
        "2026-12-06T03:00:00+00:00\tstart\tvm\tus-east4-c\n"
        "2026-12-06T03:05:00+00:00\tdelete\tvm\tus-central1-c\n"
    )
    runs = gcp_usage.running(gcp_usage.parse(moved), datetime.fromisoformat("2026-12-06T05:00:00+00:00"))
    assert [(r.region, r.hours, r.open) for r in runs] == [("us-central1", 1.0, False), ("us-east4", 2.0, True)]



def test_disk_is_billed_for_each_creation_to_deletion_span():
    log = LOG + (
        "2026-11-29T05:00:00+00:00\tdelete\tvm\tus-central1-a\n"
        "2026-11-29T08:00:00+00:00\tstart\tvm\tus-central1-b\n"
        "2026-11-29T09:00:00+00:00\tstop\tvm\tus-central1-b\n"
    )

    lines = gcp_usage.report(gcp_usage.parse(log), NOW)

    # 01:00-05:00 for the first disk, 08:00-11:00 (now) for the second.
    assert lines[5] == "disk:    100 GiB x 7.000 h x US$0.000136986/GiB-h = US$0.10 (us-central1)"


def test_each_region_is_priced_on_its_own_and_assumed_disk_prices_say_so(monkeypatch):
    monkeypatch.setitem(gcp_usage.PRICES, "us-east1", gcp_usage.Price(2.0, 0.001, disk_confirmed=False))
    log = (
        "2026-11-29T01:00:00+00:00\tstart\tvm\tus-central1-a\n"
        "2026-11-29T02:00:00+00:00\tstop\tvm\tus-central1-a\n"
        "2026-11-29T03:00:00+00:00\tdelete\tvm\tus-central1-a\n"
        "2026-11-29T04:00:00+00:00\tstart\tvm\tus-east1-b\n"
        "2026-11-29T07:00:00+00:00\tstop\tvm\tus-east1-b\n"
    )

    lines = gcp_usage.report(gcp_usage.parse(log), NOW)

    assert lines[2].split()[-1] == "us-east1"
    assert lines[3] == "machine: 1.000 h x US$0.853624312/h = US$0.85 (us-central1)"
    assert lines[4] == "machine: 3.000 h x US$2.0/h = US$6.00 (us-east1)"
    # Disks: 01:00-03:00 in us-central1, 04:00-11:00 (now) in us-east1.
    assert lines[5] == "disk:    100 GiB x 2.000 h x US$0.000136986/GiB-h = US$0.03 (us-central1)"
    assert lines[6] == (
        "disk:    100 GiB x 7.000 h x US$0.001/GiB-h = US$0.70 (us-east1, disk price assumed: us-central1's)"
    )
    assert lines[7] == "note: the disk in us-east1 still exists and is billed until deleted"
    assert lines[8] == "total:   US$7.58"


def test_a_zone_outside_the_price_table_is_an_error():
    with pytest.raises(ValueError, match="no price for region europe-west4"):
        gcp_usage.report(gcp_usage.parse("2026-11-29T01:00:00+00:00\tstart\tvm\teurope-west4-a\n"), NOW)


def test_us_east4_has_its_own_machine_price():
    log = (
        "2026-11-29T01:00:00+00:00\tstart\tvm\tus-east4-a\n"
        "2026-11-29T03:00:00+00:00\tstop\tvm\tus-east4-a\n"
    )

    assert gcp_usage.report(gcp_usage.parse(log), NOW)[2] == "machine: 2.000 h x US$0.850829188/h = US$1.70 (us-east4)"
