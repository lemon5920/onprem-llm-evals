from datetime import datetime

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

    assert lines[1].split() == ["2026-11-29T01:00:00+00:00", "2026-11-29T02:30:00+00:00", "1.500"]
    assert lines[2].split() == ["2026-11-29T03:00:00+00:00", "2026-11-29T04:00:00+00:00", "1.000"]
    assert lines[3] == "machine: 2.500 h x US$0.853624312/h = US$2.13"
    assert lines[4] == (
        "disk:    100 GiB x 10.000 h x US$0.000136986/GiB-h = US$0.14 (disk still exists)"
    )
    assert lines[5] == "total:   US$2.27"


def test_start_without_stop_runs_until_now_and_says_so():
    events = gcp_usage.parse(LOG + "2026-11-29T10:00:00+00:00\tstart\tvm\tus-central1-a\n")

    lines = gcp_usage.report(events, NOW)

    assert "still running" in lines[3]
    assert lines[4].startswith("machine: 3.500 h")
    assert lines[-1].startswith("note: the last start has no logged stop")


def test_disk_billing_ends_at_delete():
    events = gcp_usage.parse(LOG + "2026-11-29T05:00:00+00:00\tdelete\tvm\tus-central1-a\n")

    assert gcp_usage.report(events, NOW)[4] == (
        "disk:    100 GiB x 4.000 h x US$0.000136986/GiB-h = US$0.05"
    )
