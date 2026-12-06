"""scripts/gcp/start.sh and the scripts around it against a stand-in gcloud (tests/fake_gcloud.py) that keeps
VMs, disks, and snapshots in a file: the start in the VM's zone, the move to another zone by snapshot when
that zone has no capacity, the wait and the next round, the stop on any other error, the convergence after an
interruption, the zones that do not offer the VM, and the usage log. No real gcloud is run."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

import gcp_errors
from onprem_llm_evals import gcp_usage

REPO = Path(__file__).resolve().parent.parent
NAME = "llm-evals-g2"
HOME = "us-central1-c"
# What common.sh's ZONES are tried in, without HOME.
OTHERS = ["us-east4-a", "us-east4-c", "us-central1-a", "us-central1-b", "us-east1-b", "us-east1-c", "us-east1-d",
          "us-west1-a", "us-west1-b", "us-west1-c", "northamerica-northeast1-b", "northamerica-northeast1-c",
          "northamerica-northeast2-a", "northamerica-northeast2-b", "us-west4-a", "us-west4-c"]
SNAPSHOT = f"{NAME}-move-20261205t040557"
# Flags every call passes before the command.
GLOBAL = {"--project", "--account", "--quiet"}
STOPPED = {"status": "TERMINATED", "lastStart": "2026-12-05T04:05:57+00:00",
           "lastStop": "2026-12-05T09:40:28+00:00", "disk": NAME}


def stopped_vm(**scenario):
    """A VM stopped in HOME with its boot disk, and the log of its last run."""
    return {"instances": {HOME: dict(STOPPED)}, "disks": {f"{HOME}/{NAME}": {"sizeGb": "100", "users": 1,
                                                                              "sourceSnapshot": ""}},
            "snapshots": [], **scenario}


@pytest.fixture
def gcp(tmp_path):
    shutil.copytree(REPO / "scripts" / "gcp", tmp_path / "scripts" / "gcp")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO / "tests" / "fake_gcloud.py"}" "$@"\n')
    (bin_dir / "gcloud").chmod(0o755)
    log = tmp_path / ".gcp" / "usage.tsv"
    log.parent.mkdir()
    state_file, calls_file = tmp_path / "state.json", tmp_path / "calls"

    class Run:
        state: dict
        calls: list[list[str]]

        def __call__(self, script, *args, state=None, **env):
            if state is not None:
                state_file.write_text(json.dumps(state))
            calls_file.write_text("")
            result = subprocess.run(
                ["bash", str(tmp_path / "scripts" / "gcp" / script), *args], capture_output=True, text=True,
                env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GCP_PROJECT": "p",
                     "GCP_ACCOUNT": "a", "FAKE_STATE": str(state_file), "FAKE_CALLS": str(calls_file),
                     "GCP_STOCKOUT_WAIT_SECONDS": "0", "GCP_POLL_SECONDS": "0", **env})
            self.state = json.loads(state_file.read_text())
            self.calls = [[arg for arg in json.loads(line) if arg.partition("=")[0] not in GLOBAL]
                          for line in calls_file.read_text().splitlines()]
            return result

        def did(self, *words):
            """The calls that begin with these words, as `<zone> <name>` or the call."""
            return [c for c in self.calls if c[:len(words)] == list(words)]

        def log(self):
            return [line.split("\t") for line in log.read_text().splitlines()] if log.exists() else []

    run = Run()
    log.write_text(f"2026-12-05T04:05:57+00:00\tstart\t{NAME}\t{HOME}\n")
    return run


def zone_of(call):
    return next(arg.removeprefix("--zone=") for arg in call if arg.startswith("--zone="))


def test_the_vm_starts_in_its_zone_when_there_is_capacity(gcp):
    result = gcp("start.sh", state=stopped_vm())
    assert result.returncode == 0, result.stderr
    assert [zone_of(c) for c in gcp.did("compute", "instances", "start")] == [HOME]
    assert not gcp.did("compute", "disks", "snapshot") and not gcp.did("compute", "instances", "create")
    assert gcp.state["instances"][HOME]["status"] == "RUNNING"
    assert [line[1:] for line in gcp.log()] == [
        ["start", NAME, HOME], ["stop", NAME, HOME], ["start", NAME, HOME]]
    assert any("sudo shutdown -h +120" in arg for arg in gcp.did("compute", "ssh")[0])


def test_a_stockout_moves_the_vm_to_the_next_zone_with_one_snapshot_then_deletes_the_old_ones(gcp):
    result = gcp("start.sh", state=stopped_vm(stockout={HOME: -1, "us-east4-a": -1}))
    assert result.returncode == 0, result.stderr

    (snapshot,) = gcp.did("compute", "disks", "snapshot")
    assert snapshot[3:] == [NAME, f"--zone={HOME}", f"--snapshot-names={SNAPSHOT}", "--storage-location=us"]
    creates = gcp.did("compute", "instances", "create")
    assert [zone_of(c) for c in creates] == ["us-east4-a", "us-east4-c"]
    assert (f"--create-disk=name={NAME},boot=yes,auto-delete=no,size=100GB,type=pd-balanced,"
            f"source-snapshot=projects/p/global/snapshots/{SNAPSHOT}") in creates[1]
    assert "--image-project=deeplearning-platform-release" not in creates[1]

    deletes = [c[:4] + [zone_of(c)] if any(a.startswith("--zone=") for a in c) else c[:4] for c in gcp.calls
               if c[2:3] == ["delete"]]
    assert deletes == [["compute", "instances", "delete", NAME, HOME], ["compute", "disks", "delete", NAME, HOME],
                       ["compute", "snapshots", "delete", SNAPSHOT]]
    assert "--keep-disks=boot" in gcp.did("compute", "instances", "delete")[0]
    assert gcp.state["instances"] == {"us-east4-c": gcp.state["instances"]["us-east4-c"]}
    assert gcp.state["instances"]["us-east4-c"]["status"] == "RUNNING"
    assert list(gcp.state["disks"]) == [f"us-east4-c/{NAME}"] and gcp.state["snapshots"] == []
    assert gcp.did("compute", "ssh")

    events = [line[1:] for line in gcp.log()]
    assert events == [["start", NAME, HOME], ["stop", NAME, HOME], ["start", NAME, "us-east4-c"],
                      ["delete", NAME, HOME]], "no stop for the failed start, nor for the old zone after the move"


def test_the_usage_report_bills_the_moved_vm_until_now_and_the_old_disk_until_its_deletion(gcp):
    gcp("start.sh", state=stopped_vm(stockout={HOME: -1, "us-east4-a": -1}))
    now = datetime.fromisoformat(gcp.log()[2][0]).replace(hour=23)
    events = gcp_usage.parse("\n".join("\t".join(line) for line in gcp.log()))
    runs = gcp_usage.running(events, now)
    assert runs[-1].open and runs[-1].region == "us-east4", "the old zone's deletion does not end the new run"
    spans = gcp_usage.disks(events, now)
    old = [s for s in spans if s.region == "us-central1"]
    assert len(old) == 1 and not old[0].open and old[0].end == datetime.fromisoformat(gcp.log()[3][0])
    assert [s for s in spans if s.region == "us-east4"][0].open


def test_when_no_zone_has_capacity_it_waits_then_tries_the_old_zone_first_with_the_same_snapshot(gcp):
    stockout = {HOME: 2, **{zone: -1 for zone in OTHERS[1:]}, OTHERS[0]: 1}
    result = gcp("start.sh", state=stopped_vm(stockout=stockout))
    assert result.returncode == 0, result.stderr
    assert "trying us-central1-c again in 0 s" in result.stderr
    assert len(gcp.did("compute", "disks", "snapshot")) == 1
    tried = [zone_of(c) for c in gcp.calls if c[1:3] in (["instances", "start"], ["instances", "create"])]
    assert tried == [HOME, *OTHERS, HOME, OTHERS[0]]
    assert list(gcp.state["instances"]) == [OTHERS[0]]


def test_a_later_round_that_starts_the_old_vm_deletes_the_unused_snapshot(gcp):
    result = gcp("start.sh", state=stopped_vm(stockout={HOME: 1, **{zone: -1 for zone in OTHERS}}))
    assert result.returncode == 0, result.stderr
    assert gcp.state["instances"][HOME]["status"] == "RUNNING" and gcp.state["snapshots"] == []
    assert gcp.did("compute", "snapshots", "delete") and not gcp.did("compute", "instances", "delete")


def test_max_minutes_ends_the_rounds_and_keeps_the_snapshot_and_logs_no_stop_for_failed_starts(gcp):
    result = gcp("start.sh", "--max-minutes", "0", state=stopped_vm(stockout={z: -1 for z in [HOME, *OTHERS]}))
    assert result.returncode == 1
    assert f"Snapshot {SNAPSHOT} is kept" in result.stderr
    assert gcp.state["snapshots"] == [SNAPSHOT] and list(gcp.state["instances"]) == [HOME]
    assert [line[1] for line in gcp.log()] == ["start", "stop"]

    again = gcp("start.sh", "--max-minutes", "0")
    assert again.returncode == 1 and "Reusing snapshot" in again.stderr
    assert not gcp.did("compute", "disks", "snapshot")
    assert [line[1] for line in gcp.log()] == ["start", "stop"], "the failed starts moved lastStop; still no stop"


@pytest.mark.parametrize("where", ["start", "create"])
def test_an_error_that_is_not_a_stockout_stops_at_once_and_deletes_nothing(gcp, where):
    errors = {HOME: "ERROR: Quota 'NVIDIA_L4_GPUS' exceeded."} if where == "start" else {
        "us-east4-a": "ERROR: Quota 'GPUS_ALL_REGIONS' exceeded. Limit: 1.0 globally."}
    stockout = {} if where == "start" else {HOME: -1}
    result = gcp("start.sh", state=stopped_vm(errors=errors, stockout=stockout))
    assert result.returncode == 1
    assert "not a stockout; stopping" in result.stderr and "Quota" in result.stderr
    assert len(gcp.did("compute", "instances", "create")) == (0 if where == "start" else 1)
    assert not [c for c in gcp.calls if c[2:3] == ["delete"]]
    assert gcp.state["instances"][HOME]["status"] == "TERMINATED"


def interrupted():
    """A move interrupted after the new VM came up: both VMs, both disks, and the snapshot."""
    state = stopped_vm()
    state["instances"]["us-east4-a"] = {"status": "RUNNING", "lastStart": "2026-12-06T01:00:00+00:00",
                                        "disk": NAME}
    state["disks"][f"us-east4-a/{NAME}"] = {"sizeGb": "100", "users": 1, "sourceSnapshot": SNAPSHOT}
    state["snapshots"] = [SNAPSHOT]
    return state


def test_a_rerun_after_an_interruption_keeps_the_running_vm_and_deletes_the_old_one(gcp):
    result = gcp("start.sh", state=interrupted())
    assert result.returncode == 0, result.stderr
    assert "finishing an interrupted move" in result.stderr
    assert not gcp.did("compute", "instances", "start") and not gcp.did("compute", "instances", "create")
    assert list(gcp.state["instances"]) == ["us-east4-a"]
    assert list(gcp.state["disks"]) == [f"us-east4-a/{NAME}"] and gcp.state["snapshots"] == []
    assert [line[1:] for line in gcp.log()][-2:] == [["start", NAME, "us-east4-a"], ["delete", NAME, HOME]]


def test_a_rerun_after_the_old_vm_but_not_its_disk_was_deleted_deletes_the_disk(gcp):
    state = interrupted()
    del state["instances"][HOME]
    state["disks"][f"{HOME}/{NAME}"]["users"] = 0
    result = gcp("start.sh", state=state)
    assert result.returncode == 0, result.stderr
    assert list(gcp.state["disks"]) == [f"us-east4-a/{NAME}"] and gcp.state["snapshots"] == []


@pytest.mark.parametrize("script", ["stop.sh", "ssh.sh"])
def test_with_two_vms_the_other_scripts_use_the_running_one(gcp, script):
    result = gcp(script, state=interrupted())
    assert result.returncode == 0, result.stderr
    calls = gcp.did("compute", "instances", "stop") or gcp.did("compute", "ssh")
    assert [zone_of(c) for c in calls] == ["us-east4-a"]


def test_with_two_vms_and_none_running_the_scripts_refuse_to_guess(gcp):
    state = interrupted()
    state["instances"]["us-east4-a"]["status"] = "TERMINATED"
    for script in ("stop.sh", "start.sh"):
        result = gcp(script, state=state)
        assert result.returncode == 1 and "more than one llm-evals-g2" in result.stderr
    assert not [c for c in gcp.calls if c[2:3] in (["stop"], ["delete"], ["start"])]


def test_a_failed_deletion_keeps_the_new_vm_and_lists_what_is_left(gcp):
    result = gcp("start.sh", state=stopped_vm(stockout={HOME: -1}, fail=["disks delete"]))
    assert result.returncode == 1
    assert f"could not delete disk {NAME} in {HOME}; left: that disk and snapshot {SNAPSHOT}" in result.stderr
    assert gcp.state["instances"]["us-east4-a"]["status"] == "RUNNING"
    assert f"{HOME}/{NAME}" in gcp.state["disks"] and gcp.state["snapshots"] == [SNAPSHOT]
    assert gcp.did("compute", "ssh"), "the dead-man switch is armed before anything is deleted"
    assert [line[1] for line in gcp.log()][-1] == "start", "no deletion is logged for a disk that still exists"

    rerun = gcp("start.sh", state={**gcp.state, "fail": []})
    assert rerun.returncode == 0, rerun.stderr
    assert list(gcp.state["disks"]) == [f"us-east4-a/{NAME}"] and gcp.state["snapshots"] == []


def test_here_only_tries_the_vms_zone(gcp):
    result = gcp("start.sh", "--here", "--max-minutes", "0", state=stopped_vm(stockout={HOME: -1}))
    assert result.returncode == 1
    assert [c[1:3] for c in gcp.calls if c[2:3] in (["start"], ["create"], ["snapshot"])] == [["instances", "start"]]


def test_the_zones_go_from_the_lowest_g2_price_to_the_highest(gcp):
    script = 'source scripts/gcp/common.sh; printf "%s\\n" "${ZONES[@]}"'
    zones = subprocess.run(["bash", "-c", script], cwd=REPO, capture_output=True, text=True, check=True,
                           env={**os.environ, "GCP_PROJECT": "p", "GCP_ACCOUNT": "a"}).stdout.split()
    assert sorted(zones) == sorted([HOME, *OTHERS])
    prices = [gcp_usage.PRICES[gcp_usage.region(zone)].machine_usd_per_hour for zone in zones]
    assert prices == sorted(prices)


def test_create_tries_the_cheapest_zone_first(gcp):
    result = gcp("create.sh", state={"instances": {}, "disks": {}, "snapshots": [], "stockout": {"us-east4-a": -1}})
    assert result.returncode == 0, result.stderr
    assert [zone_of(c) for c in gcp.did("compute", "instances", "create")] == ["us-east4-a", "us-east4-c"]
    assert "--image=common-cu129-ubuntu-2204-nvidia-580-v20261125" in gcp.did("compute", "instances", "create")[1]


def test_a_snapshot_the_script_did_not_take_is_kept(gcp):
    state = interrupted()
    state["disks"][f"us-east4-a/{NAME}"]["sourceSnapshot"] = "backup-before-upgrade"
    state["snapshots"] = ["backup-before-upgrade"]
    result = gcp("start.sh", state=state)
    assert result.returncode == 0, result.stderr
    assert gcp.state["snapshots"] == ["backup-before-upgrade"] and list(gcp.state["instances"]) == ["us-east4-a"]


def test_pull_keeps_a_runs_symlink_and_the_runs_already_here(gcp, tmp_path):
    vm_runs = tmp_path / "vm" / "onprem-llm-evals" / "runs"
    for run_id, text in [("old", "from the VM"), ("new", "from the VM")]:
        (vm_runs / run_id).mkdir(parents=True)
        (vm_runs / run_id / "run.json").write_text(text)
    elsewhere = tmp_path / "elsewhere" / "runs"
    (elsewhere / "old").mkdir(parents=True)
    (elsewhere / "old" / "run.json").write_text("here")
    (tmp_path / "runs").symlink_to(elsewhere)
    state = {**stopped_vm(), "vm_home": str(tmp_path / "vm")}
    state["instances"][HOME]["status"] = "RUNNING"
    result = gcp("pull.sh", state=state)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "runs").is_symlink()
    assert (elsewhere / "old" / "run.json").read_text() == "here"
    assert (elsewhere / "new" / "run.json").read_text() == "from the VM"
    assert "runs: 1 new" in result.stdout


def test_pull_copies_the_bench_logs_without_overwriting(gcp, tmp_path):
    vm_bench = tmp_path / "vm" / "onprem-llm-evals" / ".server" / "bench"
    for name in ("20261206T100000Z-vllm-m", "20261206T110000Z-sglang-m"):
        (vm_bench / name).mkdir(parents=True)
        (vm_bench / name / "bench.txt").write_text("outcome: measured\n")
    here = tmp_path / ".server" / "gcp-bench" / "20261206T100000Z-vllm-m"
    here.mkdir(parents=True)
    (here / "bench.txt").write_text("kept\n")
    state = {**stopped_vm(), "vm_home": str(tmp_path / "vm")}
    state["instances"][HOME]["status"] = "RUNNING"
    result = gcp("pull.sh", state=state)
    assert result.returncode == 0, result.stderr
    assert (here / "bench.txt").read_text() == "kept\n"
    assert (tmp_path / ".server" / "gcp-bench" / "20261206T110000Z-sglang-m" / "bench.txt").exists()
    assert "bench: 2 in" in result.stdout


# How common.sh tells the three failures apart, on what gcloud printed on 2026-12-05 (tests/gcp_errors.py).
UNSUPPORTED_MESSAGE = ("A g2-standard-8 VM instance with 1 nvidia-l4 accelerator(s) is not supported in the us-east1-d "
                       "zone with your configuration.  Retry your request in a zone that supports the machine type "
                       "and configuration you require. For more information, view the troubleshooting documentation.")


def common(function, text):
    script = f'source scripts/gcp/common.sh; {function} "$1"'
    return subprocess.run(["bash", "-c", script, "bash", text], cwd=REPO, capture_output=True, text=True, check=True,
                          env={**os.environ, "GCP_PROJECT": "p", "GCP_ACCOUNT": "a"}).stdout.strip()


@pytest.mark.parametrize("output, kind", [
    (gcp_errors.STOCKOUT_START, "stockout"),
    (gcp_errors.STOCKOUT_PLAIN_CODE, "stockout"),
    (gcp_errors.UNSUPPORTED_CREATE, "unsupported"),
    ("ERROR: The zone 'us-east4-a' does not have enough resources available", "stockout"),
    ("ERROR: Quota 'GPUS_ALL_REGIONS' exceeded. Limit: 1.0 globally.", "other"),
])
def test_a_failure_is_a_stockout_an_unsupported_zone_or_something_else(output, kind):
    assert common("zone_failure", output) == kind


def test_the_message_of_an_unsupported_zone_is_unwrapped_onto_one_line():
    assert common("failure_message", gcp_errors.UNSUPPORTED_CREATE) == UNSUPPORTED_MESSAGE


def test_a_zone_that_does_not_offer_the_vm_is_tried_once_per_run_and_listed_at_the_end(gcp):
    stockout = {HOME: 1, **{zone: -1 for zone in OTHERS if zone != "us-east1-d"}}
    errors = {"us-east1-d": gcp_errors.UNSUPPORTED_CREATE, "northamerica-northeast1-b": gcp_errors.STOCKOUT_PLAIN_CODE}
    result = gcp("start.sh", state=stopped_vm(stockout=stockout, errors=errors))
    assert result.returncode == 0, result.stderr
    tried = [zone_of(c) for c in gcp.calls if c[1:3] in (["instances", "start"], ["instances", "create"])]
    assert tried == [HOME, *OTHERS, HOME], "the unsupported zone is not tried in the second round"
    assert "not a stockout" not in result.stderr
    assert f"Skipped, not offered with this configuration:\n  us-east1-d: {UNSUPPORTED_MESSAGE}\n" in result.stderr
    assert gcp.state["instances"][HOME]["status"] == "RUNNING"


def test_a_later_round_skips_the_unsupported_zone_and_moves_on(gcp):
    stockout = {HOME: 2, **{zone: -1 for zone in OTHERS if zone not in ("us-east1-d", "us-west1-a")}, "us-west1-a": 1}
    result = gcp("start.sh", state=stopped_vm(stockout=stockout, errors={"us-east1-d": gcp_errors.UNSUPPORTED_CREATE}))
    assert result.returncode == 0, result.stderr
    tried = [zone_of(c) for c in gcp.calls if c[1:3] in (["instances", "start"], ["instances", "create"])]
    second = OTHERS[:OTHERS.index("us-west1-a") + 1]
    assert tried == [HOME, *OTHERS, HOME, *[z for z in second if z != "us-east1-d"]]
    assert list(gcp.state["instances"]) == ["us-west1-a"] and "us-east1-d: A g2-standard-8" in result.stderr


def test_here_stops_when_its_own_zone_does_not_offer_the_vm(gcp):
    result = gcp("start.sh", "--here", state=stopped_vm(errors={HOME: gcp_errors.UNSUPPORTED_CREATE}))
    assert result.returncode == 1
    assert "no zone tried offers g2-standard-8" in result.stderr
    assert len(gcp.did("compute", "instances", "start")) == 1


def test_create_skips_a_zone_that_does_not_offer_the_vm_and_lists_it(gcp):
    zones = OTHERS[:OTHERS.index("us-east1-d")]
    state = {"instances": {}, "disks": {}, "snapshots": [], "stockout": {z: -1 for z in zones if z != HOME},
             "errors": {HOME: gcp_errors.STOCKOUT_START, "us-east1-d": gcp_errors.UNSUPPORTED_CREATE}}
    result = gcp("create.sh", state=state)
    assert result.returncode == 0, result.stderr
    created = [zone_of(c) for c in gcp.did("compute", "instances", "create")]
    assert created[-2:] == ["us-east1-d", "us-west1-a"] and list(gcp.state["instances"]) == ["us-west1-a"]
    assert f"  us-east1-d: {UNSUPPORTED_MESSAGE}" in result.stderr
