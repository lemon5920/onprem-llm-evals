#!/usr/bin/env python3
"""A stand-in for the gcloud commands scripts/gcp/*.sh send, keeping VMs, disks, and snapshots in a JSON
state file (FAKE_STATE) and recording each call (FAKE_CALLS, one JSON list per line).

The state also holds the scenario: `stockout` maps a zone to how many more starts or creates there fail
for lack of capacity (-1: always), `errors` maps a zone to a message every start or create there fails
with, and `fail` lists operations (`instances delete`, `disks delete`, `snapshots delete`) that fail.
Like GCP, a start that fails moves the VM's lastStopTimestamp. With `vm_home` set, `compute ssh` runs its
--command with bash in that directory, as the VM's home. Not a model of gcloud beyond that.
"""

import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta

START = datetime(2026, 12, 6, tzinfo=UTC)


def main(argv: list[str]) -> int:
    with open(os.environ["FAKE_CALLS"], "a") as calls:
        calls.write(json.dumps(argv) + "\n")
    path = os.environ["FAKE_STATE"]
    with open(path) as file:
        state = json.load(file)
    words = [a for a in argv if not a.startswith("--")]
    flags = dict(a[2:].partition("=")[::2] for a in argv if a.startswith("--"))
    code = run(state, words, flags)
    with open(path, "w") as file:
        json.dump(state, file)
    return code


def now(state: dict) -> str:
    state["clock"] = state.get("clock", 0) + 1
    return (START + timedelta(minutes=state["clock"])).isoformat()


def filtered(text: str) -> tuple[str, str | None]:
    name = re.search(r"name=\(([^)]*)\)", text).group(1)
    zone = re.search(r"zone:\(([^)]*)\)", text)
    return name, zone.group(1) if zone else None


def fields(fmt: str) -> list[str]:
    return re.fullmatch(r"value\((.*)\)", fmt).group(1).split(",")


def capacity(state: dict, zone: str) -> str | None:
    """The error a start or create in the zone gets, if any."""
    if zone in state.get("errors", {}):
        return state["errors"][zone]
    left = state.get("stockout", {}).get(zone, 0)
    if left:
        if left > 0:
            state["stockout"][zone] = left - 1
        return f"ERROR: (gcloud.compute.instances) The zone '{zone}' does not have enough resources available"
    return None


def run(state: dict, words: list[str], flags: dict[str, str]) -> int:
    if words[:1] == ["compute"] and words[1:2] == ["ssh"]:
        if "vm_home" in state:
            sys.stdout.flush()
            return subprocess.run(["bash", "-c", flags["command"]], cwd=state["vm_home"]).returncode
        print("shutdown scheduled for 2026-12-06T02:00:00Z")
        return 0
    group, verb = words[1], words[2]
    vms, disks, snapshots = state["instances"], state["disks"], state["snapshots"]
    zone = flags.get("zone")
    if f"{group} {verb}" in state.get("fail", []):
        print(f"ERROR: {group} {verb} failed", file=sys.stderr)
        return 1
    if group == "instances" and verb == "list":
        name, only = filtered(flags["filter"])
        rows = [z for z in vms if only in (None, z)]
        for z in rows:
            values = {"zone.basename()": z, "status": vms[z]["status"], "name": name}
            print("\t".join(values[f] for f in fields(flags["format"])) if "format" in flags else f"{name} {z}")
        return 0
    if group == "instances" and verb == "describe":
        if zone not in vms:
            print("ERROR: not found", file=sys.stderr)
            return 1
        vm = vms[zone]
        values = {"status": vm["status"], "lastStartTimestamp": vm.get("lastStart", ""),
                  "lastStopTimestamp": vm.get("lastStop", ""), "disks[0].source.basename()": vm["disk"]}
        print(values[fields(flags["format"])[0]])
        return 0
    if group == "instances" and verb == "start":
        error = capacity(state, zone)
        if error:
            vms[zone]["lastStop"] = now(state)
            print(error, file=sys.stderr)
            return 1
        vms[zone].update(status="RUNNING", lastStart=now(state))
        return 0
    if group == "instances" and verb == "stop":
        vms[zone].update(status="TERMINATED", lastStop=now(state))
        return 0
    if group == "instances" and verb == "create":
        error = capacity(state, zone)
        if error:
            print(error, file=sys.stderr)
            return 1
        if "create-disk" in flags:
            spec = dict(part.split("=", 1) for part in flags["create-disk"].split(","))
            source = spec["source-snapshot"].rsplit("/", 1)[1]
            assert source in snapshots, f"no snapshot {source}"
            disk = {"name": spec["name"], "sizeGb": spec["size"].removesuffix("GB"), "source": source}
        else:
            disk = {"name": words[3], "sizeGb": flags["boot-disk-size"].removesuffix("GB"), "source": ""}
        key = f"{zone}/{disk['name']}"
        if key in disks:
            print(f"ERROR: disk {disk['name']} already exists", file=sys.stderr)
            return 1
        disks[key] = {"sizeGb": disk["sizeGb"], "users": 1, "sourceSnapshot": disk["source"]}
        vms[zone] = {"status": "RUNNING", "lastStart": now(state), "disk": disk["name"]}
        print(f"Created [{zone}/{words[3]}].")
        return 0
    if group == "instances" and verb == "delete":
        vm = vms.pop(zone)
        key = f"{zone}/{vm['disk']}"
        if "delete-disks" in flags:
            disks.pop(key, None)
        elif key in disks:
            disks[key]["users"] = 0
        return 0
    if group == "disks" and verb == "describe":
        disk = disks[f"{zone}/{words[3]}"]
        print({"sizeGb": disk["sizeGb"], "sourceSnapshot.basename()": disk["sourceSnapshot"]}[
            fields(flags["format"])[0]])
        return 0
    if group == "disks" and verb == "list":
        name, only = filtered(flags["filter"])
        for key, disk in disks.items():
            z, n = key.split("/")
            if n == name and only in (None, z):
                values = {"zone.basename()": z, "name": n, "users.len()": str(disk["users"])}
                print("\t".join(values[f] for f in fields(flags["format"])))
        return 0
    if group == "disks" and verb == "snapshot":
        snapshots.append(flags["snapshot-names"])
        return 0
    if group == "disks" and verb == "delete":
        del disks[f"{zone}/{words[3]}"]
        return 0
    if group == "snapshots" and verb == "list":
        name, _ = filtered(flags["filter"])
        if name in snapshots:
            print(name)
        return 0
    if group == "snapshots" and verb == "delete":
        snapshots.remove(words[3])
        return 0
    print(f"fake gcloud: unhandled {words} {flags}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
