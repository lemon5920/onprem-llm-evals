"""scripts/install-cxx.sh and scripts/check-cxx.sh with a fake gcc, sudo, apt-get, and compiler on a PATH that has
no real compiler: the image's state (gcc only), a stale package list, and a c++ that cannot link."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# Compiles anything: writes the file after -o; prints a version line.
FAKE_CXX = """#!/usr/bin/env bash
[[ "$1" == --version ]] && { echo "g++-12 (fake) 12.3.0"; exit 0; }
while [[ $# -gt 0 ]]; do [[ "$1" == -o ]] && : > "$2"; shift; done
"""
BROKEN_CXX = """#!/usr/bin/env bash
echo "/usr/bin/ld: cannot find -lstdc++" >&2
exit 1
"""
# Installs g++-12 into its own directory, except while the package list is stale (until `apt-get update`).
FAKE_APT = """#!/usr/bin/env bash
echo "$*" >> "$APT_LOG"
dir="$(dirname "$0")"
case "$1" in
  update) rm -f "$dir/stale" ;;
  install)
    [[ -e "$dir/stale" ]] && { echo "E: Unable to locate package g++-12" >&2; exit 100; }
    cp "$dir/fake-cxx" "$dir/g++-12"; chmod +x "$dir/g++-12" ;;
esac
"""
TOOLS = ("bash", "env", "dirname", "cut", "head", "mktemp", "rm", "cat", "cp", "chmod", "ln")


def script(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def vm(tmp_path):
    """A VM image: gcc 12 only. `system` holds the image's commands, `links` is CXX_LINK_DIR."""
    system, links, tools = tmp_path / "system", tmp_path / "links", tmp_path / "tools"
    for d in (system, links, tools):
        d.mkdir()
    for name in TOOLS:
        (tools / name).symlink_to(shutil.which(name))
    script(system / "gcc", '#!/usr/bin/env bash\n[[ "$1" == -dumpversion ]] && echo 12.3.0\n')
    script(system / "sudo", '#!/usr/bin/env bash\nexec "$@"\n')
    script(system / "apt-get", FAKE_APT)
    (system / "fake-cxx").write_text(FAKE_CXX)
    apt_log = tmp_path / "apt.log"
    apt_log.write_text("")

    class Vm:
        def run(self, name):
            return subprocess.run(
                ["bash", str(REPO / "scripts" / name)], capture_output=True, text=True, timeout=30,
                env={"PATH": os.pathsep.join(map(str, (links, system, tools))), "HOME": str(tmp_path),
                     "CXX_LINK_DIR": str(links), "APT_LOG": str(apt_log)})

        def apt_calls(self):
            return apt_log.read_text().splitlines()

    v = Vm()
    v.system, v.links = system, links
    return v


def test_check_names_both_missing_compilers(vm):
    result = vm.run("check-cxx.sh")
    assert result.returncode == 1 and "no g++ c++ on PATH" in result.stderr and "install-cxx.sh" in result.stderr


def test_check_fails_when_cxx_cannot_link(vm):
    script(vm.system / "g++", FAKE_CXX)
    script(vm.system / "c++", BROKEN_CXX)
    result = vm.run("check-cxx.sh")
    assert result.returncode == 1
    assert "cannot find -lstdc++" in result.stderr and "cannot compile and link C++" in result.stderr


def test_check_passes_with_both_compilers(vm):
    script(vm.system / "g++", FAKE_CXX)
    script(vm.system / "c++", FAKE_CXX)
    result = vm.run("check-cxx.sh")
    assert result.returncode == 0, result.stderr


def test_install_on_the_image_updates_a_stale_list_and_links_both_names(vm):
    (vm.system / "stale").write_text("")
    result = vm.run("install-cxx.sh")
    assert result.returncode == 0, result.stderr
    assert vm.apt_calls() == ["install -y g++-12", "update", "install -y g++-12"]
    for name in ("g++", "c++"):
        assert os.readlink(vm.links / name) == str(vm.system / "g++-12")
    assert "c++: g++-12 (fake) 12.3.0" in result.stdout


def test_install_links_an_existing_gxx_without_apt(vm):
    script(vm.system / "g++-12", FAKE_CXX)
    result = vm.run("install-cxx.sh")
    assert result.returncode == 0, result.stderr
    assert vm.apt_calls() == [] and {p.name for p in vm.links.iterdir()} == {"g++", "c++"}


def test_install_leaves_existing_compilers_alone(vm):
    for name in ("g++-12", "g++", "c++"):
        script(vm.system / name, FAKE_CXX)
    result = vm.run("install-cxx.sh")
    assert result.returncode == 0, result.stderr
    assert vm.apt_calls() == [] and not list(vm.links.iterdir())


def test_install_fails_when_apt_cannot_install(vm):
    script(vm.system / "apt-get", '#!/usr/bin/env bash\necho "$*" >> "$APT_LOG"\n[[ "$1" == update ]] || exit 100\n')
    result = vm.run("install-cxx.sh")
    assert result.returncode != 0
    assert vm.apt_calls() == ["install -y g++-12", "update", "install -y g++-12"] and not list(vm.links.iterdir())
