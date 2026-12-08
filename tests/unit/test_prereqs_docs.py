"""Keeps the documented prerequisites in sync with what scripts/check_prereqs.sh enforces.

Versions come from their single sources: requires-python in pyproject.toml, packageManager in
apps/web/package.json and MIN_NODE / MIN_BLENDER in the checker script. README.md and the project
page (docs/index.html) must quote each of them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_prereqs.sh"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required")


def _script_var(name: str) -> str:
    match = re.search(rf'^{name}="([0-9.]+)"', SCRIPT.read_text(encoding="utf-8"), re.M)
    assert match, f"{name} not found in {SCRIPT}"
    return match.group(1)


def _versions() -> dict[str, str]:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    python = re.search(r'requires-python\s*=\s*">=\s*([0-9.]+)"', pyproject)
    assert python
    package = json.loads((ROOT / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    pnpm = package["packageManager"].removeprefix("pnpm@")
    return {
        "python": python.group(1),
        "pnpm": pnpm,
        "pnpm_major": pnpm.split(".")[0],
        "node": _script_var("MIN_NODE"),
        "blender": _script_var("MIN_BLENDER"),
    }


@pytest.mark.parametrize("doc", ["README.md", "docs/index.html"])
def test_docs_quote_the_enforced_versions(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    versions = _versions()
    for needle in (
        f"Python {versions['python']}+",
        f"Node.js {versions['node']}+",
        f"pnpm {versions['pnpm_major']}+",
        f"Blender {versions['blender']}+",
        versions["pnpm"],
        "make setup",
        "make doctor",
        "make web",
    ):
        assert needle in text, f"{doc} does not mention {needle!r}"


def test_doctor_minimum_python_matches_pyproject() -> None:
    from storyforge.doctor import MIN_PYTHON

    assert ".".join(map(str, MIN_PYTHON)) == _versions()["python"]


def _run(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BASH), str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "NO_COLOR": "1", **env},
        check=False,
    )


def test_find_python_honours_an_explicit_interpreter() -> None:
    found = _run("--find-python", PYTHON=sys.executable)
    assert found.returncode == 0
    assert Path(found.stdout.strip()).resolve() == Path(sys.executable).resolve()


def test_find_python_rejects_a_missing_explicit_interpreter() -> None:
    found = _run("--find-python", PYTHON="/nonexistent/python3.99")
    assert found.returncode == 1
    assert found.stdout.strip() == ""


def test_native_windows_is_redirected_to_wsl() -> None:
    result = _run(STORYFORGE_PREREQS_OS="windows")
    assert result.returncode == 1
    assert "wsl --install" in result.stdout


def test_missing_tools_fail_with_install_hints(tmp_path: Path) -> None:
    # A PATH holding only the basic utilities the script itself needs: no Python, Node.js or pnpm.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("awk", "sed", "grep", "head", "tail", "cut", "uname", "dirname", "env", "make", "git"):
        path = shutil.which(tool)
        if path:
            (bin_dir / tool).symlink_to(path)
    result = _run(PATH=str(bin_dir), HOME=str(tmp_path), STORYFORGE_PREREQS_OS="debian")
    assert result.returncode == 1, result.stdout
    out = result.stdout
    assert "FAIL   python" in out
    assert "FAIL   node" in out
    assert "FAIL   pnpm" in out
    assert "sudo apt install -y python3 python3-venv" in out
    assert "nvm install" in out
    assert "npm install -g pnpm@" in out
    assert "Nothing was installed" in out
