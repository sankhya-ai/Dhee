"""Coverage for the installer-facing CLI additions.

  - dhee onboard:  provider picker, API-key prompt, config + secret
    store writes, repo-link prompt handoff
  - dhee update:  editable vs PyPI path
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace










def test_onboard_requires_tty(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("dhee.cli_onboard._open_tty", lambda: (None, None))
    from dhee.cli_onboard import run_onboard

    assert run_onboard(skip_ui_build=True) == 1
    assert "interactive terminal" in capsys.readouterr().err




def test_update_uses_pypi_path_on_non_editable_install(monkeypatch):
    """`dhee update` must run pip install --upgrade when not editable."""
    import dhee.cli_update as cli_update

    runs: list[list[str]] = []

    def _fake_run(cmd, *, cwd=None, check=True):
        runs.append([str(c) for c in cmd])
        return 0

    monkeypatch.setattr(cli_update, "_is_editable_install", lambda: False)
    monkeypatch.setattr(cli_update, "_run", _fake_run)
    monkeypatch.setattr(cli_update, "_relink_binaries", lambda: None)
    monkeypatch.setattr(cli_update, "_print_current_version", lambda: None)
    monkeypatch.setattr(
        cli_update, "_venv_python", lambda: Path("/tmp/fake/venv/bin/python")
    )

    cli_update.cmd_update(SimpleNamespace(from_pypi=False))

    # Must have issued the pip upgrade for the public runtime.
    pip_upgrades = [r for r in runs if "install" in r and "--upgrade" in r and any("dhee" in piece for piece in r)]
    assert pip_upgrades, f"expected pip upgrade, got {runs}"


def test_update_uses_git_pull_when_editable(monkeypatch, tmp_path):
    import dhee.cli_update as cli_update

    runs: list[list[str]] = []
    monkeypatch.setattr(cli_update, "_is_editable_install", lambda: True)
    monkeypatch.setattr(cli_update, "_project_root_for_editable", lambda: tmp_path)
    monkeypatch.setattr(cli_update, "_run", lambda cmd, cwd=None, check=True: runs.append([str(c) for c in cmd]))
    monkeypatch.setattr(cli_update, "_relink_binaries", lambda: None)
    monkeypatch.setattr(cli_update, "_print_current_version", lambda: None)
    monkeypatch.setattr(
        cli_update, "_venv_python", lambda: Path("/tmp/fake/venv/bin/python")
    )

    cli_update.cmd_update(SimpleNamespace(from_pypi=False))

    assert any(r[:2] == ["git", "pull"] for r in runs), runs
    assert any("install" in r and "-e" in r for r in runs), runs


def test_update_from_pypi_flag_overrides_editable(monkeypatch, tmp_path):
    import dhee.cli_update as cli_update

    runs: list[list[str]] = []
    monkeypatch.setattr(cli_update, "_is_editable_install", lambda: True)
    monkeypatch.setattr(cli_update, "_project_root_for_editable", lambda: tmp_path)
    monkeypatch.setattr(cli_update, "_run", lambda cmd, cwd=None, check=True: runs.append([str(c) for c in cmd]))
    monkeypatch.setattr(cli_update, "_relink_binaries", lambda: None)
    monkeypatch.setattr(cli_update, "_print_current_version", lambda: None)
    monkeypatch.setattr(
        cli_update, "_venv_python", lambda: Path("/tmp/fake/venv/bin/python")
    )

    cli_update.cmd_update(SimpleNamespace(from_pypi=True))

    # No git pull; pip upgrades the public runtime instead.
    assert not any(r[:2] == ["git", "pull"] for r in runs), runs
    assert any("install" in r and "--upgrade" in r and "dhee" in r for r in runs)
