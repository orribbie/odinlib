import json
import os
from types import SimpleNamespace

import pytest

import odinlib._probe as probe


@pytest.fixture
def exits(monkeypatch):
    codes = []

    def leave(code):
        codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", leave)
    return codes


def run(monkeypatch, tmp_path, result, exits):
    module = type("Native", (), {"probe_firmware": staticmethod(lambda timeout: result)})
    monkeypatch.setattr(probe, "importlib", SimpleNamespace(import_module=lambda name: module))
    out = tmp_path / "r.json"
    with pytest.raises(SystemExit):
        probe.main(["--sdk", "0.12.0", "--out", str(out), "--timeout", "2"])
    return json.loads(out.read_text()), exits[-1]


def test_success_is_written_and_exits_zero(monkeypatch, tmp_path, exits):
    written, code = run(monkeypatch, tmp_path, {"ok": True, "versions": {"soc": (0, 12, 0)}}, exits)
    assert written["versions"]["soc"] == [0, 12, 0] and code == 0


def test_failure_is_written_and_exits_nonzero(monkeypatch, tmp_path, exits):
    written, code = run(monkeypatch, tmp_path, {"ok": False, "stage": "attach"}, exits)
    assert written["stage"] == "attach" and code == 3
