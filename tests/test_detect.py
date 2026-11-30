import subprocess
import sys
from types import SimpleNamespace

import pytest

import odinlib._detect as detect_module
from odinlib import detect
from odinlib._detect import DetectionError, _run_probe
from odinlib import _versions as versions
from odinlib._versions import SdkNotInstalled, releases, saved_firmware

SDKS = {sdk.id: sdk for sdk in releases()}


@pytest.fixture
def all_installed(monkeypatch):
    everything = releases()
    choose = versions.select_sdk
    monkeypatch.setattr(detect_module, "installed_releases", lambda: everything)
    monkeypatch.setattr(detect_module, "select_sdk", lambda firmware, installed=None: choose(firmware, everything))
    return everything


def found(soc=(0, 12, 0), **extra):
    versions = {k: (0, 0, 0) for k in ("kernel", "mcu", "daemon", "slam")}
    versions["soc"] = list(soc)
    return {"ok": True, "stage": "ok", "code": 0, "versions": versions, "serial": "", "model": "", **extra}


def failed(stage, code=0):
    return {"ok": False, "stage": stage, "code": code}


def scripted(*results):
    """A probe that returns these results in turn and records the SDKs asked."""
    calls = []

    def run(sdk, timeout):
        calls.append(sdk.id)
        return results[min(len(calls), len(results)) - 1]

    run.calls = calls
    return run


def test_newest_sdk_is_asked_first(all_installed):
    probe = scripted(found())
    result = detect(run_probe=probe)
    assert probe.calls == ["0.14.5"]
    assert result.firmware == "0.12.0"
    assert result.sdk.id == "0.12.0"
    assert result.probed_with == "0.14.5"


def test_older_sdk_is_tried_when_one_cannot_read(all_installed):
    probe = scripted(failed("version", -5), failed("crash", -11), found((0, 13, 2)))
    result = detect(run_probe=probe)
    assert probe.calls == ["0.14.5", "0.14.0", "0.12.0"]
    assert result.sdk.id == "0.14.0"      # firmware 0.13.2 -> SDK 0.14.0


def test_no_device_is_confirmed_once_then_reported(all_installed):
    probe = scripted(failed("attach"))
    with pytest.raises(DetectionError, match="No Odin found") as info:
        detect(run_probe=probe)
    assert info.value.stage == "attach"
    assert len(probe.calls) == 2


def test_busy_device_stops_immediately(all_installed):
    probe = scripted(failed("busy"))
    with pytest.raises(DetectionError, match="another program"):
        detect(run_probe=probe)
    assert probe.calls == ["0.14.5"]


def test_all_failures_are_explained(all_installed):
    with pytest.raises(DetectionError) as info:
        detect(run_probe=scripted(failed("create", -7)))
    assert "0.14.5" in str(info.value) and "code -7" in str(info.value)


def test_saving_writes_the_setting(all_installed):
    detect(run_probe=scripted(found((0, 12, 0))), save=True)
    assert saved_firmware() == "0.12.0"


def test_nothing_installed(monkeypatch):
    monkeypatch.setattr(detect_module, "installed_releases", lambda: [])
    with pytest.raises(SdkNotInstalled):
        detect()


def test_run_probe_reports_a_crash(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=-11, stdout="", stderr="Segmentation fault"))
    result = _run_probe(SDKS["0.12.0"], 1.0)
    assert result["ok"] is False and result["stage"] == "crash" and result["code"] == -11
    assert "Segmentation fault" in result["output"]


def test_run_probe_reports_a_timeout(monkeypatch):
    def expire(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(subprocess, "run", expire)
    assert _run_probe(SDKS["0.12.0"], 1.0)["stage"] == "timeout"


def test_run_probe_reads_the_result_file(monkeypatch):
    def fake(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "odinlib._probe"]
        path = command[command.index("--out") + 1]
        with open(path, "w") as handle:
            handle.write('{"ok": true, "stage": "ok"}')
        return SimpleNamespace(returncode=0, stdout="noise from the SDK", stderr="")

    monkeypatch.setattr(subprocess, "run", fake)
    assert _run_probe(SDKS["0.12.0"], 1.0) == {"ok": True, "stage": "ok"}
