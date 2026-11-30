import pytest

import odinlib.cli as cli
from odinlib import Detection
from odinlib._detect import DetectionError
from odinlib._versions import release_by_id, save_firmware


def test_info_lists_every_release(capsys):
    assert cli.main(["info"]) == 0
    text = capsys.readouterr().out
    assert "0.10.5" in text and "0.14.5" in text
    assert "not known yet" in text


def test_info_shows_the_selected_sdk(capsys):
    save_firmware("0.12.0")
    cli.main(["info"])
    assert "0.12.0" in capsys.readouterr().out


def test_detect_reports_and_saves(monkeypatch, capsys):
    seen = {}

    def fake(timeout, save):
        seen.update(timeout=timeout, save=save)
        versions = {k: (0, 1, 2) for k in ("kernel", "mcu", "soc", "daemon", "slam")}
        return Detection("0.12.0", release_by_id("0.12.0"), versions, "SN", "odin1", "0.14.5")

    monkeypatch.setattr(cli, "detect", fake)
    assert cli.main(["detect", "--timeout", "3"]) == 0
    assert seen == {"timeout": 3.0, "save": True}
    assert "Odin SDK to use: 0.12.0" in capsys.readouterr().out
    cli.main(["detect", "--no-save"])
    assert seen["save"] is False


def test_detect_failure_is_an_error_message(monkeypatch, capsys):
    def fail(timeout, save):
        raise DetectionError("No Odin found.", "attach")

    monkeypatch.setattr(cli, "detect", fail)
    assert cli.main(["detect"]) == 1
    assert "No Odin found" in capsys.readouterr().err


def test_version_flag():
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0
