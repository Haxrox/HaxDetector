import json
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

import haxdetector.cli as cli
from haxdetector.cli import (
    _default_motion_dir,
    build_parser,
    configure_logging,
    load_config,
)


def test_config_loads_a_list_of_input_directories(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": ["/cameras/Front Door", "/cameras/Garage"],
                "motion_webhook_url": "https://example.test/motion",
                "no_motion_webhook_url": "https://example.test/no-motion",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["input_dirs"] == ["/cameras/Front Door", "/cameras/Garage"]


def test_cli_input_dir_flags_build_an_override_list():
    parser = build_parser()

    defaults = parser.parse_args([])
    overrides = parser.parse_args(
        [
            "--input-dir",
            "/cli/Front Door",
            "--input-dir",
            "/cli/Garage",
            "--motion-dir",
            "/cli/Motion",
        ]
    )

    assert defaults.input_dirs is None
    assert defaults.motion_dir is None
    assert overrides.input_dirs == [Path("/cli/Front Door"), Path("/cli/Garage")]
    assert overrides.motion_dir == Path("/cli/Motion")


def test_default_motion_dir_uses_shared_parent():
    parent = Path("/recordings/Arlo")

    assert _default_motion_dir(
        (parent / "Front Door", parent / "Garage")
    ) == parent / "Motion"


def test_main_loads_json_directories_and_derives_motion_root(tmp_path, monkeypatch):
    front_door = tmp_path / "Front Door"
    garage = tmp_path / "Garage"
    front_door.mkdir()
    garage.mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": ["Front Door", "Garage"],
                "motion_webhook_url": "https://example.test/motion",
                "no_motion_webhook_url": "https://example.test/no-motion",
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class FakeState:
        def __init__(self, _path):
            pass

        def close(self):
            pass

    class FakeWatcher:
        def __init__(self, *args, **_kwargs):
            captured["args"] = args

        def scan_once(self, force_ready):
            captured["force_ready"] = force_ready

    monkeypatch.setattr(cli, "StateStore", FakeState)
    monkeypatch.setattr(cli, "DirectoryWatcher", FakeWatcher)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: None)

    assert cli.main(["--config", str(config_path), "--motion-only", "--once"]) == 0
    assert captured["args"][0] == (front_door, garage)
    assert captured["args"][1] == tmp_path / "Motion"
    assert captured["force_ready"]

    cli_input = tmp_path / "CLI Camera"
    cli_motion = tmp_path / "Custom Motion"
    assert cli.main(
        [
            "--config",
            str(config_path),
            "--input-dir",
            str(cli_input),
            "--motion-dir",
            str(cli_motion),
            "--motion-only",
            "--once",
        ]
    ) == 0
    assert captured["args"][0] == (cli_input,)
    assert captured["args"][1] == cli_motion


def test_logging_creates_latest_symlink_and_daily_rotation(tmp_path):
    configure_logging(tmp_path, "INFO")
    root_logger = logging.getLogger()
    try:
        handler = next(
            item
            for item in root_logger.handlers
            if isinstance(item, TimedRotatingFileHandler)
        )
        assert handler.when == "MIDNIGHT"
        assert handler.backupCount == 90
        assert (tmp_path / "latest.log").is_symlink()
        assert (tmp_path / "latest.log").resolve() == tmp_path / "HaxDetector.log"

        logging.getLogger("haxdetector.test").info("rotation smoke test")
        handler.flush()
        assert "rotation smoke test" in (tmp_path / "latest.log").read_text()
    finally:
        for item in root_logger.handlers[:]:
            item.close()
        root_logger.handlers.clear()
