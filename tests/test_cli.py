import json
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

import haxdetector.cli as cli
import pytest
from haxdetector.cli import (
    _default_motion_dir,
    build_parser,
    configure_logging,
    load_config,
)


def test_config_loads_input_directory_metadata(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {
                        "dir": "/inputs/Source One",
                        "webhook": "https://example.test/source-one",
                        "motion_threshold": 0.012,
                        "object_classes": ["person", "car"],
                        "ignored_motion_types": ["lighting_shadow"],
                    },
                    {
                        "dir": "/inputs/Source Two",
                        "object_confidence_threshold": 0.87,
                    },
                ],
                "max_workers": 2,
                "include_snapshot": False,
                "motion_threshold": 0.01,
                "object_confidence_threshold": 0.9,
                "default_webhook_url": "https://example.test/default",
                "discord_user_id": "123456789012345678",
                "vlm": {"ignored_motion_types": ["foliage_wind"]},
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["input_dirs"][0] == {
        "dir": "/inputs/Source One",
        "webhook": "https://example.test/source-one",
        "motion_threshold": 0.012,
        "object_classes": ["person", "car"],
        "ignored_motion_types": ["lighting_shadow"],
    }
    assert config["input_dirs"][1] == {
        "dir": "/inputs/Source Two",
        "object_confidence_threshold": 0.87,
    }
    assert config["max_workers"] == 2
    assert not config["include_snapshot"]
    assert config["motion_threshold"] == 0.01
    assert config["object_confidence_threshold"] == 0.9
    assert config["default_webhook_url"] == "https://example.test/default"
    assert config["discord_user_id"] == "123456789012345678"
    assert config["vlm"]["ignored_motion_types"] == ["foliage_wind"]


def test_example_config_is_valid():
    config_path = Path(__file__).resolve().parents[1] / "config.example.json"

    config = load_config(config_path)

    assert config["input_dirs"]


def test_config_validates_include_zones_and_motion_overlap(tmp_path):
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {
                        "dir": "/inputs/Garage",
                        "include_zones": [[[0.1, 0.4], [0.8, 0.5], [0.9, 1.0]]],
                        "min_object_motion_overlap": 0.08,
                    }
                ],
                "detector": {
                    "include_zones": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
                    "min_object_motion_overlap": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(valid_path)
    assert loaded["input_dirs"][0]["min_object_motion_overlap"] == 0.08

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {
                        "dir": "/inputs/Garage",
                        "include_zones": [[[0.1, 0.2], [0.3, 0.4]]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 3 normalized"):
        load_config(bad_path)

    bad_overlap = tmp_path / "bad_overlap.json"
    bad_overlap.write_text(
        json.dumps({"detector": {"min_object_motion_overlap": 1.5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="min_object_motion_overlap must be between"):
        load_config(bad_overlap)


def test_config_validates_allowed_motion_types_and_event_gap(tmp_path):
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {
                        "dir": "/inputs/Entrance",
                        "allowed_motion_types": ["person", "vehicle"],
                        "event_gap_seconds": 10.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(valid_path)
    assert loaded["input_dirs"][0]["allowed_motion_types"] == ["person", "vehicle"]
    assert loaded["input_dirs"][0]["event_gap_seconds"] == 10.0

    bad_types = tmp_path / "bad_types.json"
    bad_types.write_text(
        json.dumps(
            {"input_dirs": [{"dir": "/inputs/Entrance", "allowed_motion_types": ["ufo"]}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown motion type"):
        load_config(bad_types)

    bad_gap = tmp_path / "bad_gap.json"
    bad_gap.write_text(
        json.dumps(
            {"input_dirs": [{"dir": "/inputs/Entrance", "event_gap_seconds": -1}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot be negative"):
        load_config(bad_gap)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("motion_threshold", True, "motion_threshold must be a number"),
        ("motion_threshold", 0, "motion_threshold must be greater than 0"),
        ("motion_threshold", 1.1, "motion_threshold must be greater than 0"),
        (
            "object_confidence_threshold",
            "0.9",
            "object_confidence_threshold must be a number",
        ),
        (
            "object_confidence_threshold",
            1.0,
            "object_confidence_threshold must be greater than 0",
        ),
    ],
)
def test_config_rejects_invalid_detection_thresholds(
    tmp_path, key, value, message
):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({key: value}), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(config_path)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"input_dirs": ["/inputs/source"]}, "input objects"),
        ({"input_dirs": [{"webhook": "https://example.test/hook"}]}, ".dir"),
        (
            {"input_dirs": [{"dir": "/inputs/source", "other": 1}]},
            "unsupported setting",
        ),
        (
            {"input_dirs": [{"dir": "/inputs/source", "motion_threshold": 0}]},
            "motion_threshold must be greater than 0",
        ),
        (
            {
                "input_dirs": [
                    {"dir": "/inputs/source", "object_confidence_threshold": 1}
                ]
            },
            "object_confidence_threshold must be greater than 0",
        ),
        (
            {"input_dirs": [{"dir": "/inputs/source", "object_classes": []}]},
            "object_classes must be a non-empty list",
        ),
        (
            {
                "input_dirs": [
                    {"dir": "/inputs/source", "object_classes": ["person", "alien"]}
                ]
            },
            "contains unknown COCO class",
        ),
        (
            {
                "input_dirs": [
                    {"dir": "/inputs/source", "ignored_motion_types": "foliage_wind"}
                ]
            },
            "ignored_motion_types must be a list",
        ),
        (
            {
                "input_dirs": [
                    {"dir": "/inputs/source", "ignored_motion_types": ["alien"]}
                ]
            },
            "contains unknown motion type",
        ),
        (
            {"vlm": {"ignored_motion_types": "foliage_wind"}},
            "vlm.ignored_motion_types must be a list",
        ),
        (
            {"vlm": {"ignored_motion_types": ["alien"]}},
            "vlm.ignored_motion_types contains unknown motion type",
        ),
        ({"discord_user_id": "not-a-number"}, "discord_user_id must be"),
        ({"discord_user_id": True}, "discord_user_id must be"),
    ],
)
def test_config_rejects_invalid_input_settings_and_user_ids(
    tmp_path, config, message
):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(config_path)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_config_rejects_invalid_worker_counts(tmp_path, value):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"max_workers": value}), encoding="utf-8")

    with pytest.raises(ValueError, match="max_workers must be a positive integer"):
        load_config(config_path)


@pytest.mark.parametrize("value", [0, 1, "true", []])
def test_config_rejects_non_boolean_snapshot_setting(tmp_path, value):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"include_snapshot": value}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="include_snapshot must be a boolean"):
        load_config(config_path)


def test_cli_input_dir_flags_build_an_override_list():
    parser = build_parser()

    defaults = parser.parse_args([])
    overrides = parser.parse_args(
        [
            "--input-dir",
            "/cli/Source One",
            "--input-dir",
            "/cli/Source Two",
            "--motion-dir",
            "/cli/Motion",
            "--max-workers",
            "3",
            "--include-snapshot",
        ]
    )
    disable_snapshot = parser.parse_args(["--no-include-snapshot"])

    assert defaults.input_dirs is None
    assert defaults.motion_dir is None
    assert defaults.max_workers is None
    assert defaults.include_snapshot is None
    assert overrides.input_dirs == [Path("/cli/Source One"), Path("/cli/Source Two")]
    assert overrides.motion_dir == Path("/cli/Motion")
    assert overrides.max_workers == 3
    assert overrides.include_snapshot
    assert disable_snapshot.include_snapshot is False


def test_default_motion_dir_uses_shared_parent():
    parent = Path("/recordings")

    assert _default_motion_dir(
        (parent / "Source One", parent / "Source Two")
    ) == parent / "Motion"


def test_main_loads_json_directories_and_derives_motion_root(tmp_path, monkeypatch):
    source_one = tmp_path / "Source One"
    source_two = tmp_path / "Source Two"
    source_one.mkdir()
    source_two.mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {
                        "dir": "Source One",
                        "webhook": "https://example.test/source-one",
                        "motion_threshold": 0.04,
                        "object_confidence_threshold": 0.99,
                        "object_classes": ["person", "car"],
                        "ignored_motion_types": ["lighting_shadow"],
                    },
                    {"dir": "Source Two"},
                ],
                "motion_threshold": 0.012,
                "object_confidence_threshold": 0.87,
                "default_webhook_url": "https://example.test/default",
                "discord_user_id": "123456789012345678",
                "vlm": {"ignored_motion_types": ["foliage_wind"]},
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class FakeState:
        def __init__(self, path):
            captured["state_db"] = path

        def close(self):
            pass

    class FakeWatcher:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["max_workers"] = kwargs["max_workers"]
            captured["include_snapshot"] = kwargs["include_snapshot"]
            captured["detector_config"] = args[3]
            captured["discord_user_id"] = kwargs["discord_user_id"]
            captured["vlm_config"] = kwargs["vlm_config"]

        def scan_once(self, force_ready):
            captured["force_ready"] = force_ready

    monkeypatch.setattr(cli, "StateStore", FakeState)
    monkeypatch.setattr(cli, "DirectoryWatcher", FakeWatcher)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: None)

    assert cli.main(["--config", str(config_path), "--motion-only", "--once"]) == 0
    assert captured["state_db"] == tmp_path / ".haxdetector" / "state.sqlite3"
    assert tuple(item.path for item in captured["args"][0]) == (
        source_one,
        source_two,
    )
    assert captured["args"][0][0].webhook_url == "https://example.test/source-one"
    assert captured["args"][0][0].motion_threshold == 0.04
    assert captured["args"][0][0].object_confidence_threshold == 0.99
    assert captured["args"][0][0].object_classes == ("person", "car")
    assert captured["args"][0][0].ignored_motion_types == ("lighting_shadow",)
    assert captured["args"][1] == tmp_path / "Motion"
    assert captured["max_workers"] is None
    assert captured["include_snapshot"]
    assert captured["detector_config"].motion_threshold == 0.012
    assert captured["discord_user_id"] == "123456789012345678"
    assert captured["vlm_config"].ignored_motion_types == ("foliage_wind",)
    assert captured["force_ready"]

    assert cli.main(
        [
            "--config",
            str(config_path),
            "--motion-threshold",
            "0.02",
            "--object-confidence-threshold",
            "0.95",
            "--motion-only",
            "--once",
        ]
    ) == 0
    assert captured["args"][0][0].motion_threshold is None
    assert captured["args"][0][0].object_confidence_threshold is None
    assert captured["detector_config"].motion_threshold == 0.02

    cli_input = tmp_path / "CLI Input"
    cli_motion = tmp_path / "Custom Motion"
    assert cli.main(
        [
            "--config",
            str(config_path),
            "--input-dir",
            str(cli_input),
            "--motion-dir",
            str(cli_motion),
            "--max-workers",
            "4",
            "--include-snapshot",
            "--motion-threshold",
            "0.02",
            "--object-confidence-threshold",
            "0.95",
            "--motion-only",
            "--once",
        ]
    ) == 0
    assert tuple(item.path for item in captured["args"][0]) == (cli_input,)
    assert captured["args"][0][0].webhook_url is None
    assert captured["args"][1] == cli_motion
    assert captured["max_workers"] == 4
    assert captured["include_snapshot"]


def test_main_uses_legacy_motion_webhook_as_shared_default(tmp_path, monkeypatch):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": [{"dir": "Input"}],
                "motion_webhook_url": "https://example.test/legacy-motion",
                "no_motion_webhook_url": "https://example.test/legacy-no-motion",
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
            captured["default_webhook_url"] = args[4]

        def scan_once(self, force_ready):
            pass

    monkeypatch.setattr(cli, "StateStore", FakeState)
    monkeypatch.setattr(cli, "DirectoryWatcher", FakeWatcher)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: None)

    assert cli.main(["--config", str(config_path), "--motion-only", "--once"]) == 0
    assert captured["default_webhook_url"] == "https://example.test/legacy-motion"


def test_main_allows_per_input_webhooks_without_a_default(tmp_path, monkeypatch):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": [
                    {"dir": "Input", "webhook": "https://example.test/input"}
                ]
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
            captured["inputs"] = args[0]
            captured["default_webhook_url"] = args[4]

        def scan_once(self, force_ready):
            pass

    monkeypatch.setattr(cli, "StateStore", FakeState)
    monkeypatch.setattr(cli, "DirectoryWatcher", FakeWatcher)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: None)

    assert cli.main(["--config", str(config_path), "--motion-only", "--once"]) == 0
    assert captured["inputs"][0].webhook_url == "https://example.test/input"
    assert captured["default_webhook_url"] == ""


def test_detection_thresholds_load_from_json_and_cli_overrides_them(
    tmp_path, monkeypatch
):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"test model")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "input_dirs": [{"dir": "Input"}],
                "model_path": "model.onnx",
                "motion_threshold": 0.012,
                "object_confidence_threshold": 0.87,
                "default_webhook_url": "https://example.test/default",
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

    class FakeDetector:
        def __init__(self, _model_path, confidence_threshold, _nms_threshold):
            captured["object_confidence_threshold"] = confidence_threshold

    class FakeWatcher:
        def __init__(self, *args, **kwargs):
            captured["detector_config"] = args[3]

        def scan_once(self, force_ready):
            pass

    monkeypatch.setattr(cli, "StateStore", FakeState)
    monkeypatch.setattr(cli, "load_object_detector", FakeDetector)
    monkeypatch.setattr(cli, "DirectoryWatcher", FakeWatcher)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: None)

    assert cli.main(["--config", str(config_path), "--once"]) == 0
    assert captured["detector_config"].motion_threshold == 0.012
    assert captured["object_confidence_threshold"] == 0.87

    assert cli.main(
        [
            "--config",
            str(config_path),
            "--motion-threshold",
            "0.02",
            "--object-confidence-threshold",
            "0.95",
            "--once",
        ]
    ) == 0
    assert captured["detector_config"].motion_threshold == 0.02
    assert captured["object_confidence_threshold"] == 0.95

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    del config_data["motion_threshold"]
    del config_data["object_confidence_threshold"]
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    assert cli.main(["--config", str(config_path), "--once"]) == 0
    assert captured["detector_config"].motion_threshold == 0.003
    assert captured["object_confidence_threshold"] == 0.45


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
