import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from haxdetector.cli import build_parser, configure_logging


def test_cli_directory_flags_override_environment(monkeypatch):
    monkeypatch.setenv("HAXDETECTOR_INPUT_DIR", "/env/input")
    monkeypatch.setenv("HAXDETECTOR_MOTION_DIR", "/env/motion")
    parser = build_parser()

    defaults = parser.parse_args([])
    overrides = parser.parse_args(
        ["--input-dir", "/cli/input", "--motion-dir", "/cli/motion"]
    )

    assert defaults.input_dir == Path("/env/input")
    assert defaults.motion_dir == Path("/env/motion")
    assert overrides.input_dir == Path("/cli/input")
    assert overrides.motion_dir == Path("/cli/motion")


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
