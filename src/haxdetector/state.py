import sqlite3
import time
from pathlib import Path


class StateStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inputs (
                source_path TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                retry_after REAL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (source_path, fingerprint)
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def fingerprint(path: Path) -> str:
        stat = path.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def is_complete(self, path: Path, fingerprint: str) -> bool:
        row = self.connection.execute(
            "SELECT status FROM inputs WHERE source_path = ? AND fingerprint = ?",
            (str(path.resolve()), fingerprint),
        ).fetchone()
        return row is not None and row[0] in {"complete", "skipped"}

    def should_retry(self, path: Path, fingerprint: str, now: float | None = None) -> bool:
        row = self.connection.execute(
            "SELECT status, retry_after FROM inputs WHERE source_path = ? AND fingerprint = ?",
            (str(path.resolve()), fingerprint),
        ).fetchone()
        if row is None or row[0] != "failed":
            return True
        return row[1] is None or row[1] <= (time.time() if now is None else now)

    def mark_processing(self, path: Path, fingerprint: str) -> None:
        self.connection.execute(
            """
            INSERT INTO inputs (
                source_path, fingerprint, status, attempts, retry_after, updated_at
            )
            VALUES (?, ?, 'processing', 1, NULL, ?)
            ON CONFLICT (source_path, fingerprint) DO UPDATE SET
                status = 'processing',
                attempts = attempts + 1,
                error = NULL,
                retry_after = NULL,
                updated_at = excluded.updated_at
            """,
            (str(path.resolve()), fingerprint, time.time()),
        )
        self.connection.commit()

    def mark_complete(self, path: Path, fingerprint: str) -> None:
        self.connection.execute(
            """
            UPDATE inputs SET status = 'complete', error = NULL, updated_at = ?
            WHERE source_path = ? AND fingerprint = ?
            """,
            (time.time(), str(path.resolve()), fingerprint),
        )
        self.connection.commit()

    def mark_skipped(self, path: Path, fingerprint: str, reason: str) -> None:
        self.connection.execute(
            """
            UPDATE inputs SET status = 'skipped', error = ?, retry_after = NULL, updated_at = ?
            WHERE source_path = ? AND fingerprint = ?
            """,
            (reason[:2000], time.time(), str(path.resolve()), fingerprint),
        )
        self.connection.commit()

    def mark_failed(self, path: Path, fingerprint: str, error: str) -> None:
        row = self.connection.execute(
            "SELECT attempts FROM inputs WHERE source_path = ? AND fingerprint = ?",
            (str(path.resolve()), fingerprint),
        ).fetchone()
        if row is None:
            return
        retry_delay = min(60.0 * 2 ** max(0, row[0] - 1), 3600.0)
        self.connection.execute(
            """
            UPDATE inputs SET status = 'failed', error = ?, retry_after = ?, updated_at = ?
            WHERE source_path = ? AND fingerprint = ?
            """,
            (
                error[:2000],
                time.time() + retry_delay,
                time.time(),
                str(path.resolve()),
                fingerprint,
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

