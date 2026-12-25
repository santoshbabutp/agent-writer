"""SQLite database layer for storing recognized text history and saved drawings."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DATABASE_PATH


class HistoryDB:
    """Thread-safe SQLite manager for Agent Writer history."""

    def __init__(self, db_path: Path | str = DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS text_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text_content TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'air_write',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recognition_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    predicted_char TEXT NOT NULL,
                    corrected_char TEXT,
                    confidence REAL NOT NULL,
                    image_filename TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_session(self, text_content: str, mode: str = "air_write") -> dict[str, Any]:
        """Save a recognized text session to SQLite."""
        cleaned = (text_content or "").strip()
        if not cleaned:
            raise ValueError("Cannot save empty text content.")
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO text_sessions (text_content, char_count, mode, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cleaned, len(cleaned), mode, created_at),
            )
            conn.commit()
            session_id = cursor.lastrowid
        return {
            "id": session_id,
            "text_content": cleaned,
            "char_count": len(cleaned),
            "mode": mode,
            "created_at": created_at,
        }

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent saved text sessions."""
        safe_limit = max(1, min(int(limit), 100))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, text_content, char_count, mode, created_at
                FROM text_sessions
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, session_id: int) -> bool:
        """Delete a single history session by ID."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM text_sessions WHERE id = ?", (int(session_id),)
            )
            conn.commit()
            return cursor.rowcount > 0

    def log_prediction(
        self,
        predicted_char: str,
        confidence: float,
        corrected_char: str | None = None,
        image_filename: str | None = None,
    ) -> int:
        """Record a character recognition prediction (and optional correction)."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO recognition_log
                    (predicted_char, corrected_char, confidence, image_filename, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(predicted_char)[:4],
                    str(corrected_char)[:4] if corrected_char else None,
                    float(confidence),
                    image_filename,
                    created_at,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_correction(self, log_id: int, corrected_char: str) -> bool:
        """Update the user-corrected character for an existing prediction record."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE recognition_log SET corrected_char = ? WHERE id = ?",
                (str(corrected_char)[:4], int(log_id)),
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_stats(self) -> dict[str, Any]:
        """Return lightweight summary metrics for the dashboard."""
        with self._lock, self._connect() as conn:
            sessions_count = conn.execute(
                "SELECT COUNT(*) FROM text_sessions"
            ).fetchone()[0]
            predictions_row = conn.execute(
                "SELECT COUNT(*), AVG(confidence) FROM recognition_log"
            ).fetchone()
        return {
            "saved_sessions": int(sessions_count),
            "total_predictions": int(predictions_row[0] or 0),
            "avg_confidence": round(float(predictions_row[1] or 0.0), 4),
        }

