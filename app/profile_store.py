import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "database" / "eliandance_ai.sqlite3"
DEFAULT_PROFILE_SETTINGS = {
    "face_tracking": True,
    "preserve_full_body": True,
    "smoothing_window_seconds": 0.35,
    "smoothing_sigma_seconds": 0.2,
}


class LastProfileError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                google_sub TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                display_name TEXT NOT NULL,
                picture_url TEXT
            );
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                google_sub TEXT NOT NULL REFERENCES users(google_sub)
                    ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS editing_profiles (
                id TEXT PRIMARY KEY,
                google_sub TEXT NOT NULL REFERENCES users(google_sub)
                    ON DELETE CASCADE,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS editing_profiles_owner
                ON editing_profiles(google_sub);
            CREATE TABLE IF NOT EXISTS user_preferences (
                google_sub TEXT PRIMARY KEY REFERENCES users(google_sub)
                    ON DELETE CASCADE,
                active_profile_id TEXT REFERENCES editing_profiles(id)
                    ON DELETE SET NULL
            );
            """
        )


def save_google_user(
    google_sub: str,
    email: str,
    display_name: str,
    picture_url: str | None,
) -> None:
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO users (google_sub, email, display_name, picture_url)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(google_sub) DO UPDATE SET
                email = excluded.email,
                display_name = excluded.display_name,
                picture_url = excluded.picture_url
            """,
            (google_sub, email, display_name, picture_url),
        )


def create_session(
    token_hash: str,
    google_sub: str,
    expires_at: str,
) -> None:
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO auth_sessions (token_hash, google_sub, expires_at)
            VALUES (?, ?, ?)
            """,
            (token_hash, google_sub, expires_at),
        )


def get_user_for_session(token_hash: str, now: str) -> dict[str, str] | None:
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT users.google_sub, users.email, users.display_name, users.picture_url
            FROM auth_sessions
            JOIN users ON users.google_sub = auth_sessions.google_sub
            WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?
            """,
            (token_hash, now),
        ).fetchone()
    return dict(row) if row is not None else None


def revoke_session(token_hash: str) -> None:
    with _connection() as connection:
        connection.execute(
            "DELETE FROM auth_sessions WHERE token_hash = ?",
            (token_hash,),
        )


def ensure_default_profile(google_sub: str) -> None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT id FROM editing_profiles WHERE google_sub = ? LIMIT 1",
            (google_sub,),
        ).fetchone()
        if row is not None:
            preference = connection.execute(
                "SELECT active_profile_id FROM user_preferences WHERE google_sub = ?",
                (google_sub,),
            ).fetchone()
            if preference is None or preference["active_profile_id"] is None:
                connection.execute(
                    """
                    INSERT INTO user_preferences (google_sub, active_profile_id)
                    VALUES (?, ?)
                    ON CONFLICT(google_sub) DO UPDATE SET
                        active_profile_id = excluded.active_profile_id
                    """,
                    (google_sub, row["id"]),
                )
            return

        profile_id = uuid4().hex
        now = _now()
        connection.execute(
            """
            INSERT INTO editing_profiles (
                id, google_sub, name, description, settings_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile_id,
                google_sub,
                "Seguimiento de rostro suave",
                "Sigue el rostro con movimiento fluido y conserva el cuerpo entero.",
                json.dumps(DEFAULT_PROFILE_SETTINGS),
                now,
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO user_preferences (google_sub, active_profile_id)
            VALUES (?, ?)
            ON CONFLICT(google_sub) DO UPDATE SET
                active_profile_id = excluded.active_profile_id
            """,
            (google_sub, profile_id),
        )


def _profile_from_row(row: sqlite3.Row, active_profile_id: str | None) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "settings": json.loads(row["settings_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "is_active": row["id"] == active_profile_id,
    }


def list_profiles(google_sub: str) -> dict[str, Any]:
    ensure_default_profile(google_sub)
    with _connection() as connection:
        active = connection.execute(
            "SELECT active_profile_id FROM user_preferences WHERE google_sub = ?",
            (google_sub,),
        ).fetchone()
        rows = connection.execute(
            """
            SELECT id, name, description, settings_json, created_at, updated_at
            FROM editing_profiles
            WHERE google_sub = ?
            ORDER BY created_at, id
            """,
            (google_sub,),
        ).fetchall()
    active_profile_id = active["active_profile_id"] if active is not None else None
    return {
        "active_profile_id": active_profile_id,
        "profiles": [
            _profile_from_row(row, active_profile_id)
            for row in rows
        ],
    }


def get_active_profile(google_sub: str) -> dict[str, Any]:
    result = list_profiles(google_sub)
    return next(
        profile
        for profile in result["profiles"]
        if profile["id"] == result["active_profile_id"]
    )


def create_profile(
    google_sub: str,
    name: str,
    description: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    profile_id = uuid4().hex
    now = _now()
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO editing_profiles (
                id, google_sub, name, description, settings_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile_id,
                google_sub,
                name,
                description,
                json.dumps(settings),
                now,
                now,
            ),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO user_preferences (google_sub, active_profile_id)
            VALUES (?, ?)
            """,
            (google_sub, profile_id),
        )
        row = connection.execute(
            """
            SELECT id, name, description, settings_json, created_at, updated_at
            FROM editing_profiles WHERE id = ? AND google_sub = ?
            """,
            (profile_id, google_sub),
        ).fetchone()
        active = connection.execute(
            "SELECT active_profile_id FROM user_preferences WHERE google_sub = ?",
            (google_sub,),
        ).fetchone()
    return _profile_from_row(row, active["active_profile_id"])


def update_profile(
    google_sub: str,
    profile_id: str,
    name: str,
    description: str,
    settings: dict[str, Any],
) -> dict[str, Any] | None:
    with _connection() as connection:
        result = connection.execute(
            """
            UPDATE editing_profiles
            SET name = ?, description = ?, settings_json = ?, updated_at = ?
            WHERE id = ? AND google_sub = ?
            """,
            (
                name,
                description,
                json.dumps(settings),
                _now(),
                profile_id,
                google_sub,
            ),
        )
        if result.rowcount == 0:
            return None
        row = connection.execute(
            """
            SELECT id, name, description, settings_json, created_at, updated_at
            FROM editing_profiles WHERE id = ? AND google_sub = ?
            """,
            (profile_id, google_sub),
        ).fetchone()
        active = connection.execute(
            "SELECT active_profile_id FROM user_preferences WHERE google_sub = ?",
            (google_sub,),
        ).fetchone()
    return _profile_from_row(row, active["active_profile_id"])


def activate_profile(google_sub: str, profile_id: str) -> bool:
    with _connection() as connection:
        exists = connection.execute(
            "SELECT 1 FROM editing_profiles WHERE id = ? AND google_sub = ?",
            (profile_id, google_sub),
        ).fetchone()
        if exists is None:
            return False
        connection.execute(
            """
            INSERT INTO user_preferences (google_sub, active_profile_id)
            VALUES (?, ?)
            ON CONFLICT(google_sub) DO UPDATE SET
                active_profile_id = excluded.active_profile_id
            """,
            (google_sub, profile_id),
        )
    return True


def delete_profile(google_sub: str, profile_id: str) -> bool:
    with _connection() as connection:
        exists = connection.execute(
            "SELECT 1 FROM editing_profiles WHERE id = ? AND google_sub = ?",
            (profile_id, google_sub),
        ).fetchone()
        if exists is None:
            return False
        count = connection.execute(
            "SELECT COUNT(*) FROM editing_profiles WHERE google_sub = ?",
            (google_sub,),
        ).fetchone()[0]
        if count <= 1:
            raise LastProfileError("No se puede borrar el único perfil.")

        connection.execute(
            "DELETE FROM editing_profiles WHERE id = ? AND google_sub = ?",
            (profile_id, google_sub),
        )
        remaining = connection.execute(
            """
            SELECT id FROM editing_profiles
            WHERE google_sub = ? ORDER BY created_at, id LIMIT 1
            """,
            (google_sub,),
        ).fetchone()
        connection.execute(
            """
            UPDATE user_preferences SET active_profile_id = ?
            WHERE google_sub = ? AND active_profile_id = ?
            """,
            (remaining["id"], google_sub, profile_id),
        )
    return True
