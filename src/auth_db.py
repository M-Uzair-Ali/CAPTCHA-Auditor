"""SQLite persistence + authentication for the Streamlit app.

Passwords: PBKDF2-HMAC-SHA256, 200,000 iterations, 16-byte random salt per user
(Python standard library only). Plain passwords are never stored or logged.
Every query that returns results is filtered by user_id, so users only ever see
their own audits and bot-detection runs.
"""
import hashlib
import hmac
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.environ.get("CAPTCHA_AUDITOR_DB",
                              Path(__file__).resolve().parent.parent / "app" / "app.db"))
ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    salt BLOB NOT NULL,
    pw_hash BLOB NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,            -- generated | uploaded
    level_est INTEGER,               -- chosen level (generated) or nearest level (uploaded)
    n_images INTEGER NOT NULL,
    string_acc REAL, char_acc REAL,  -- NULL when no ground-truth text was supplied
    strength REAL NOT NULL, ci_low REAL, ci_high REAL,
    best_solver TEXT,
    measured INTEGER NOT NULL,       -- 1 = measured on labelled samples, 0 = estimated
    details TEXT);                   -- JSON: factors, descriptors, notes
CREATE TABLE IF NOT EXISTS bot_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    model TEXT NOT NULL, threshold REAL NOT NULL,
    n_sessions INTEGER NOT NULL, mean_prob REAL NOT NULL, share_flagged REAL NOT NULL,
    probs TEXT NOT NULL);            -- JSON list (<= 5000 values, 3 decimals)
"""


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def init_db():
    with _conn() as c:
        c.executescript(SCHEMA)


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def create_user(username: str, password: str):
    """Return (ok, message)."""
    username = username.strip()
    if not USERNAME_RE.match(username):
        return False, "Username must be 3-32 characters: letters, digits, '_', '.', '-'."
    if len(password) < MIN_PASSWORD:
        return False, f"Password must be at least {MIN_PASSWORD} characters."
    salt = os.urandom(16)
    try:
        with _conn() as c:
            c.execute("INSERT INTO users (username, salt, pw_hash, created_at) VALUES (?,?,?,?)",
                      (username, salt, _hash(password, salt), _now()))
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    return True, "Account created. You can now log in."


def verify_user(username: str, password: str):
    """Return the user's id if the credentials are valid, else None."""
    with _conn() as c:
        row = c.execute("SELECT id, salt, pw_hash FROM users WHERE username = ?",
                        (username.strip(),)).fetchone()
    if row is None:
        _hash(password, b"\x00" * 16)          # keep timing similar for unknown users
        return None
    return row["id"] if hmac.compare_digest(_hash(password, row["salt"]), row["pw_hash"]) else None


# ---- audits -----------------------------------------------------------------
def save_audit(user_id, source, level_est, n_images, string_acc, char_acc, strength,
               ci_low, ci_high, best_solver, measured, details):
    with _conn() as c:
        c.execute("""INSERT INTO audits (user_id, created_at, source, level_est, n_images,
                     string_acc, char_acc, strength, ci_low, ci_high, best_solver, measured, details)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (user_id, _now(), source, level_est, n_images, string_acc, char_acc, strength,
                   ci_low, ci_high, best_solver, int(measured), json.dumps(details, default=str)))


def latest_audit(user_id):
    with _conn() as c:
        row = c.execute("SELECT * FROM audits WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                        (user_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["details"] = json.loads(d["details"] or "{}")
    return d


def audit_history(user_id, limit=20):
    with _conn() as c:
        rows = c.execute("""SELECT created_at, source, level_est, n_images, string_acc, strength,
                            best_solver, measured FROM audits WHERE user_id = ?
                            ORDER BY id DESC LIMIT ?""", (user_id, limit)).fetchall()
    return [dict(r) for r in rows]


# ---- bot runs ----------------------------------------------------------------
def save_bot_run(user_id, model, threshold, probs):
    probs = [round(float(p), 3) for p in probs]
    n = len(probs)
    stored = probs if n <= 5000 else probs[:: max(1, n // 5000)][:5000]
    with _conn() as c:
        c.execute("""INSERT INTO bot_runs (user_id, created_at, model, threshold, n_sessions,
                     mean_prob, share_flagged, probs) VALUES (?,?,?,?,?,?,?,?)""",
                  (user_id, _now(), model, threshold, n, sum(probs) / max(n, 1),
                   sum(p >= threshold for p in probs) / max(n, 1), json.dumps(stored)))


def latest_bot_run(user_id):
    with _conn() as c:
        row = c.execute("SELECT * FROM bot_runs WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                        (user_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["probs"] = json.loads(d["probs"])
    return d


def bot_history(user_id, limit=20):
    with _conn() as c:
        rows = c.execute("""SELECT created_at, model, threshold, n_sessions, mean_prob,
                            share_flagged FROM bot_runs WHERE user_id = ?
                            ORDER BY id DESC LIMIT ?""", (user_id, limit)).fetchall()
    return [dict(r) for r in rows]
