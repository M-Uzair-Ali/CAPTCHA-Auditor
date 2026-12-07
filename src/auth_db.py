"""Database persistence + authentication for the Streamlit app.

Uses PostgreSQL (e.g. Supabase) when DATABASE_URL is set in Streamlit secrets or
the environment, so accounts and history survive app reboots. Falls back to a
local SQLite file when it isn't set (handy for running on your own computer).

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
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (Column, Float, ForeignKey, Integer, LargeBinary, MetaData,
                        Table, Text, create_engine, event, insert, select, text)
from sqlalchemy.exc import IntegrityError

DB_PATH = Path(os.environ.get("CAPTCHA_AUDITOR_DB",
                              Path(__file__).resolve().parent.parent / "app" / "app.db"))
ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", Text, nullable=False, unique=True),
    Column("salt", LargeBinary, nullable=False),
    Column("pw_hash", LargeBinary, nullable=False),
    Column("created_at", Text, nullable=False),
)

audits = Table(
    "audits", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", Text, nullable=False),
    Column("source", Text, nullable=False),        # generated | uploaded
    Column("level_est", Integer),                  # chosen level or nearest level
    Column("n_images", Integer, nullable=False),
    Column("string_acc", Float),                   # NULL when no ground truth supplied
    Column("char_acc", Float),
    Column("strength", Float, nullable=False),
    Column("ci_low", Float),
    Column("ci_high", Float),
    Column("best_solver", Text),
    Column("measured", Integer, nullable=False),   # 1 = measured, 0 = estimated
    Column("details", Text),                       # JSON: factors, descriptors, notes
)

bot_runs = Table(
    "bot_runs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("threshold", Float, nullable=False),
    Column("n_sessions", Integer, nullable=False),
    Column("mean_prob", Float, nullable=False),
    Column("share_flagged", Float, nullable=False),
    Column("probs", Text, nullable=False),         # JSON list (<= 5000 values, 3 decimals)
)

_engine = None


def _db_url():
    url = os.environ.get("DATABASE_URL")
    if not url:
        try:
            import streamlit as st
            url = st.secrets.get("DATABASE_URL")
        except Exception:                          # no secrets file when run locally
            url = None
    if url:
        if url.startswith("postgres://"):          # SQLAlchemy needs "postgresql://"
            url = "postgresql://" + url[len("postgres://"):]
        return url
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DB_PATH}"


def _get_engine():
    global _engine
    if _engine is None:
        url = _db_url()
        if url.startswith("sqlite"):
            _engine = create_engine(url)

            @event.listens_for(_engine, "connect")
            def _fk_on(dbapi_conn, _):
                dbapi_conn.execute("PRAGMA foreign_keys = ON")
        else:
            # Small pool: the free Supabase session pooler allows few connections.
            # connect_timeout: fail with a clear error after 10 s instead of hanging forever.
            _engine = create_engine(url, pool_pre_ping=True, pool_size=2,
                                    max_overflow=2, pool_recycle=300,
                                    connect_args={"connect_timeout": 10})
    return _engine


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def init_db():
    engine = _get_engine()
    metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        # Blocks Supabase's public REST API from reading these tables.
        # The app connects as the table owner, so it is unaffected.
        with engine.begin() as c:
            for t in ("users", "audits", "bot_runs"):
                c.execute(text(f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY"))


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
        with _get_engine().begin() as c:
            c.execute(insert(users).values(username=username, salt=salt,
                                           pw_hash=_hash(password, salt), created_at=_now()))
    except IntegrityError:
        return False, "That username is already taken."
    return True, "Account created. You can now log in."


def verify_user(username: str, password: str):
    """Return the user's id if the credentials are valid, else None."""
    with _get_engine().connect() as c:
        row = c.execute(select(users.c.id, users.c.salt, users.c.pw_hash)
                        .where(users.c.username == username.strip())).mappings().first()
    if row is None:
        _hash(password, b"\x00" * 16)          # keep timing similar for unknown users
        return None
    salt, stored = bytes(row["salt"]), bytes(row["pw_hash"])
    return row["id"] if hmac.compare_digest(_hash(password, salt), stored) else None


# ---- audits -----------------------------------------------------------------
def save_audit(user_id, source, level_est, n_images, string_acc, char_acc, strength,
               ci_low, ci_high, best_solver, measured, details):
    with _get_engine().begin() as c:
        c.execute(insert(audits).values(
            user_id=user_id, created_at=_now(), source=source, level_est=level_est,
            n_images=n_images, string_acc=string_acc, char_acc=char_acc, strength=strength,
            ci_low=ci_low, ci_high=ci_high, best_solver=best_solver, measured=int(measured),
            details=json.dumps(details, default=str)))


def latest_audit(user_id):
    with _get_engine().connect() as c:
        row = c.execute(select(audits).where(audits.c.user_id == user_id)
                        .order_by(audits.c.id.desc()).limit(1)).mappings().first()
    if row is None:
        return None
    d = dict(row)
    d["details"] = json.loads(d["details"] or "{}")
    return d


def audit_history(user_id, limit=20):
    cols = [audits.c.created_at, audits.c.source, audits.c.level_est, audits.c.n_images,
            audits.c.string_acc, audits.c.strength, audits.c.best_solver, audits.c.measured]
    with _get_engine().connect() as c:
        rows = c.execute(select(*cols).where(audits.c.user_id == user_id)
                         .order_by(audits.c.id.desc()).limit(limit)).mappings().all()
    return [dict(r) for r in rows]


# ---- bot runs ----------------------------------------------------------------
def save_bot_run(user_id, model, threshold, probs):
    probs = [round(float(p), 3) for p in probs]
    n = len(probs)
    stored = probs if n <= 5000 else probs[:: max(1, n // 5000)][:5000]
    with _get_engine().begin() as c:
        c.execute(insert(bot_runs).values(
            user_id=user_id, created_at=_now(), model=model, threshold=float(threshold),
            n_sessions=n, mean_prob=sum(probs) / max(n, 1),
            share_flagged=sum(p >= threshold for p in probs) / max(n, 1),
            probs=json.dumps(stored)))


def latest_bot_run(user_id):
    with _get_engine().connect() as c:
        row = c.execute(select(bot_runs).where(bot_runs.c.user_id == user_id)
                        .order_by(bot_runs.c.id.desc()).limit(1)).mappings().first()
    if row is None:
        return None
    d = dict(row)
    d["probs"] = json.loads(d["probs"])
    return d


def bot_history(user_id, limit=20):
    cols = [bot_runs.c.created_at, bot_runs.c.model, bot_runs.c.threshold,
            bot_runs.c.n_sessions, bot_runs.c.mean_prob, bot_runs.c.share_flagged]
    with _get_engine().connect() as c:
        rows = c.execute(select(*cols).where(bot_runs.c.user_id == user_id)
                         .order_by(bot_runs.c.id.desc()).limit(limit)).mappings().all()
    return [dict(r) for r in rows]