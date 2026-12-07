import hashlib, hmac, os
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

@st.cache_resource
def engine():
    e = create_engine(st.secrets["DATABASE_URL"], pool_pre_ping=True)
    with e.begin() as c:
        c.execute(text("""CREATE TABLE IF NOT EXISTS app_users (
            username TEXT PRIMARY KEY, salt TEXT, password_hash TEXT)"""))
        c.execute(text("ALTER TABLE app_users ENABLE ROW LEVEL SECURITY"))
    return e

def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()

def create_user(username, password):
    salt = os.urandom(16).hex()
    try:
        with engine().begin() as c:
            c.execute(text("INSERT INTO app_users VALUES (:u, :s, :h)"),
                      {"u": username, "s": salt, "h": _hash(password, salt)})
        return True
    except IntegrityError:
        return False  # username already taken

def check_user(username, password):
    with engine().connect() as c:
        row = c.execute(text("SELECT salt, password_hash FROM app_users WHERE username = :u"),
                        {"u": username}).fetchone()
    return bool(row) and hmac.compare_digest(row[1], _hash(password, row[0]))