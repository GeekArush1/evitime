"""Password hashing (PBKDF2-SHA256), user creation and role checks."""
from __future__ import annotations
import hashlib, hmac, os

ITERATIONS = 200_000


def hash_password(pw: str) -> str:
    salt = os.urandom(16)
    return salt.hex() + "$" + hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, ITERATIONS).hex()


def check_password(pw: str, stored: str) -> bool:
    try:
        salt_hex, h = stored.split("$", 1)
        got = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), ITERATIONS).hex()
    except ValueError:
        return False
    return hmac.compare_digest(got, h)


def add_user(con, username, pw, role, patient_id=None) -> int:
    if role == "patient" and patient_id is None:
        raise ValueError("a patient user must be linked to a patient record")
    if role == "staff" and patient_id is not None:
        raise ValueError("a staff user cannot be linked to a patient record")
    with con:
        return con.execute("INSERT INTO users(username, pw_hash, role, patient_id) VALUES (?,?,?,?)",
                           (username, hash_password(pw), role, patient_id)).lastrowid


def authenticate(con, username, pw):
    row = con.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return row if row is not None and check_password(pw, row["pw_hash"]) else None


def can_access_patient(user, patient_id: int) -> bool:
    if user is None:
        return False
    if user["role"] == "staff":
        return True
    return user["patient_id"] is not None and int(user["patient_id"]) == int(patient_id)
