"""
database.py — SQLite helpers for Face Recognition Patient History System
"""

import sqlite3
import pickle
from datetime import date
from typing import Optional

DB_PATH = "patients.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    with _connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT    NOT NULL,
            age           INTEGER NOT NULL,
            gender        TEXT    NOT NULL,
            face_encoding BLOB    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS prescriptions (
            prescription_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id      INTEGER NOT NULL REFERENCES patients(patient_id),
            disease         TEXT    NOT NULL,
            medicines       TEXT    NOT NULL,
            doctor_notes    TEXT,
            visit_date      TEXT    DEFAULT (date('now'))
        );
        """)


def add_patient(name: str, age: int, gender: str, encoding) -> int:
    """Store a new patient record. `encoding` is a numpy array."""
    encoding_bytes = pickle.dumps(encoding)
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO patients (name, age, gender, face_encoding) VALUES (?, ?, ?, ?)",
            (name, age, gender, encoding_bytes)
        )
        return cur.lastrowid


def get_all_patients() -> list:
    """Return list of dicts with id, name, and decoded encoding."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT patient_id, name, face_encoding FROM patients"
        ).fetchall()
    result = []
    for row in rows:
        result.append({
            "patient_id": row["patient_id"],
            "name": row["name"],
            "encoding": pickle.loads(row["face_encoding"])
        })
    return result


def get_patient(patient_id: int) -> Optional[dict]:
    """Return full patient details as a dict."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT patient_id, name, age, gender FROM patients WHERE patient_id = ?",
            (patient_id,)
        ).fetchone()
    if row is None:
        return None
    return dict(row)


def add_prescription(patient_id: int, disease: str, medicines: str,
                     doctor_notes: str = "") -> int:
    """Add a prescription record for an existing patient."""
    today = date.today().isoformat()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO prescriptions
               (patient_id, disease, medicines, doctor_notes, visit_date)
               VALUES (?, ?, ?, ?, ?)""",
            (patient_id, disease, medicines, doctor_notes, today)
        )
        return cur.lastrowid


def get_prescriptions(patient_id: int) -> list:
    """Return all prescriptions for a patient, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            """SELECT prescription_id, disease, medicines, doctor_notes, visit_date
               FROM prescriptions
               WHERE patient_id = ?
               ORDER BY visit_date DESC, prescription_id DESC""",
            (patient_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_patients_info() -> list:
    """Return all patients with basic info (no encodings) for listing."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT patient_id, name, age, gender FROM patients ORDER BY name"
        ).fetchall()
    return [dict(r) for r in rows]
