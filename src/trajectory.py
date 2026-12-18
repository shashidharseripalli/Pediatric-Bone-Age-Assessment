from __future__ import annotations
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/trajectory_history.sqlite3")

def add_visit(patient_code: str, visit_date: str, chronological_age: float, bone_age: float, height_cm: float):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS visits (
            patient_code TEXT, visit_date TEXT, chronological_age REAL,
            bone_age REAL, height_cm REAL,
            PRIMARY KEY(patient_code, visit_date))""")
        con.execute("INSERT OR REPLACE INTO visits VALUES (?,?,?,?,?)",
                    (patient_code, visit_date, chronological_age, bone_age, height_cm))

def get_visits(patient_code: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(
            "SELECT visit_date, chronological_age, bone_age, height_cm FROM visits WHERE patient_code=? ORDER BY visit_date",
            con, params=(patient_code,))

def summarize_trajectory(df: pd.DataFrame) -> dict:
    if len(df) < 2:
        return {"message": "Add at least two dated visits to calculate a longitudinal trend."}
    first, last = df.iloc[0], df.iloc[-1]
    years = float(last.chronological_age - first.chronological_age)
    if years <= 0:
        return {"message": "Chronological age must increase between visits."}
    ba_rate = float((last.bone_age - first.bone_age) / years)
    height_rate = float((last.height_cm - first.height_cm) / years)
    return {
        "bone_age_progression_per_year": round(ba_rate, 2),
        "height_change_cm_per_year": round(height_rate, 2),
        "bone_age_minus_chronological_age": round(float(last.bone_age-last.chronological_age), 2),
        "review_flag": abs(ba_rate - 1.0) > 0.5,
        "message": ("Large change in the bone-age/chronological-age relationship. Verify dates and predictions with a clinician."
                    if abs(ba_rate - 1.0) > 0.5 else "No large change detected by this simple trend screen.")
    }
