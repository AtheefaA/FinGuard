"""SQLite persistence for FinGuard prediction history (standard library + pandas)."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    reference        TEXT    NOT NULL DEFAULT '',
    source           TEXT    NOT NULL DEFAULT 'prediction',
    probability      REAL    NOT NULL,
    threshold        REAL    NOT NULL,
    risk_level       TEXT    NOT NULL,
    predicted_class  INTEGER NOT NULL,
    inputs_json      TEXT    NOT NULL,
    shap_json        TEXT,
    note             TEXT    NOT NULL DEFAULT '',
    actual_outcome   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at);
"""

COLUMNS = [
    "id",
    "created_at",
    "reference",
    "source",
    "probability",
    "threshold",
    "risk_level",
    "predicted_class",
    "note",
    "actual_outcome",
    "inputs",
    "shap",
]

EDITABLE_COLUMNS = {"note", "actual_outcome"}


@contextmanager
def connect(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path):
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
    return str(db_path)


def save_prediction(
    db_path,
    *,
    reference,
    source,
    probability,
    threshold,
    risk_level,
    predicted_class,
    inputs,
    shap_payload=None,
    note="",
):
    """Insert one prediction and return its id.

    shap_payload: {"base_value": float, "values": {feature: shap_value}} or None.
    """
    clean_inputs = {str(k): float(v) for k, v in inputs.items()}
    shap_json = json.dumps(shap_payload) if shap_payload else None

    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions
                (created_at, reference, source, probability, threshold,
                 risk_level, predicted_class, inputs_json, shap_json, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                (reference or "").strip(),
                source,
                float(probability),
                float(threshold),
                risk_level,
                int(predicted_class),
                json.dumps(clean_inputs),
                shap_json,
                note,
            ),
        )
        return cursor.lastrowid


def load_predictions(db_path):
    """Return every saved prediction, newest first, with parsed JSON columns."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC, id DESC"
        ).fetchall()

    if not rows:
        return pd.DataFrame(columns=COLUMNS)

    frame = pd.DataFrame([dict(row) for row in rows])
    frame["created_at"] = pd.to_datetime(frame["created_at"], format="mixed")
    frame["inputs"] = frame["inputs_json"].apply(json.loads)
    frame["shap"] = frame["shap_json"].apply(
        lambda text: json.loads(text) if text else None
    )
    return frame.drop(columns=["inputs_json", "shap_json"])[COLUMNS]


def update_records(db_path, updates):
    """updates: {record_id: {"note": str, "actual_outcome": 0 | 1 | None}}."""
    with connect(db_path) as conn:
        for record_id, fields in updates.items():
            for column, value in fields.items():
                if column not in EDITABLE_COLUMNS:
                    continue
                conn.execute(
                    f"UPDATE predictions SET {column} = ? WHERE id = ?",
                    (value, int(record_id)),
                )


def delete_records(db_path, ids):
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    with connect(db_path) as conn:
        cursor = conn.execute(
            f"DELETE FROM predictions WHERE id IN ({placeholders})", ids
        )
        return cursor.rowcount


def export_frame(frame):
    """Flatten the inputs column so the history exports cleanly to CSV."""
    if frame.empty:
        return frame.drop(columns=["inputs", "shap"], errors="ignore")
    base = frame.drop(columns=["inputs", "shap"])
    inputs = pd.DataFrame(list(frame["inputs"]), index=frame.index)
    return pd.concat([base, inputs.add_prefix("input_")], axis=1)
