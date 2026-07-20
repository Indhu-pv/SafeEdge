import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent / "logs" / "events.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    fatigue_score INTEGER NOT NULL,
    alert_level TEXT NOT NULL,
    details TEXT
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()
    return conn


def log_event(event_type: str, fatigue_score: int, alert_level: str, details: str = ""):
    conn = get_connection()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO events (timestamp, event_type, fatigue_score, alert_level, details) VALUES (?, ?, ?, ?, ?)",
        (timestamp, event_type, fatigue_score, alert_level, details),
    )
    conn.commit()
    conn.close()


def fetch_recent_events(limit: int = 20):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT timestamp, event_type, fatigue_score, alert_level, details FROM events ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return rows
