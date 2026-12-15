
import sqlite3
import os

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "database",
    "visionbridge.db"
)

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH)

conn.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    attendance_date TEXT NOT NULL,
    check_in TEXT NOT NULL,
    status TEXT DEFAULT 'Present',
    UNIQUE(employee_id, attendance_date)
)
""")

conn.commit()
conn.close()

print("Attendance table created successfully!")
