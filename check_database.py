
import sqlite3

db_path = "database/visionbridge.db"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

tables = cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

print("\nVISIONBRIDGE DATABASE DETAILS")

for table in tables:
    table_name = table[0]

    print("\nTable:", table_name)

    columns = cursor.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()

    print("Columns:")
    for column in columns:
        print(" -", column[1])

    count = cursor.execute(
        f"SELECT COUNT(*) FROM [{table_name}]"
    ).fetchone()[0]

    print("Total records:", count)

conn.close()
