import sqlite3
from pathlib import Path

DB = Path(r"C:\Aurum_Neural_Edge\tests\_test_pressure_smoke.db")
with sqlite3.connect(str(DB)) as c:
    rows = c.execute(
        "SELECT cell_id, error FROM cells WHERE status='error'"
    ).fetchall()
for cell_id, err in rows:
    print(f"--- {cell_id} ---")
    print(err)
    print()