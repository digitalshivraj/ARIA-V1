"""Diagnose which cells errored and why."""
import sqlite3
from pathlib import Path

DB = Path(r"C:\Aurum_Neural_Edge\results\phase5_6_2\phase562.db")
EXP = "phase5_6_2_main_run"

with sqlite3.connect(str(DB)) as c:
    print("=" * 80)
    print("Cell counts per reward function:")
    print("=" * 80)
    rows = c.execute(
        "SELECT reward_fn, COUNT(*) as total, "
        "SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) as ok_count, "
        "SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) as err_count "
        "FROM cells WHERE experiment_id=? "
        "GROUP BY reward_fn ORDER BY reward_fn",
        (EXP,)
    ).fetchall()
    print(f"{'reward_fn':<25} {'total':>6} {'ok':>5} {'error':>6}")
    print("-" * 50)
    for r in rows:
        print(f"{r[0]:<25} {r[1]:>6} {r[2]:>5} {r[3]:>6}")

    print()
    print("=" * 80)
    print("Errored cells with error message (first 500 chars):")
    print("=" * 80)
    errs = c.execute(
        "SELECT cell_id, status, substr(error, 1, 500) "
        "FROM cells WHERE experiment_id=? AND status != 'ok' "
        "ORDER BY cell_id",
        (EXP,)
    ).fetchall()
    if not errs:
        print("No errored cells.")
    else:
        for cell_id, status, err in errs:
            print(f"\n--- {cell_id} (status={status}) ---")
            print(err)
