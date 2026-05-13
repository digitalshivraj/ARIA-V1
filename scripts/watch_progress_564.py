"""Quick progress check for the Phase 5.6.4 experiment."""
import sqlite3
from pathlib import Path

DB = Path(r"C:\Aurum_Neural_Edge\results\phase5_6_4\phase564.db")
EXP = "phase5_6_4_shortlist_run"

with sqlite3.connect(str(DB)) as c:
    total = c.execute(
        "SELECT n_cells_total, n_cells_done FROM experiments WHERE experiment_id=?",
        (EXP,)
    ).fetchone()
    print(f"Progress: {total[1]} / {total[0]} cells complete\n")

    rows = c.execute(
        "SELECT reward_fn, seed, fold_id, status, wallclock_s "
        "FROM cells WHERE experiment_id=? ORDER BY rowid DESC LIMIT 10",
        (EXP,)
    ).fetchall()
    print("Last 10 cells:")
    for r in rows:
        print(f"  {r[0]:<22} seed={r[1]} fold={r[2]} status={r[3]} wallclock={r[4]:.1f}s")