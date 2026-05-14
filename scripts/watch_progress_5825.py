"""Quick progress check for Phase 5.8.2.5."""
import sqlite3
from pathlib import Path

DB = Path(r"C:\Aurum_Neural_Edge\results\phase5_8_2_5\phase5825.db")
EXP = "phase5_8_2_5_mae_penalty"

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
        print(f"  {r[0]:<40} s{r[1]} f{r[2]} {r[3]} {r[4]:.1f}s")