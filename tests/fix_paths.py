"""One-shot edit script: convert ANE_V18_Pro.py to use new paths."""
from pathlib import Path

src = Path("core/ANE_V18_Pro.py")
content = src.read_text(encoding="utf-8")

# Edit 1: insert PROJECT_ROOT path-anchor block right after load_dotenv import
old_import = "from dotenv import load_dotenv"
new_import = """from dotenv import load_dotenv
from pathlib import Path

# === PROJECT PATH ANCHOR ===
# Bot lives in: <PROJECT_ROOT>/core/ANE_V18_Pro.py
# All file paths are resolved relative to PROJECT_ROOT so the bot
# works no matter where it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LIVE_DIR     = PROJECT_ROOT / "live"
DATA_DIR     = PROJECT_ROOT / "data"
# ==========================="""

assert old_import in content, "Edit 1 anchor not found"
content = content.replace(old_import, new_import, 1)
print("Edit 1: Inserted PROJECT_ROOT path anchor block")

# Edit 2: autoencoder
old_2 = 'load_model("ANE_Liquidity_Hunter.keras")'
new_2 = 'load_model(str(MODELS_DIR / "ANE_Liquidity_Hunter.keras"))'
assert old_2 in content, "Edit 2 anchor not found"
content = content.replace(old_2, new_2, 1)
print("Edit 2: Updated autoencoder path -> models/")

# Edit 3: risk shield
old_3 = 'joblib.load("ANE_Risk_Shield.pkl")'
new_3 = 'joblib.load(str(MODELS_DIR / "ANE_Risk_Shield.pkl"))'
assert old_3 in content, "Edit 3 anchor not found"
content = content.replace(old_3, new_3, 1)
print("Edit 3: Updated risk shield path -> models/")

# Edits 4 + 5: both Loss_Ledger.db references
old_db = 'sqlite3.connect("Loss_Ledger.db", timeout=10)'
new_db = 'sqlite3.connect(str(LIVE_DIR / "Loss_Ledger.db"), timeout=10)'
count_before = content.count(old_db)
assert count_before == 2, f"Expected 2 Loss_Ledger.db references, found {count_before}"
content = content.replace(old_db, new_db)
print(f"Edits 4+5: Updated {count_before} Loss_Ledger.db references -> live/")

src.write_text(content, encoding="utf-8")
print()
print("All 5 edits applied successfully to core/ANE_V18_Pro.py")
