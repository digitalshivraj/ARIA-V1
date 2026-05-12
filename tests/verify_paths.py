from pathlib import Path

src = Path("core/ANE_V18_Pro.py").read_text(encoding="utf-8")
lines = src.split("\n")
end = next(i for i, line in enumerate(lines) if "DATA_DIR" in line and "PROJECT_ROOT" in line) + 2

code = "\n".join(lines[:end]).replace("__file__", repr(str(Path("core/ANE_V18_Pro.py").resolve())))
ns = {}
exec(code, ns)

print(f"PROJECT_ROOT = {ns['PROJECT_ROOT']}")
print()

checks = [
    ("Autoencoder",  ns["MODELS_DIR"] / "ANE_Liquidity_Hunter.keras"),
    ("Risk Shield",  ns["MODELS_DIR"] / "ANE_Risk_Shield.pkl"),
    ("Loss Ledger",  ns["LIVE_DIR"] / "Loss_Ledger.db"),
    ("10Y Matrix",   ns["DATA_DIR"] / "ANE_Deep_Matrix_10Yr.npy"),
]
all_ok = True
for label, path in checks:
    if path.exists():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [OK     ] {label:14s} ({size_mb:.2f} MB)")
    else:
        print(f"  [MISSING] {label:14s} {path}")
        all_ok = False

print()
print("VERIFIED: New location works" if all_ok else "FAILED")
