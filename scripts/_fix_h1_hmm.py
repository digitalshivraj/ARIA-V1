"""
Fix the .loc assertion crash in train_hmm_h1.py and re-run.
"""
from pathlib import Path

path = Path(r"C:\Aurum_Neural_Edge\aria\regime\train_hmm_h1.py")
content = path.read_text(encoding="utf-8")

old = '''    print("\\n--- Volatility per regime ---")
    for regime in ["TREND", "RANGE", "VOLATILE"]:
        mask = labels == regime
        vol = features.loc[mask, "h1_volatility"].mean()
        adx = features.loc[mask, "h1_adx"].mean()
        print(f"  {regime:10s}: vol={vol:.6f} | adx={adx:.2f}")'''

new = '''    print("\\n--- Volatility per regime ---")
    # Align labels with training-window features explicitly
    feat_aligned = features.loc[labels.index]
    for regime in ["TREND", "RANGE", "VOLATILE"]:
        mask = (labels == regime).values
        vol = float(feat_aligned["h1_volatility"].values[mask].mean())
        adx = float(feat_aligned["h1_adx"].values[mask].mean())
        print(f"  {regime:10s}: vol={vol:.6f} | adx={adx:.2f}")'''

if old in content:
    content = content.replace(old, new)
    path.write_text(content, encoding="utf-8")
    print("Patched: vol-per-regime reporting now uses numpy mask")
else:
    print("ERROR: pattern not found")

import ast
try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("train_hmm_h1.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")