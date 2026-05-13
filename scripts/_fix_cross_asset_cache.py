"""
Switch cross_asset cache from Parquet to CSV.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\data_sources\cross_asset.py")
content = path.read_text(encoding="utf-8")

old1 = '    cache_file = CACHE_DIR / f"{ticker.replace(\'^\',\'\').replace(\'-\',\'_\')}.parquet"'
new1 = '    cache_file = CACHE_DIR / f"{ticker.replace(\'^\',\'\').replace(\'-\',\'_\')}.csv"'

old2 = '        df = pd.read_parquet(cache_file)'
new2 = '        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)'

old3 = '        df.to_parquet(cache_file)'
new3 = '        df.to_csv(cache_file)'

ok = True
for o, n, label in [(old1, new1, "ext"), (old2, new2, "read"), (old3, new3, "write")]:
    if o in content:
        content = content.replace(o, n)
        print(f"Patched {label}")
    else:
        print(f"MISS {label}: pattern not found")
        ok = False

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("cross_asset.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")