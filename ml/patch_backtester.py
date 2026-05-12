"""One-shot patch: add intra-bar SL/TP detection to backtest_engine.py."""
from pathlib import Path

src = Path("tests/backtest_engine.py")
content = src.read_text(encoding="utf-8")

# Anchor: the original 4-line block we want to expand
OLD = (
    '        if open_pos is not None and stealth is not None:\n'
    '            update_excursions(open_pos, bar["high"], bar["low"])\n'
    '\n'
    '            outcome = update_stealth(stealth, bid=bid, ask=ask)\n'
    '            stealth = outcome.state\n'
)

NEW = (
    '        if open_pos is not None and stealth is not None:\n'
    '            update_excursions(open_pos, bar["high"], bar["low"])\n'
    '\n'
    '            bar_high = float(bar["high"])\n'
    '            bar_low = float(bar["low"])\n'
    '            hit_sl_intrabar = False\n'
    '            hit_tp_intrabar = False\n'
    '\n'
    '            if open_pos.direction == "BUY":\n'
    '                if stealth.levels.hard_tp != 0.0 and bar_high >= stealth.levels.hard_tp:\n'
    '                    hit_tp_intrabar = True\n'
    '                if bar_low <= stealth.stealth_sl:\n'
    '                    hit_sl_intrabar = True\n'
    '            else:\n'
    '                if stealth.levels.hard_tp != 0.0 and bar_low <= stealth.levels.hard_tp:\n'
    '                    hit_tp_intrabar = True\n'
    '                if bar_high >= stealth.stealth_sl:\n'
    '                    hit_sl_intrabar = True\n'
    '\n'
    '            if hit_tp_intrabar:\n'
    '                from v18_logic import StealthOutcome\n'
    '                outcome = StealthOutcome(\n'
    '                    state=stealth, closed=True, exit_reason="tp_hit",\n'
    '                    exit_price=stealth.levels.hard_tp, is_win=True,\n'
    '                )\n'
    '            elif hit_sl_intrabar:\n'
    '                from v18_logic import StealthOutcome, COMMISSION_OFFSET\n'
    '                entry = stealth.levels.entry_price\n'
    '                offset = entry + COMMISSION_OFFSET if open_pos.direction == "BUY" else entry - COMMISSION_OFFSET\n'
    '                if open_pos.direction == "BUY":\n'
    '                    is_win = stealth.stealth_sl >= offset\n'
    '                else:\n'
    '                    is_win = stealth.stealth_sl <= offset\n'
    '                outcome = StealthOutcome(\n'
    '                    state=stealth, closed=True,\n'
    '                    exit_reason="sl_hit_with_profit" if is_win else "sl_hit_loss",\n'
    '                    exit_price=stealth.stealth_sl, is_win=is_win,\n'
    '                )\n'
    '            else:\n'
    '                outcome = update_stealth(stealth, bid=bid, ask=ask)\n'
    '\n'
    '            stealth = outcome.state\n'
)

count = content.count(OLD)
print(f"Anchor matches found: {count}")

if count == 0:
    print("ERROR: anchor block not found in tests/backtest_engine.py")
    print("First few candidate lines (looking for stealth manager block):")
    for i, line in enumerate(content.split("\n")):
        if "open_pos is not None and stealth is not None" in line:
            print(f"  Line {i+1}: {repr(line)}")
    raise SystemExit(1)

if count > 1:
    print("ERROR: anchor matches multiple times. Aborting.")
    raise SystemExit(1)

new_content = content.replace(OLD, NEW)
src.write_text(new_content, encoding="utf-8")
print("Patch applied successfully.")
print(f"File size before: {len(content):,} bytes")
print(f"File size after:  {len(new_content):,} bytes")
print(f"Bytes added: {len(new_content) - len(content):,}")