#!/usr/bin/env python
"""
Pullback analysis runner — batches all symbols over 2004-2010.
Usage:
    . venv/bin/activate && python scripts/opencode/run_analysis.py
"""
import subprocess, sys, os, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, 'data', 'ibkr', 'STK', '15_mins')

# Collect all symbols that exist in ALL requested years
years_to_check = [2004, 2005, 2006, 2007, 2008, 2009, 2010]
symbol_sets = []
for y in years_to_check:
    d = os.path.join(DATA, f'SPY_{y}')
    if not os.path.isdir(d):
        continue
    syms = set()
    for f in os.listdir(d):
        if f.endswith('.csv') and '_15mins_' in f:
            syms.add(f.split('_15mins_')[0])
    symbol_sets.append(syms)

# Only test symbols present in ALL years
common = set.intersection(*symbol_sets) if symbol_sets else set()
common = sorted(common)
print(f"Total symbols present in all years 2004-2010: {len(common)}")

# Write a temp Python script that imports and runs the analysis
script = os.path.join(REPO, 'scripts', 'opencode', 'pullback_analysis.py')
cmd = [
    sys.executable, script,
    '--years', '2004', '2005', '2006', '2007', '2008', '2009', '2010',
    '--symbols'
] + common + ['--atr-mults', '1.0', '1.5', '2.0']

print("Running analysis...")
t0 = time.time()
proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
elapsed = time.time() - t0
print(proc.stdout)
if proc.stderr:
    print("STDERR:", proc.stderr[:2000])
print(f"Elapsed: {elapsed:.0f}s")
