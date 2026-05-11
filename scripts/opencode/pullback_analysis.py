"""
Fast pullback analysis — vectorized, single pass per stock.
Scans: 3% move → 30SMA pullback → 1:2 RR, tests 1.0/1.5/2.0 ATR stops.

Usage:
    . venv/bin/activate && python scripts/opencode/pullback_analysis.py
"""
import argparse, glob, os, sys, warnings, time
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, 'data', 'ibkr', 'STK', '15_mins')


def load_stock(symbol, years):
    chunks = []
    for y in years:
        path = os.path.join(DATA, f'SPY_{y}', f'{symbol}_15mins_{y}.csv')
        if not os.path.isfile(path):
            continue
        d = pd.read_csv(path, parse_dates=['date'])
        bad = (d.date == 'date')
        if bad.any():
            d = d[~bad]
        for col in ['open', 'high', 'low', 'close', 'volume']:
            d[col] = pd.to_numeric(d[col], errors='coerce')
        d['date'] = pd.to_datetime(d['date'], utc=True)
        d.set_index('date', inplace=True)
        chunks.append(d)
    if not chunks:
        return None
    df = pd.concat(chunks).sort_index()
    df.index.name = 'date'
    return df


def compute_atr(df, period=14):
    h, l, c = df['high'].values, df['low'].values, df['close'].values
    tr = np.maximum(h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1]))
    tr = np.concatenate([[tr[0]], tr])
    return pd.Series(tr, index=df.index).ewm(span=period, adjust=False).mean()


def scan_one(sym, df, atr_mults, move_pct=3.0, sma_p=30, rr=2.0):
    n = len(df)
    if n < 5000:
        return []
    sma = df['close'].rolling(sma_p).mean().values
    atr = compute_atr(df).values
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    idx = df.index

    results = []
    i = sma_p
    while i < n:
        lo20 = low[max(0, i - 20):i + 1].min()
        hi20 = high[max(0, i - 20):i + 1].max()
        c_i = close[i]

        move_up = (c_i - lo20) / lo20 * 100
        move_down = (hi20 - c_i) / hi20 * 100
        if move_up < move_pct and move_down < move_pct:
            i += 1
            continue

        direction = 1 if move_up >= move_pct else -1
        entry = c_i

        limit = min(i + 60, n)
        bounce = None
        for j in range(i + 1, limit):
            if direction == 1 and low[j] <= sma[j] and close[j] > sma[j]:
                bounce = j
                break
            elif direction == -1 and high[j] >= sma[j] and close[j] < sma[j]:
                bounce = j
                break
        if bounce is None:
            i += 1
            continue

        atr_v = atr[bounce]
        if np.isnan(atr_v) or atr_v <= 0:
            i += 1
            continue

        for am in atr_mults:
            if direction == 1:
                stop = entry - atr_v * am
                tgt = entry + atr_v * am * rr
            else:
                stop = entry + atr_v * am
                tgt = entry - atr_v * am * rr

            hit_tgt = hit_stop = False
            exit_j = None
            for j in range(bounce + 1, min(bounce + 120, n)):
                if direction == 1:
                    if high[j] >= tgt:
                        hit_tgt = True; exit_j = j; break
                    if low[j] <= stop:
                        hit_stop = True; exit_j = j; break
                else:
                    if low[j] <= tgt:
                        hit_tgt = True; exit_j = j; break
                    if high[j] >= stop:
                        hit_stop = True; exit_j = j; break

            if hit_tgt:
                pnl = rr * atr_v / entry * 100 * (1 if direction == 1 else -1)
            elif hit_stop:
                pnl = -am * atr_v / entry * 100 * (1 if direction == 1 else -1)
            else:
                pnl = 0.0

            results.append({
                'symbol': sym, 'date': idx[bounce], 'atr_mult': am,
                'direction': 'LONG' if direction == 1 else 'SHORT',
                'entry': round(entry, 4), 'stop': round(stop, 4),
                'target': round(tgt, 4), 'atr': round(atr_v, 4),
                'move_pct': round(move_up if direction == 1 else move_down, 2),
                'outcome': 'win' if hit_tgt else ('loss' if hit_stop else 'expired'),
                'return_pct': round(pnl, 2),
            })
        i = bounce + 5
    return results


def get_symbols(years):
    syms = set()
    for y in years:
        d = os.path.join(DATA, f'SPY_{y}')
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith('.csv') and '_15mins_' in f:
                syms.add(f.split('_15mins_')[0])
    return sorted(syms)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', nargs='+', default=['2004','2005','2006','2007','2008','2009','2010'])
    ap.add_argument('--symbols', nargs='*')
    ap.add_argument('--atr-mults', nargs='+', type=float, default=[1.0, 1.5, 2.0])
    ap.add_argument('--quick', action='store_true', help='Only test a handful of symbols')
    args = ap.parse_args()

    symbols = args.symbols or get_symbols(args.years)

    # Only common symbols across all years for consistency
    if not args.symbols:
        sym_sets = []
        for y in args.years:
            d = os.path.join(DATA, f'SPY_{y}')
            if os.path.isdir(d):
                sym_sets.append({f.split('_15mins_')[0] for f in os.listdir(d) if f.endswith('.csv') and '_15mins_' in f})
        symbols = sorted(set.intersection(*sym_sets)) if sym_sets else []
        print(f"Symbols present in ALL years {args.years[0]}-{args.years[-1]}: {len(symbols)}")

    if args.quick and len(symbols) > 10:
        symbols = symbols[:10] + symbols[len(symbols)//2:len(symbols)//2+5]

    amults = args.atr_mults
    all_rows = []
    t0 = time.time()
    print(f"Scanning {len(symbols)} symbols over {args.years[0]}-{args.years[-1]}...")

    for si, sym in enumerate(symbols):
        if (si + 1) % 50 == 0:
            print(f"  {si+1}/{len(symbols)} ({time.time()-t0:.0f}s)")
        df = load_stock(sym, args.years)
        if df is None or len(df) < 3000:
            continue
        all_rows.extend(scan_one(sym, df, amults))

    elapsed = time.time() - t0
    df_t = pd.DataFrame(all_rows) if all_rows else pd.DataFrame()
    print(f"\n{'='*70}")
    print(f"RESULTS: {len(symbols)} symbols, {args.years[0]}-{args.years[-1]} ({elapsed:.0f}s)")
    print(f"{'='*70}")

    if df_t.empty:
        print("No trades found.")
    else:
        for am in sorted(amults):
            sub = df_t[df_t.atr_mult == am]
            total = len(sub)
            wins = (sub.outcome == 'win').sum()
            losses = (sub.outcome == 'loss').sum()
            expired = (sub.outcome == 'expired').sum()
            wr = wins / total * 100 if total else 0
            longs = (sub.direction == 'LONG').sum()
            shorts = (sub.direction == 'SHORT').sum()
            print(f"\n  ATR {am:.1f} | setups={total} ({longs}L/{shorts}S) | wins={wins} ({wr:.1f}%) losses={losses} expired={expired}")
            print(f"           avg_ret={sub['return_pct'].mean():.2f}%  tot_ret={sub['return_pct'].sum():.2f}%")

        out = os.path.join(REPO, 'scripts', 'opencode', 'pullback_trades.csv')
        df_t.to_csv(out, index=False)
        print(f"\n  Trades saved: {out}")
