"""
Multi-timeframe filtered analysis — 3% move → 30SMA pullback → trend filter via HTF EMA alignment.
SL below near swing low/high, TP 1:2 RR.

Usage:
    . venv/bin/activate && python scripts/opencode/run_htf_analysis.py
"""
import argparse, os, sys, time, warnings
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
    return pd.concat(chunks).sort_index()


def resample_ohlc(df, freq):
    how = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    return df.resample(freq).agg(how).dropna()


def compute_atr(df, period=14):
    h, l, c = df['high'].values, df['low'].values, df['close'].values
    tr = np.maximum(h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1]))
    tr = np.concatenate([[tr[0]], tr])
    return pd.Series(tr, index=df.index).ewm(span=period, adjust=False).mean()


def scan_one(sym, df, htf_fast=9, htf_mid=21, htf_slow=50, move_pct=3.0, sma_p=30, rr=2.0):
    """Returns DataFrame of trades with all ATR mults."""
    if df is None or len(df) < 5000:
        return pd.DataFrame()

    # HTF EMAs (1H = 4 * 15min bars)
    htf = resample_ohlc(df, '1H')
    htf['ema_fast'] = htf['close'].ewm(span=htf_fast, adjust=False).mean()
    htf['ema_mid']  = htf['close'].ewm(span=htf_mid, adjust=False).mean()
    htf['ema_slow'] = htf['close'].ewm(span=htf_slow, adjust=False).mean()
    htf['trend'] = 0
    htf.loc[(htf['ema_fast'] > htf['ema_mid']) & (htf['ema_mid'] > htf['ema_slow']), 'trend'] = 1
    htf.loc[(htf['ema_fast'] < htf['ema_mid']) & (htf['ema_mid'] < htf['ema_slow']), 'trend'] = -1

    # Map HTF trend to 15min bars (forward fill)
    df['trend'] = htf['trend'].reindex(df.index, method='ffill')

    n = len(df)
    sma = df['close'].rolling(sma_p).mean().values
    atr = compute_atr(df).values
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    trend = df['trend'].values
    idx = df.index

    rows = []
    i = max(sma_p, htf_slow)
    while i < n:
        if pd.isna(trend[i]) or trend[i] == 0:
            i += 1
            continue

        lo20 = low[max(0, i - 20):i + 1].min()
        hi20 = high[max(0, i - 20):i + 1].max()
        c_i = close[i]

        move_up = (c_i - lo20) / lo20 * 100 if lo20 > 0 else 0
        move_down = (hi20 - c_i) / hi20 * 100 if hi20 > 0 else 0

        if move_up < move_pct and move_down < move_pct:
            i += 1
            continue

        # Check SMA bounce
        limit = min(i + 60, n)
        bounce = None
        for j in range(i + 1, limit):
            if trend[i] == 1 and low[j] <= sma[j] and close[j] > sma[j]:
                bounce = j
                break
            elif trend[i] == -1 and high[j] >= sma[j] and close[j] < sma[j]:
                bounce = j
                break
        if bounce is None:
            i += 1
            continue

        dir_str = 'LONG' if trend[i] == 1 else 'SHORT'

        # SL below near swing low (longs) / above swing high (shorts)
        if dir_str == 'LONG':
            sl_price = lo20 * 0.999
        else:
            sl_price = hi20 * 1.001

        entry = close[bounce]
        risk = abs(entry - sl_price)
        if risk <= 0:
            i += 1
            continue

        if dir_str == 'LONG':
            tp_price = entry + risk * rr
            hit_tgt = hit_sl = False
            for j in range(bounce + 1, min(bounce + 120, n)):
                if high[j] >= tp_price:
                    hit_tgt = True; exit_j = j; break
                if low[j] <= sl_price:
                    hit_sl = True; exit_j = j; break
        else:
            tp_price = entry - risk * rr
            hit_tgt = hit_sl = False
            for j in range(bounce + 1, min(bounce + 120, n)):
                if low[j] <= tp_price:
                    hit_tgt = True; exit_j = j; break
                if high[j] >= sl_price:
                    hit_sl = True; exit_j = j; break

        if hit_tgt:
            pnl_pct = risk / entry * rr * 100 * (1 if dir_str == 'LONG' else -1)
        elif hit_sl:
            pnl_pct = -risk / entry * 100 * (1 if dir_str == 'LONG' else -1)
        else:
            pnl_pct = 0.0

        rows.append({
            'symbol': sym, 'date': idx[bounce], 'direction': dir_str,
            'entry': round(entry, 4), 'sl': round(sl_price, 4),
            'tp': round(tp_price, 4), 'risk_pct': round(risk / entry * 100, 2),
            'outcome': 'win' if hit_tgt else ('loss' if hit_sl else 'expired'),
            'return_pct': round(pnl_pct, 2),
        })
        i = bounce + 5
    return pd.DataFrame(rows)


def get_common_symbols(years):
    sym_sets = []
    for y in years:
        d = os.path.join(DATA, f'SPY_{y}')
        if os.path.isdir(d):
            sym_sets.append({f.split('_15mins_')[0] for f in os.listdir(d) if f.endswith('.csv') and '_15mins_' in f})
    return sorted(set.intersection(*sym_sets)) if sym_sets else []


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', nargs='+', default=['2004','2005'])
    ap.add_argument('--symbols', nargs='*')
    ap.add_argument('--htf-ema-fast', type=int, default=9)
    ap.add_argument('--htf-ema-mid', type=int, default=21)
    ap.add_argument('--htf-ema-slow', type=int, default=50)
    ap.add_argument('--move-pct', type=float, default=3.0)
    ap.add_argument('--rr', type=float, default=2.0)
    args = ap.parse_args()

    symbols = args.symbols or get_common_symbols(args.years)
    print(f"Symbols: {len(symbols)}, years: {args.years[0]}-{args.years[-1]}")

    rows = []
    t0 = time.time()
    for si, sym in enumerate(symbols):
        if (si + 1) % 50 == 0:
            print(f"  {si+1}/{len(symbols)} ({time.time()-t0:.0f}s)")
        df = load_stock(sym, args.years)
        if df is None:
            continue
        trades = scan_one(sym, df, htf_fast=args.htf_ema_fast, htf_mid=args.htf_ema_mid,
                          htf_slow=args.htf_ema_slow, move_pct=args.move_pct, rr=args.rr)
        if not trades.empty:
            rows.append(trades)

    elapsed = time.time() - t0
    if not rows:
        print("No trades")
        sys.exit(0)

    all_t = pd.concat(rows, ignore_index=True)
    total = len(all_t)
    wins = (all_t.outcome == 'win').sum()
    losses = (all_t.outcome == 'loss').sum()
    expired = (all_t.outcome == 'expired').sum()
    longs = (all_t.direction == 'LONG').sum()
    shorts = (all_t.direction == 'SHORT').sum()

    print(f"\n{'='*65}")
    print(f"RESULTS: {len(symbols)} syms, {args.years[0]}-{args.years[-1]}, HTF={9}/{21}/{50} ({elapsed:.0f}s)")
    print(f"{'='*65}")
    print(f"  Setups   : {total} ({longs}L/{shorts}S)")
    print(f"  Wins     : {wins} ({wins/total*100:.1f}%)")
    print(f"  Losses   : {losses}")
    print(f"  Expired  : {expired}")
    print(f"  Avg ret  : {all_t['return_pct'].mean():.2f}%")
    print(f"  Tot ret  : {all_t['return_pct'].sum():.2f}%")
    print(f"  Avg risk : {all_t['risk_pct'].mean():.2f}%")

    out = os.path.join(REPO, 'scripts', 'opencode', 'htf_trades.csv')
    all_t.to_csv(out, index=False)
    print(f"\n  Saved: {out}")
