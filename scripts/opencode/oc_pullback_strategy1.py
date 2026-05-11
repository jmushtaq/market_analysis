"""
 oc_pullback_strategy1.py — Multi-timeframe trend + EMA pullback strategy.

 Rules:
  1. Determine trend on higher timeframe (1H or 4H) via dual/triple EMA alignment.
  2. On 15min: price moves >= 3% from recent swing point.
  3. Pulls back to the 30SMA.
  4. Enter long only if HTF trend is up (EMA fast > EMA mid > EMA slow).
     Enter short only if HTF trend is down (EMA fast < EMA mid < EMA slow).
  5. SL below the near swing low (longs) / above near swing high (shorts).
  6. TP at 1:2 RR from entry.

 Usage:
     . venv/bin/activate && python scripts/opencode/oc_pullback_strategy1.py \
         --market AAPL --fromdate 2005-01-01 --todate 2005-12-31 \
         --htf 1h --trend-ema-fast 9 --trend-ema-mid 21 --trend-ema-slow 50 --plot
"""

import argparse, os
import backtrader as bt
import backtrader.indicators as btind
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, 'data', 'ibkr', 'STK', '15_mins')


# ===================== SUBPLOT INDICATORS =====================

class TrendAndSignalIndicator(bt.Indicator):
    """
    Subplot indicator showing:
      - trend_line: +1 (uptrend), -1 (downtrend), 0 (neutral) from HTF EMA alignment
      - move_pct: percentage move from recent swing
      - sma_bounce: 100 when price touches 30SMA
      - entry_active: 100 when all conditions align for entry
    """
    lines = ('trend_line', 'move_pct', 'sma_bounce', 'entry_active')
    params = (
        ('move_pct', 3.0),
        ('sma_period', 30),
        ('lookback', 20),
    )

    plotinfo = dict(
        subplot=True,
        plotname='Trend & Signal',
        plotymargin=0.2,
        plothlines=[-1, 0, 1, 3],
        plotyticks=[-1, 0, 1, 3],
    )

    plotlines = dict(
        trend_line=dict(_name='Trend', color='blue', linewidth=2),
        move_pct=dict(_name='Move %', color='cyan', linewidth=1),
        sma_bounce=dict(_name='SMA Bounce', color='orange', linewidth=1),
        entry_active=dict(_name='Entry Active', color='lime', linewidth=2, marker='o', markersize=8),
    )

    def __init__(self):
        self.sma30 = btind.SMA(self.data.close, period=self.p.sma_period)
        self.lowest = btind.Lowest(self.data.low, period=self.p.lookback)
        self.highest = btind.Highest(self.data.high, period=self.p.lookback)

        # These are set externally from the strategy
        self.htf_trend = None

    def next(self):
        close = self.data.close[0]
        low20 = self.lowest[-1] if len(self) > 1 else self.lowest[0]
        high20 = self.highest[-1] if len(self) > 1 else self.highest[0]

        move_up = (close - low20) / low20 * 100 if low20 > 0 else 0
        move_down = (high20 - close) / high20 * 100 if high20 > 0 else 0
        self.lines.move_pct[0] = max(move_up, move_down)

        sma = self.sma30[0]
        if not pd.isna(sma) and self.data.low[0] <= sma <= self.data.high[0]:
            self.lines.sma_bounce[0] = 100
        else:
            self.lines.sma_bounce[0] = 0

        if self.htf_trend is not None:
            self.lines.trend_line[0] = self.htf_trend
        else:
            self.lines.trend_line[0] = 0

        self.lines.entry_active[0] = 0


# ===================== STRATEGY =====================

class PullbackStrategy(bt.Strategy):
    params = (
        ('move_pct', 3.0),
        ('sma_period', 30),
        ('rr', 2.0),
        ('htf_ema_fast', 9),
        ('htf_ema_mid', 21),
        ('htf_ema_slow', 50),
    )

    def __init__(self):
        self.dataclose = self.data.close

        # --- Overlays on main chart ---
        self.sma30 = btind.SMA(self.data.close, period=self.p.sma_period)
        self.atr = btind.ATR(self.data, period=14)

        # --- HTF trend EMAs (from resampled data1: 1H or 4H) ---
        self.trend_ema_fast = btind.EMA(self.data1.close, period=self.p.htf_ema_fast)
        self.trend_ema_mid  = btind.EMA(self.data1.close, period=self.p.htf_ema_mid)
        self.trend_ema_slow = btind.EMA(self.data1.close, period=self.p.htf_ema_slow)

        # --- Subplot indicator ---
        self.sig = TrendAndSignalIndicator(
            self.data,
            move_pct=self.p.move_pct,
            sma_period=self.p.sma_period,
        )

        self.order = None
        self.entry_price = None
        self.sl_price = None
        self.tp_price = None
        self.bar_count = 0

    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.datetime(0)
        print(f'{dt.isoformat()} {txt}')

    def notify_order(self, order):
        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(f'BUY EXECUTED @ {order.executed.price:.2f}')
            else:
                self.log(f'SELL EXECUTED @ {order.executed.price:.2f}')
            self.order = None

    def _htf_trend(self):
        fast = self.trend_ema_fast[0]
        mid  = self.trend_ema_mid[0]
        slow = self.trend_ema_slow[0]
        if pd.isna(fast) or pd.isna(mid) or pd.isna(slow):
            return 0
        if fast > mid > slow:
            return 1
        if fast < mid < slow:
            return -1
        return 0

    def _move_pct(self):
        lookback = 20
        if self.bar_count < lookback:
            return 0, 0
        low20 = self.data.low.get(size=lookback)[:-1]
        high20 = self.data.high.get(size=lookback)[:-1]
        lo = min(low20) if low20 else self.dataclose[0]
        hi = max(high20) if high20 else self.dataclose[0]
        c = self.dataclose[0]
        move_up = (c - lo) / lo * 100 if lo > 0 else 0
        move_down = (hi - c) / hi * 100 if hi > 0 else 0
        return move_up, move_down, lo, hi

    def _sma_bounce(self):
        sma = self.sma30[0]
        if pd.isna(sma):
            return False
        return self.data.low[0] <= sma <= self.data.high[0]

    def next(self):
        self.bar_count += 1
        if self.order:
            return

        close = self.dataclose[0]
        sma = self.sma30[0]
        atr_v = self.atr[0]
        if pd.isna(sma) or pd.isna(atr_v) or atr_v <= 0:
            return

        # HTF trend
        trend = self._htf_trend()
        self.sig.htf_trend = trend

        # --- Manage open position ---
        if self.position:
            if self.position.size > 0:
                if close <= self.sl_price:
                    self.log(f'SL HIT long @ {close:.2f} (sl={self.sl_price:.2f})')
                    self.close()
                elif close >= self.tp_price:
                    self.log(f'TP HIT long @ {close:.2f} (tp={self.tp_price:.2f})')
                    self.close()
            elif self.position.size < 0:
                if close >= self.sl_price:
                    self.log(f'SL HIT short @ {close:.2f} (sl={self.sl_price:.2f})')
                    self.close()
                elif close <= self.tp_price:
                    self.log(f'TP HIT short @ {close:.2f} (tp={self.tp_price:.2f})')
                    self.close()
            return

        # --- Detect entry setup ---
        if self.bar_count < 20 + self.p.sma_period:
            return

        move_up, move_down, swing_lo, swing_hi = self._move_pct()
        if move_up < self.p.move_pct and move_down < self.p.move_pct:
            return

        bounce = self._sma_bounce()
        if not bounce:
            return

        # Long: trend up, price bounced up from SMA
        if trend == 1 and move_up >= self.p.move_pct and close > sma:
            self.entry_price = close
            self.sl_price = swing_lo * 0.999  # just below the swing low
            self.tp_price = close + (close - self.sl_price) * self.p.rr
            self.log(f'LONG @ {close:.2f} sl={self.sl_price:.2f} tp={self.tp_price:.2f} trend=UP')
            self.buy()

        # Short: trend down, price bounced down from SMA
        elif trend == -1 and move_down >= self.p.move_pct and close < sma:
            self.entry_price = close
            self.sl_price = swing_hi * 1.001  # just above the swing high
            self.tp_price = close - (self.sl_price - close) * self.p.rr
            self.log(f'SHORT @ {close:.2f} sl={self.sl_price:.2f} tp={self.tp_price:.2f} trend=DOWN')
            self.sell()


# ===================== RUNNER =====================

def load_stock(symbol, fromdate, todate):
    years = range(int(fromdate[:4]), int(todate[:4]) + 1)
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
        raise FileNotFoundError(f'No data for {symbol} in years {years}')
    df = pd.concat(chunks).sort_index()
    return df[fromdate:todate]


def run(args=None):
    args = parse_args(args)

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(100000.0)
    cerebro.broker.setcommission(commission=0.001)

    df = load_stock(args.market, args.fromdate, args.todate)

    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open='open', high='high', low='low', close='close', volume='volume',
        openinterest=None,
        timeframe=bt.TimeFrame.Minutes,
        compression=15,
    )
    cerebro.adddata(data, name=args.market)

    htf_compression = 60 if args.htf == '1h' else 240
    data1 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=htf_compression, name=args.htf.upper())
    data1.compensate(data)
    data1.plotinfo.plotmaster = data
    data1.plotinfo.sameaxis = True
    data1.plotinfo.ignore = True

    cerebro.addstrategy(
        PullbackStrategy,
        move_pct=args.move_pct,
        sma_period=args.sma_period,
        rr=args.rr,
        htf_ema_fast=args.trend_ema_fast,
        htf_ema_mid=args.trend_ema_mid,
        htf_ema_slow=args.trend_ema_slow,
    )

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    cerebro.addanalyzer(bt.analyzers.Transactions, _name='txns')

    print(f'Starting Value: {cerebro.broker.getvalue():.2f}')
    results = cerebro.run()
    strat = results[0]
    print(f'Final Value: {cerebro.broker.getvalue():.2f}')

    dd = strat.analyzers.drawdown.get_analysis()
    ret = strat.analyzers.returns.get_analysis()
    txns = strat.analyzers.txns.get_analysis()
    print(f"Max DD: {dd.get('max', {}).get('drawdown', 0):.2f}%")
    print(f"Return: {ret.get('rtot', 0)*100:.2f}%")
    print(f"Transactions: {len(txns)}")

    if args.plot:
        cerebro.plot(
            style='candle',
            volume=False,
            barup='green', bardown='red',
            subtxtsize=8,
            show=True,
        )


def parse_args(pargs=None):
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--fromdate', default='2005-01-01')
    p.add_argument('--todate', default='2005-12-31')
    p.add_argument('--market', default='AAPL')
    p.add_argument('--move-pct', type=float, default=3.0)
    p.add_argument('--sma-period', type=int, default=30)
    p.add_argument('--rr', type=float, default=2.0)
    p.add_argument('--htf', default='1h', choices=['1h', '4h'])
    p.add_argument('--trend-ema-fast', type=int, default=9)
    p.add_argument('--trend-ema-mid', type=int, default=21)
    p.add_argument('--trend-ema-slow', type=int, default=50)
    p.add_argument('--plot', action='store_true')
    return p.parse_args(pargs)


if __name__ == '__main__':
    run()
