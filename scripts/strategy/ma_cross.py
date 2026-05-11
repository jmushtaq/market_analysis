import argparse
import datetime
import numpy as np
import backtrader as bt
import backtrader.indicators as btind
from utils.ohlc_reader import get_df, resample

from scripts.indicators.bull_flag_ind2 import BullFlagIndicator

import logging
logger = logging.getLogger(__name__)


class MaCrossStrategy(bt.Strategy):

    def __init__(self, ind=None):
        self.dataclose = self.datas[0].close

        ma_fast = bt.ind.SMA(period = 5)
        ma_slow = bt.ind.SMA(period = 10)

        self.crossover = bt.ind.CrossOver(ma_fast, ma_slow, plot=False)

        ma_fast_ht = bt.ind.SMA(self.data0, period = 5)
        ma_slow_ht = bt.ind.SMA(self.data0, period = 10)
        #ma_fast_ht = bt.ind.SMA(self.data1, period = 5)
        #ma_slow_ht = bt.ind.SMA(self.data1, period = 10)

        self.above = ma_fast_ht > ma_slow_ht

        # Add Bull Flag Indicator
        self.bull_flag = BullFlagIndicator(
            trend_period=20,
            consolidation_period=5,
            volatility_ratio=0.9,
            min_trend_strength=0.0025
        )

    def log(self, txt, dt=None):
        #import ipdb; ipdb.set_trace()
        dt = dt or self.datas[0].datetime.datetime(0)
        print(f'{dt.isoformat()} {txt}')

    def next(self):
        return
        if not self.position:
            if self.crossover > 0 and self.above:
                self.log('Buy: ' + str(self.dataclose[0]))
                self.buy()
        elif self.crossover < 0:
            self.log(f'Close: {self.dataclose[0]}')
            self.close()

def run_strategy(args=None):
    args = parse_args(args)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(100000.0)
    cerebro.broker.setcommission(commission=0.001)

    df0 = get_df(symbol=args.market, start=args.fromdate, end=args.todate)
    df = resample(df0, freq='1H')

    # Create data feed
    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open='open',
        high='high',
        low='low',
        close='close',
        volume='volume',
        openinterest=None
    )

    cerebro.adddata(data, name=args.market)
    #data1 = cerebro.resampledata(data, timeframe = bt.TimeFrame.Minutes, compression = 5, name='5T')
    #data1.plotinfo.plot = False

    cerebro.addstrategy(MaCrossStrategy)

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')

    # Run strategy
    print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())

    # Print analyzers
    strat = results[0]

    if hasattr(strat.analyzers, 'drawdown'):
        drawdown = strat.analyzers.drawdown.get_analysis()
        max_dd = drawdown.get('max', {})
        print(f"Max Drawdown: {max_dd.get('drawdown', 0):.2f}%")

    if hasattr(strat.analyzers, 'returns'):
        returns = strat.analyzers.returns.get_analysis()
        rtot = returns.get('rtot', 0)
        print(f"Total Return: {rtot*100:.2f}%")

    if args.plot:  # Plot if requested to
        #cerebro.plot(iplot=False, **eval('dict(' + args.plot + ')'))
        cerebro.plot(style='candle', volume=False, figsize=(14, 8))


def parse_args(pargs=None):
    '''
        python scripts/strategy/ma_cross.py --fromdate '2015-01-01' --todate='2015-12-31' --market='AAPL' --plot
    '''
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Divergence/Convergence Line Strategy'
    )

    parser.add_argument('--fromdate', required=False,
                       default='2015-01-01',
                       help='Starting date in YYYY-MM-DD format')

    parser.add_argument('--todate', required=False,
                       default='2015-12-31',
                       help='Ending date in YYYY-MM-DD format')

    parser.add_argument('--market', required=False,
                       default='AAPL',
                       help='Market symbol (e.g., AAPL)')

    parser.add_argument('--resample', action='store_true',
                       help='Resample to 15-minute bars')

    parser.add_argument('--plot', action='store_true',
                       help='Plot the backtest results')

    if pargs is not None:
        return parser.parse_args(pargs)

    return parser.parse_args()


if __name__ == '__main__':
    run_strategy()
