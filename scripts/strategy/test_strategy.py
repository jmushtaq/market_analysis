import argparse
import datetime
import pytz
import numpy as np
import backtrader as bt
import backtrader.indicators as btind
from utils.ohlc_reader import get_df, resample

#from scripts.indicators.bull_flag_ind2 import BullFlagIndicator
from scripts.indicators.dist_from_line_ind1 import DistanceFromLine, DistanceFromLineWithBands, DistanceFromLineWithBandsSimple
from scripts.indicators.vol_profile import VolumeProfile #, VolumeProfileCategorizer, VolumeProfileMultiTimeframe
from scripts.indicators.vol_profile2 import VolumeProfileCategorizer
from scripts.indicators.vol_profile_tdale import VolumeProfileCategorizerDale
#from scripts.indicators.triple_ema_conv import TripleEMAConvergence
from scripts.indicators.vcp2 import VolatilityContractionPattern, EnhancedVCP
from scripts.indicators.vcp_trendlines2 import VCPTrendLines
from scripts.indicators.ema_pullback1 import EMAPullbackStrategy, MovePercentIndicator
from scripts.indicators.dual_stochrsi1 import DualDataStochRSI

import logging
logger = logging.getLogger(__name__)

class CustomCSVData(bt.feeds.GenericCSVData):
    def _loadline(self, linetokens):
        # Strip timezone from datetime string
        dt_str = linetokens[self.p.datetime]
        # Remove timezone part: "2014-01-02 09:30:00+00:00" -> "2014-01-02 09:30:00"
        dt_str = dt_str.split('+')[0] if '+' in dt_str else dt_str
        linetokens[self.p.datetime] = dt_str
        return super()._loadline(linetokens)


class MaCrossStrategy(bt.Strategy):
    params = (
        ('sma_show', True),
    )

    def __init__(self, ind=None):

        if self.params.sma_show:
            ema_21 = bt.ind.EMA(self.data0, period = 21, plotname='EMA_21')
            ema_200_1H = bt.ind.EMA(self.data1, period = 200, plotname='EMA_200_1H')
            #ema_200_4H = bt.ind.EMA(self.data2, period = 200, plotname='EMA_200_4H')

    def log(self, txt, dt=None):
        #import ipdb; ipdb.set_trace()
        dt = dt or self.datas[0].datetime.datetime(0)
        print(f'{dt.isoformat()} {txt}')


def run_strategy(args=None):
    args = parse_args(args)

    #cerebro = bt.Cerebro(runonce=False, stdstats=False)
    cerebro = bt.Cerebro(stdstats=True)
    cerebro.broker.setcash(100000.0)
    cerebro.broker.setcommission(commission=0.001)

    #df0 = get_df(symbol=args.market, start=args.fromdate, end=args.todate)
    #df = resample(df0, freq='1H')
    df = get_df(symbol=args.market, start=args.fromdate, end=args.todate)
    #import ipdb; ipdb.set_trace()

    # Create data feed
    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open='open',
        high='high',
        low='low',
        close='close',
        volume='volume',
        openinterest=None,
        timeframe=bt.TimeFrame.Minutes,
        compression=1,
    )

    #data = bt.feeds.GenericCSVData(
    data = CustomCSVData(
        dataname='/home/ubuntu/projects/opstrat/utils/ibkr/data/STK/15_mins/SPY_2014/AAPL_15mins_2014.csv',
        nullvalue=0.0,
        dtformat='%Y-%m-%d %H:%M:%S',  # Adjust format based on your CSV
        tz=pytz.UTC,
        timeframe=bt.TimeFrame.Minutes,
        compression=1,

        # Column indices (0-indexed)
        datetime=0,      # Column 0: datetime
        open=1,          # Column 1: open
        high=2,          # Column 2: high
        low=3,           # Column 3: low
        close=4,         # Column 4: close
        volume=5,        # Column 5: volume
        openinterest=-1, # Column 6: openinterest (if exists, otherwise -1)

        # Date range filtering
#        fromdate=datetime.datetime.strptime(args.fromdate, '%Y-%m-%d'),
#        todate=datetime.datetime.strptime(args.todate, '%Y-%m-%d')
    )

    cerebro.adddata(data, name=args.market)

    data1 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=60, name='1H')
    data1.compensate(data)  # let the system know ops on data1 affect data0
    data1.plotinfo.plotmaster = data
    data1.plotinfo.sameaxis = True
    data1.plotinfo.plot = True
    data1.plotinfo.ignore = True

#    data2 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=240, name='4H')
#    data2.compensate(data)  # let the system know ops on data1 affect data0
#    data2.plotinfo.plotmaster = data
#    data2.plotinfo.sameaxis = True
#    data2.plotinfo.plot = False
#
#    data3 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=1440, name='1D')
#    data3.compensate(data)  # let the system know ops on data1 affect data0
#    data3.plotinfo.plotmaster = data
#    data3.plotinfo.sameaxis = True
#    data3.plotinfo.plot = False


    # Pass anchor parameter to strategy
    cerebro.addstrategy(
        MaCrossStrategy,
#        avwap_anchor=args.avwap_anchor,
#        avwap_show=args.avwap_show
    )

#    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
#    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')

    # Run strategy
    print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())

    if args.plot:  # Plot if requested to
        # Configure plot to show all subplots
        cerebro.plot(
            style='candle',
            volume=False,
            figsize=(16, 12),
            barup='green',
            bardown='red',
            # Increase spacing between subplots
            subtxtsize=8,
            # Show all plots
            #show=False if hasattr(cerebro.plotter, 'iplot') else True
            show=True
        )


def parse_args(pargs=None):
    '''
        python scripts/strategy/ema_pullback_strategy1.py --fromdate '2014-01-01' --todate='2015-12-31' --market='AAPL' --avwap-anchor week --plot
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

    parser.add_argument('--avwap-anchor', required=False,
                       default='week',
                       choices=['day', 'week', 'month', 'year'],
                       help='Anchor period for AVWAP (day, week, month, year)')

    parser.add_argument('--avwap-show', action='store_true',
                       default=True,
                       help='Show AVWAP on the chart')

    if pargs is not None:
        return parser.parse_args(pargs)

    return parser.parse_args()


if __name__ == '__main__':
    run_strategy()

