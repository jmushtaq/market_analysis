import argparse
import datetime
import numpy as np
import backtrader as bt
import backtrader.indicators as btind
import logging
from utils.ohlc_reader import get_df, resample

#from scripts.indicators.bull_flag_ind2 import BullFlagIndicator

logger = logging.getLogger(__name__)


class WeeklySeparator(bt.Observer):
    lines = ('weekstart',)
    plotinfo = {
        'plot': True,
        'subplot': False,  # Plot on the main chart
        'plotlines': {
            'weekstart': dict(
                marker='^',      # Use a pipe character as a marker
                markersize=45,   # Adjust size as needed
                color='red',
                # linestyle='--', # Optional: Use a dashed line
                # alpha=0.5,      # Optional: transparency
                _skipnan=True,   # Skip plotting points where there's no event
            )
        }
    }

    def next(self):
        # Access the current data's datetime line
        dt = self.data.datetime.date(0)
        # Check if the current day is Monday (weekday() returns 0 for Monday)
        if dt.weekday() == 0:
            # Set the value for the 'weekstart' line to the data's close price
            # This makes the marker appear at the correct datetime index.
            self.lines.weekstart[0] = self.data.close[0]
        else:
            # If not the start of the week, set to NaN (skipped via _skipnan=True)
            self.lines.weekstart[0] = float('nan')

# ==================== PERIOD MARKER INDICATOR ====================

class PeriodMarker(bt.Indicator):
    """
    Draws vertical lines at the start of specified periods (day, week, month).
    Uses a scatter plot approach for vertical markers.
    """
    lines = ('marker',)
    params = (
        ('period', 'day'),      # Options: 'day', 'week', 'month'
        ('alpha', 0.3),         # Opacity of the vertical line
        ('color', 'gray'),      # Color of the vertical line
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotlinelabels=True,
    )

    def __init__(self):
        self.last_period = None
        self.addminperiod(1)

        # Configure plotlines for markers
        self.plotlines.marker.linestyle = '--'
        self.plotlines.marker.linewidth = 1
        self.plotlines.marker.color = self.p.color
        self.plotlines.marker.alpha = self.p.alpha
        self.plotlines.marker._plotskip = False
        self.plotlines.marker._plotvalue = True

    def _get_period_key(self, dt):
        """Get the period identifier for the given datetime"""
        if self.p.period == 'day':
            return (dt.year, dt.month, dt.day)
        elif self.p.period == 'week':
            # Monday as start of week
            year, week, _ = dt.isocalendar()
            return (year, week)
        elif self.p.period == 'month':
            return (dt.year, dt.month)
        elif self.p.period == 'year':
            return (dt.year,)
        return (dt.year, dt.month, dt.day)

    def next(self):
        if len(self.data) < 1:
            return

        # Get current datetime
        current_dt = self.data.datetime.datetime(0)
        current_period = self._get_period_key(current_dt)

        if self.last_period is None:
            self.last_period = current_period
            # Mark the start with a high value
            self.lines.marker[0] = 1
        elif current_period != self.last_period:
            self.last_period = current_period
            # Mark the new period
            self.lines.marker[0] = 1
        else:
            # Don't mark
            self.lines.marker[0] = 0


# ==================== VISUAL PERIOD MARKER ====================

class VisualPeriodMarker:
    """
    Helper class to add vertical lines to matplotlib plots.
    This will be called during the plotting phase.
    """
    def __init__(self, data, period='day', color='gray', alpha=0.3, linestyle='--', linewidth=1):
        self.data = data
        self.period = period
        self.color = color
        self.alpha = alpha
        self.linestyle = linestyle
        self.linewidth = linewidth

    def add_markers(self, ax, start_idx, end_idx):
        """Add vertical lines to the plot"""
        markers_added = 0

        # Get all datetimes in the range
        datetimes = []
        for i in range(start_idx, end_idx):
            dt = self.data.datetime.datetime(i)
            datetimes.append(dt)

        # Find period boundaries
        last_period = None
        for i, dt in enumerate(datetimes):
            if self.period == 'day':
                current_period = (dt.year, dt.month, dt.day)
            elif self.period == 'week':
                year, week, _ = dt.isocalendar()
                current_period = (year, week)
            elif self.period == 'month':
                current_period = (dt.year, dt.month)
            elif self.period == 'year':
                current_period = (dt.year,)
            else:
                current_period = (dt.year, dt.month, dt.day)

            if last_period is None:
                last_period = current_period
            elif current_period != last_period:
                # Add vertical line
                x_pos = start_idx + i
                ax.axvline(x=x_pos, color=self.color, alpha=self.alpha,
                          linestyle=self.linestyle, linewidth=self.linewidth)
                last_period = current_period
                markers_added += 1

        return markers_added


# ==================== TREND INDICATOR CLASSES ====================

class RollingLinearRegressionTrend(bt.Indicator):
    """
    Detects uptrend using linear regression slope over a rolling window.
    Non-lagging trend detection based on price regression.
    """
    lines = ('trend', 'signal')
    params = (
        ('period', 20),
        ('threshold', 0.001),  # Minimum slope for uptrend
    )

    def __init__(self):
        self.addminperiod(self.p.period)

    def next(self):
        if len(self.data.close) >= self.p.period:
            # Get recent price data
            prices = self.data.close.get(size=self.p.period)

            # Calculate linear regression slope
            x = np.arange(len(prices))
            y = np.array(prices)

            # Linear regression formula
            n = len(x)
            if n > 0:
                sum_x = np.sum(x)
                sum_y = np.sum(y)
                sum_xy = np.sum(x * y)
                sum_x2 = np.sum(x * x)

                denominator = n * sum_x2 - sum_x * sum_x
                if denominator != 0:
                    slope = (n * sum_xy - sum_x * sum_y) / denominator
                    self.lines.trend[0] = slope

                    # Signal: 1 for uptrend, -1 for downtrend, 0 for neutral
                    if slope > self.p.threshold:
                        self.lines.signal[0] = 1
                    elif slope < -self.p.threshold:
                        self.lines.signal[0] = -1
                    else:
                        self.lines.signal[0] = 0
                else:
                    self.lines.trend[0] = 0
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0
            self.lines.signal[0] = 0


class ATRChannelTrend(bt.Indicator):
    """
    Detects uptrend using ATR-based price channels.
    Non-lagging as it uses current price relative to recent range.
    """
    lines = ('trend', 'upper', 'lower', 'mid', 'signal')
    params = (
        ('period', 14),
        ('atr_multiplier', 2.0),
        ('trend_threshold', 0.7),  # % of recent high needed for uptrend
    )

    def __init__(self):
        # Calculate ATR
        self.atr = bt.indicators.AverageTrueRange(period=self.p.period)

        # Calculate moving average for channel center
        self.sma = bt.indicators.SMA(self.data.close, period=self.p.period)

    def next(self):
        # Calculate channel bounds
        atr_value = self.atr[0]
        current_sma = self.sma[0]

        self.lines.upper[0] = current_sma + (atr_value * self.p.atr_multiplier)
        self.lines.lower[0] = current_sma - (atr_value * self.p.atr_multiplier)
        self.lines.mid[0] = current_sma

        # Calculate trend strength based on price position in channel
        if atr_value > 0:
            # Normalized position within channel (0 to 1)
            channel_range = self.lines.upper[0] - self.lines.lower[0]
            if channel_range > 0:
                position = (self.data.close[0] - self.lines.lower[0]) / channel_range
                self.lines.trend[0] = position

                # Signal based on threshold
                if position > self.p.trend_threshold:
                    self.lines.signal[0] = 1
                elif position < (1 - self.p.trend_threshold):
                    self.lines.signal[0] = -1
                else:
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0.5
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0.5
            self.lines.signal[0] = 0


class MomentumOscillatorTrend(bt.Indicator):
    """
    Detects uptrend using momentum oscillators (RSI + Stochastic).
    Combines multiple momentum indicators for trend confirmation.
    """
    lines = ('trend', 'rsi_signal', 'stoch_signal', 'signal')
    params = (
        ('rsi_period', 14),
        ('stoch_period', 14),
        ('rsi_overbought', 70),
        ('rsi_oversold', 30),
        ('stoch_overbought', 80),
        ('stoch_oversold', 20),
    )

    def __init__(self):
        # RSI indicator
        self.rsi = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)

        # Stochastic indicator
        self.stoch = bt.indicators.Stochastic(
            self.data,
            period=self.p.stoch_period
        )

    def next(self):
        # Get current values
        rsi_val = self.rsi[0]
        stoch_k = self.stoch.percK[0]
        stoch_d = self.stoch.percD[0]

        # Calculate individual signals
        rsi_signal = 0
        if rsi_val > 50:
            rsi_signal = 1
        elif rsi_val < 50:
            rsi_signal = -1

        stoch_signal = 0
        if stoch_k > 50 and stoch_d > 50:
            stoch_signal = 1
        elif stoch_k < 50 and stoch_d < 50:
            stoch_signal = -1

        self.lines.rsi_signal[0] = rsi_signal
        self.lines.stoch_signal[0] = stoch_signal

        # Combined trend (weighted average)
        combined = (rsi_signal + stoch_signal) / 2
        self.lines.trend[0] = combined

        # Final signal based on combined value
        if combined > 0.5:
            self.lines.signal[0] = 1
        elif combined < -0.5:
            self.lines.signal[0] = -1
        else:
            self.lines.signal[0] = 0


class VolumeWeightedTrend(bt.Indicator):
    """
    Detects uptrend with volume confirmation.
    Non-lagging as it uses current volume-price relationship.
    """
    lines = ('trend', 'vwap', 'volume_ratio', 'signal')
    params = (
        ('period', 20),
        ('volume_threshold', 1.2),  # Volume must be X times average
        ('price_threshold', 0.005),  # Price must be Y% above VWAP
    )

    def __init__(self):
        # Calculate VWAP-like indicator
        typical_price = (self.data.high + self.data.low + self.data.close) / 3
        price_volume = typical_price * self.data.volume

        self.rolling_pv = bt.indicators.SumN(price_volume, period=self.p.period)
        self.rolling_volume = bt.indicators.SumN(self.data.volume, period=self.p.period)

        # Average volume for comparison
        self.avg_volume = bt.indicators.SMA(self.data.volume, period=self.p.period)

    def next(self):
        # Calculate VWAP
        if self.rolling_volume[0] > 0:
            vwap = self.rolling_pv[0] / self.rolling_volume[0]
            self.lines.vwap[0] = vwap

            # Calculate volume ratio (current vs average)
            if self.avg_volume[0] > 0:
                volume_ratio = self.data.volume[0] / self.avg_volume[0]
                self.lines.volume_ratio[0] = volume_ratio

                # Calculate trend strength
                price_vs_vwap = (self.data.close[0] - vwap) / vwap

                # Combine price and volume signals
                trend_strength = price_vs_vwap * volume_ratio
                self.lines.trend[0] = trend_strength

                # Generate signal
                if (trend_strength > self.p.price_threshold and
                    volume_ratio > self.p.volume_threshold):
                    self.lines.signal[0] = 1
                elif (trend_strength < -self.p.price_threshold and
                      volume_ratio > self.p.volume_threshold):
                    self.lines.signal[0] = -1
                else:
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0
            self.lines.signal[0] = 0


# ==================== ANCHORED VWAP INDICATOR ====================

class AnchoredVWAP(bt.Indicator):
    """
    Anchored Volume Weighted Average Price (AVWAP)
    Calculates VWAP from a specific anchor point (start of day, week, month, year)
    """
    lines = ('vwap',)
    params = (
        ('anchor', 'week'),  # Options: 'day', 'week', 'month', 'year'
    )

    plotinfo = dict(subplot=False)  # Plot on main chart

    def __init__(self):
        # Initialize variables to track anchor periods
        self.last_anchor_date = None
        self.cumulative_volume = 0.0
        self.cumulative_price_volume = 0.0

    def _get_anchor_period(self, dt):
        """Extract the anchor period from a datetime object"""
        if self.p.anchor == 'day':
            return (dt.year, dt.month, dt.day)
        elif self.p.anchor == 'week':
            # Use ISO week year and week number
            year, week, _ = dt.isocalendar()
            return (year, week)
        elif self.p.anchor == 'month':
            return (dt.year, dt.month)
        elif self.p.anchor == 'year':
            return (dt.year,)
        else:
            return (dt.year, dt.month, dt.day)  # Default to day

    def next(self):
        # Get current datetime
        current_dt = self.data.datetime.datetime(0)
        current_anchor = self._get_anchor_period(current_dt)

        # Check if we've moved to a new anchor period
        if self.last_anchor_date != current_anchor:
            # Reset cumulative values for new anchor period
            self.cumulative_volume = 0.0
            self.cumulative_price_volume = 0.0
            self.last_anchor_date = current_anchor

        # Calculate typical price (HLC/3)
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        current_volume = self.data.volume[0] if self.data.volume[0] > 0 else 0.000001

        # Update cumulative values
        price_volume = typical_price * current_volume
        self.cumulative_price_volume += price_volume
        self.cumulative_volume += current_volume

        # Calculate VWAP
        if self.cumulative_volume > 0:
            self.lines.vwap[0] = self.cumulative_price_volume / self.cumulative_volume
        else:
            self.lines.vwap[0] = typical_price


class MaCrossStrategy(bt.Strategy):
    params = (
        ('avwap_anchor', 'week'),      # Anchor period for AVWAP
        ('avwap_show', True),          # Whether to show AVWAP on chart
        ('period_markers', True),      # Whether to show period markers
        ('marker_period', 'day'),      # Period for markers: 'day', 'week', 'month'
        ('marker_alpha', 0.3),         # Opacity of markers (0.0 to 1.0)
        ('marker_color', 'lightgray'), # Color of markers
    )

    def __init__(self, ind=None):
        self.dataclose = self.datas[0].close

        ma_fast = bt.ind.SMA(period = 5, plot=False)
        ma_slow = bt.ind.SMA(period = 10, plot=False)

        self.crossover = bt.ind.CrossOver(ma_fast, ma_slow, plot=False)

        ma_fast_ht = bt.ind.SMA(self.data0, period = 5, plot=False)
        ma_slow_ht = bt.ind.SMA(self.data0, period = 10, plot=False)
        ma_200 = bt.ind.SMA(self.data0, period = 200, plot=False)
        ema_50 = bt.ind.EMA(self.data0, period = 50, plot=False)
        ema_100 = bt.ind.EMA(self.data0, period = 100, plot=False)

        self.above = ma_fast_ht > ma_slow_ht

        # ==================== ADD PERIOD MARKERS ====================
        if self.params.period_markers:
            self.period_marker = PeriodMarker(
                period=self.params.marker_period,
                color=self.params.marker_color,
                alpha=self.params.marker_alpha
            )

            # Configure for main chart plotting
            self.period_marker.plotinfo.plot = True
            self.period_marker.plotinfo.subplot = False
            self.period_marker.plotinfo.plotname = f"Period Markers ({self.params.marker_period})"

            # Store for visual enhancement during plotting
            self._visual_marker = VisualPeriodMarker(
                data=self.data0,
                period=self.params.marker_period,
                color=self.params.marker_color,
                alpha=self.params.marker_alpha
            )

        # ==================== ADD TREND INDICATORS ====================
        # Each indicator will plot in its own subplot

        # 1. Linear Regression Trend
        self.linreg_trend = RollingLinearRegressionTrend(
            period=20,
            threshold=0.001
        )
        self.linreg_trend.plotinfo.plotname = "LinReg Trend"
        self.linreg_trend.plotinfo.subplot = True
        self.linreg_trend.plotinfo.plotlinelabels = True

        # 2. ATR Channel Trend
        self.atr_trend = ATRChannelTrend(
            period=14,
            atr_multiplier=2.0,
            trend_threshold=0.7
        )
        self.atr_trend.plotinfo.plotname = "ATR Channel Trend"
        self.atr_trend.plotinfo.subplot = True
        self.atr_trend.plotinfo.plotlinelabels = True

        # 3. Momentum Oscillator Trend
        self.momentum_trend = MomentumOscillatorTrend(
            rsi_period=14,
            stoch_period=14
        )
        self.momentum_trend.plotinfo.plotname = "Momentum Trend"
        self.momentum_trend.plotinfo.subplot = True
        self.momentum_trend.plotinfo.plotlinelabels = True

        # 4. Volume Weighted Trend
        self.volume_trend = VolumeWeightedTrend(
            period=20,
            volume_threshold=1.2,
            price_threshold=0.005
        )
        self.volume_trend.plotinfo.plotname = "Volume Trend"
        self.volume_trend.plotinfo.subplot = True
        self.volume_trend.plotinfo.plotlinelabels = True

        # ==================== ADD ANCHORED VWAP ====================
        if self.params.avwap_show:
            self.avwap = AnchoredVWAP(
                anchor=self.params.avwap_anchor
            )
            self.avwap.plotinfo.plotname = f"AVWAP ({self.params.avwap_anchor})"
            self.avwap.plotinfo.plot = True
            self.avwap.lines.vwap.color = 'purple'
            self.avwap.lines.vwap.linestyle = '--'
            self.avwap.lines.vwap.linewidth = 2

        # Store all trend signals for comparison
        self.trend_signals = {
            'linreg': self.linreg_trend.signal,
            'atr': self.atr_trend.signal,
            'momentum': self.momentum_trend.signal,
            'volume': self.volume_trend.signal
        }

    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.datetime(0)
        print(f'{dt.isoformat()} {txt}')

    def next(self):
        # You can use the trend signals in your strategy logic
        uptrend_count = 0
        for name, signal in self.trend_signals.items():
            if signal[0] == 1:
                uptrend_count += 1

        return
        # Example strategy logic using trend confirmation
        if not self.position:
            if self.crossover > 0 and self.above and uptrend_count >= 3:
                self.log('Buy: ' + str(self.dataclose[0]))
                self.buy()
        elif self.crossover < 0 or uptrend_count < 2:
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

    # Pass parameters to strategy
    cerebro.addstrategy(
        MaCrossStrategy,
        avwap_anchor=args.avwap_anchor,
        avwap_show=args.avwap_show,
        period_markers=args.period_markers,
        marker_period=args.marker_period,
        marker_alpha=args.marker_alpha,
        marker_color=args.marker_color
    )

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')

    # Add the observer
    cerebro.addobserver(WeeklySeparator)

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

    if args.plot:  # Plot if requested
        # Custom plot function to add vertical lines
        figs = cerebro.plot(
            style='candle',
            volume=False,
            figsize=(16, 12),
            barup='green',
            bardown='red',
            subtxtsize=8,
            show=False  # Don't show yet, we'll add markers first
        )

        # Add vertical lines to the plot
        if args.period_markers and figs and len(figs) > 0:
            fig = figs[0][0]
            axes = fig.get_axes()

            if axes:
                # Main price chart is usually the first axis
                main_ax = axes[0]

                # Get the strategy instance
                strat = results[0]

                # Check if we have the visual marker helper
                if hasattr(strat, '_visual_marker'):
                    # Add vertical lines using the helper
                    # Get data length
                    data_len = len(strat.data0)
                    strat._visual_marker.add_markers(main_ax, 0, data_len)

        # Now show the plot
        import matplotlib.pyplot as plt
        plt.show()


def parse_args(pargs=None):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='MA Cross Strategy with Period Markers'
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

    parser.add_argument('--period-markers', action='store_true',
                       default=True,
                       help='Show vertical lines at period starts')

    parser.add_argument('--marker-period', required=False,
                       default='day',
                       choices=['day', 'week', 'month', 'year'],
                       help='Period for vertical markers (day, week, month, year)')

    parser.add_argument('--marker-alpha', required=False,
                       type=float, default=0.3,
                       help='Opacity of vertical markers (0.0 to 1.0)')

    parser.add_argument('--marker-color', required=False,
                       default='lightgray',
                       help='Color of vertical markers')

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
