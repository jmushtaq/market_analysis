import backtrader as bt
import backtrader.indicators as btind


class DualEMAIndicator(bt.Indicator):
    """
    Dual EMA Indicator for two price series

    Calculates EMAs for two different price series (e.g., close/open or high/low)
    and provides comparison signals between them.

    Lines:
    - ema1: EMA of first price series
    - ema2: EMA of second price series
    - diff: Difference between EMA1 and EMA2
    - signal: Crossover signal (-1, 0, +1)
    - ratio: Ratio between EMA1 and EMA2
    - spread: Percentage spread between EMAs

    Parameters:
    - period1: Period for first EMA
    - period2: Period for second EMA (can be same or different)
    - price1: First price series ('close', 'open', 'high', 'low')
    - price2: Second price series ('close', 'open', 'high', 'low')
    - signal_threshold: Minimum spread percentage to trigger signal
    """

    lines = (
        'ema1',      # EMA of first price series
        'ema2',      # EMA of second price series
        'diff',      # EMA1 - EMA2
        'signal',    # Crossover signal (-1, 0, +1)
        'ratio',     # EMA1 / EMA2
        'spread',    # Percentage spread ((EMA1-EMA2)/EMA2 * 100)
    )

    params = (
        ('period1', 20),           # Period for first EMA
        ('period2', 20),           # Period for second EMA
        ('price1', 'close'),       # First price series
        ('price2', 'open'),        # Second price series
        ('signal_threshold', 0.5), # Min spread % to trigger signal
        ('use_ratio', True),       # Use ratio instead of difference
        ('crossover_mode', True),  # Generate crossover signals
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Dual EMA',
        plotlinelabels=True,
        plotymargin=0.1,
    )

    plotlines = dict(
        ema1=dict(
            _name='EMA1',
            color='blue',
            linewidth=1.5,
            alpha=0.8,
            _plotskip=False,
        ),
        ema2=dict(
            _name='EMA2',
            color='red',
            linewidth=1.5,
            alpha=0.8,
            _plotskip=False,
        ),
        diff=dict(
            _name='Difference',
            color='green',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        signal=dict(
            _name='Signal',
            color='purple',
            linewidth=2,
            markersize=8,
            marker='o',
            fillstyle='full',
            _plotskip=True,
        ),
        ratio=dict(
            _name='Ratio',
            color='orange',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        spread=dict(
            _name='Spread %',
            color='cyan',
            linewidth=1,
            linestyle='--',
            alpha=0.5,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Get the price data based on parameter selection
        self.price1 = self._get_price_series(self.p.price1)
        self.price2 = self._get_price_series(self.p.price2)

        # Calculate EMAs
        self.ema1_ind = btind.ExponentialMovingAverage(
            self.price1, period=self.p.period1)
        self.ema2_ind = btind.ExponentialMovingAverage(
            self.price2, period=self.p.period2)

        # For crossover detection
        self.crossover = btind.CrossOver(self.ema1_ind, self.ema2_ind)

        # Track previous values for change detection
        self.prev_signal = 0
        self.ema1_prev = None
        self.ema2_prev = None

    def _get_price_series(self, price_type):
        """Get the appropriate price series based on parameter"""
        if price_type.lower() == 'close':
            return self.data.close
        elif price_type.lower() == 'open':
            return self.data.open
        elif price_type.lower() == 'high':
            return self.data.high
        elif price_type.lower() == 'low':
            return self.data.low
        else:
            # Default to close
            return self.data.close

    def next(self):
        # Get current EMA values
        ema1_val = self.ema1_ind[0]
        ema2_val = self.ema2_ind[0]

        # Set EMA lines
        self.lines.ema1[0] = ema1_val
        self.lines.ema2[0] = ema2_val

        # Calculate difference
        diff = ema1_val - ema2_val
        self.lines.diff[0] = diff

        # Calculate ratio
        if ema2_val != 0:
            ratio_val = ema1_val / ema2_val
        else:
            ratio_val = 1.0
        self.lines.ratio[0] = ratio_val

        # Calculate percentage spread
        if ema2_val != 0:
            spread_pct = ((ema1_val - ema2_val) / ema2_val) * 100
        else:
            spread_pct = 0.0
        self.lines.spread[0] = spread_pct

        # Generate signal
        signal = 0

        if self.p.crossover_mode:
            # Use crossover detection
            crossover_val = self.crossover[0]

            if crossover_val == 1:  # EMA1 crosses above EMA2
                signal = 1
            elif crossover_val == -1:  # EMA1 crosses below EMA2
                signal = -1
            else:
                # Maintain previous signal if no crossover
                signal = self.prev_signal
        else:
            # Use threshold-based signal
            if spread_pct > self.p.signal_threshold:
                signal = 1
            elif spread_pct < -self.p.signal_threshold:
                signal = -1
            else:
                signal = 0

        # Store signal
        self.lines.signal[0] = signal
        self.prev_signal = signal

        # Store previous values
        self.ema1_prev = ema1_val
        self.ema2_prev = ema2_val

    def get_status(self):
        """Get current indicator status"""
        return {
            'ema1': self.lines.ema1[0],
            'ema2': self.lines.ema2[0],
            'diff': self.lines.diff[0],
            'signal': self.lines.signal[0],
            'ratio': self.lines.ratio[0],
            'spread': self.lines.spread[0],
            'price1_type': self.p.price1,
            'price2_type': self.p.price2,
            'period1': self.p.period1,
            'period2': self.p.period2,
        }

    def get_cross_status(self):
        """Get crossover information"""
        ema1_val = self.lines.ema1[0]
        ema2_val = self.lines.ema2[0]

        status = {
            'ema1_above_ema2': ema1_val > ema2_val,
            'ema1_below_ema2': ema1_val < ema2_val,
            'cross_occurred': self.crossover[0] != 0,
            'cross_direction': 'bullish' if self.crossover[0] == 1 else 'bearish' if self.crossover[0] == -1 else 'none',
            'spread_percent': self.lines.spread[0],
        }
        return status

    def _plotlabel(self):
        """Return labels for the legend"""
        return [
            f'Dual EMA ({self.p.price1.upper()}{self.p.period1}/{self.p.price2.upper()}{self.p.period2})',
            f'Signal Thresh: {self.p.signal_threshold}%',
            f'Mode: {"Crossover" if self.p.crossover_mode else "Threshold"}',
        ]


# Alternative: Simplified version for specific use cases
class CloseOpenEMA(bt.Indicator):
    """
    Specific implementation for Close vs Open EMAs
    """
    lines = ('signal', 'close_ema', 'open_ema', 'spread')

    params = (
        ('period', 20),
        ('threshold', 1.0),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Dual EMA',
        plotlinelabels=True,
        plotymargin=0.1,
    )

    def __init__(self):
        self.close_ema = btind.EMA(self.data.close, period=self.p.period)
        self.open_ema = btind.EMA(self.data.open, period=self.p.period)

    def next(self):
        close_ema_val = self.close_ema[0]
        open_ema_val = self.open_ema[0]

        self.lines.close_ema[0] = close_ema_val
        self.lines.open_ema[0] = open_ema_val

        if open_ema_val != 0:
            spread_pct = ((close_ema_val - open_ema_val) / open_ema_val) * 100
        else:
            spread_pct = 0

        self.lines.spread[0] = spread_pct

        # Generate signal
        if spread_pct > self.p.threshold:
            self.lines.signal[0] = 1  # Close EMA significantly above Open EMA
        elif spread_pct < -self.p.threshold:
            self.lines.signal[0] = -1  # Close EMA significantly below Open EMA
        else:
            self.lines.signal[0] = 0


class HighLowEMA(bt.Indicator):
    """
    Specific implementation for High vs Low EMAs
    """
    lines = ('signal', 'high_ema', 'low_ema', 'range_ratio')

    params = (
        ('period', 20),
        ('range_threshold', 1.5),
    )

    def __init__(self):
        self.high_ema = btind.EMA(self.data.high, period=self.p.period)
        self.low_ema = btind.EMA(self.data.low, period=self.p.period)

    def next(self):
        high_ema_val = self.high_ema[0]
        low_ema_val = self.low_ema[0]

        self.lines.high_ema[0] = high_ema_val
        self.lines.low_ema[0] = low_ema_val

        # Calculate EMA range as ratio of price range
        if low_ema_val != 0:
            range_ratio = (high_ema_val - low_ema_val) / low_ema_val * 100
        else:
            range_ratio = 0

        self.lines.range_ratio[0] = range_ratio

        # Signal based on EMA range expansion/contraction
        if range_ratio > self.p.range_threshold:
            self.lines.signal[0] = 1  # Expanding range (potential volatility increase)
        elif range_ratio < 1.0:
            self.lines.signal[0] = -1  # Contracting range (potential consolidation)
        else:
            self.lines.signal[0] = 0


# Example usage in your strategy:
"""
# In your strategy's __init__ method:

# Option 1: Generic Dual EMA with close vs open
self.dual_ema = DualEMAIndicator(
    self.data0,
    period1=20,
    period2=20,
    price1='close',
    price2='open',
    signal_threshold=0.5,
    crossover_mode=True
)

# Option 2: Close vs Open specific
self.close_open_ema = CloseOpenEMA(
    self.data0,
    period=20,
    threshold=1.0
)

# Option 3: High vs Low specific
self.high_low_ema = HighLowEMA(
    self.data0,
    period=20,
    range_threshold=1.5
)

# Using the signals in your strategy logic:
if self.dual_ema.lines.signal[0] == 1:
    # EMA of close is above EMA of open
    print(f"Close EMA: {self.dual_ema.lines.ema1[0]:.2f}, "
          f"Open EMA: {self.dual_ema.lines.ema2[0]:.2f}, "
          f"Spread: {self.dual_ema.lines.spread[0]:.2f}%")

# Get detailed status
status = self.dual_ema.get_status()
cross_info = self.dual_ema.get_cross_status()
"""


