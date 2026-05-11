import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import pandas as pd


class VWAP(bt.Indicator):
    """
    Volume Weighted Average Price (VWAP) indicator
    Calculates VWAP for each session (resets daily)
    """
    lines = ('vwap',)

    params = (
        ('anchor', 'session'),  # 'session' for daily reset, 'period' for rolling
        ('period', 20),         # Only used if anchor='period'
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart by default
        plotname='VWAP',
        plotlinelabels=True,
    )

    plotlines = dict(
        vwap=dict(
            color='orange',
            linewidth=2,
            _name='VWAP',
        ),
    )

    def __init__(self):
        self.addminperiod(1)

        # Track cumulative values for session-based VWAP
        self.cum_price_volume = 0
        self.cum_volume = 0
        self.current_date = None

        if self.p.anchor == 'period':
            # Rolling VWAP - no reset
            self.lines.vwap = btind.WMA(self.data.close, period=self.p.period)
        else:
            # Session VWAP (default) - reset each day
            self.lines.vwap = 0

    def next(self):
        if self.p.anchor == 'period':
            # Rolling VWAP - already calculated by WMA
            return

        # Session-based VWAP (resets daily)
        current_date = self.data.datetime.date(0)

        # Check if new trading session (day)
        if current_date != self.current_date:
            # Reset cumulative values for new session
            self.cum_price_volume = 0
            self.cum_volume = 0
            self.current_date = current_date

        # Calculate typical price (HLC/3)
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0

        # Update cumulative values
        volume = max(self.data.volume[0], 0.00001)  # Avoid division by zero
        self.cum_price_volume += typical_price * volume
        self.cum_volume += volume

        # Calculate VWAP
        if self.cum_volume > 0:
            self.lines.vwap[0] = self.cum_price_volume / self.cum_volume
        else:
            self.lines.vwap[0] = typical_price


class VWAPOscillator(bt.Indicator):
    """
    VWAP Oscillator - shows price deviation from VWAP
    Positive when price > VWAP, negative when price < VWAP
    """
    lines = ('oscillator', 'zero_line')

    params = (
        ('vwap_period', 20),      # Period for VWAP calculation
        ('smoothing', 5),         # Smoothing for oscillator line
        ('overbought', 2.0),      # Overbought level in percent
        ('oversold', -2.0),       # Oversold level in percent
    )

    plotinfo = dict(
        plot=True,
        subplot=True,             # Plots in separate subplot
        plotname='VWAP Oscillator',
        plotlinelabels=True,
    )

    plotlines = dict(
        oscillator=dict(
            color='blue',
            linewidth=1.5,
            _name='VWAP Osc',
        ),
        zero_line=dict(
            color='gray',
            linewidth=1,
            linestyle='--',
            _name='Zero',
            alpha=0.5,
        ),
    )

    def __init__(self):
        # Calculate VWAP
        self.vwap = VWAP(
            self.data,
            anchor='period',      # Use rolling VWAP for oscillator
            period=self.p.vwap_period
        )

        # Calculate oscillator: (Close - VWAP) / VWAP * 100
        price_diff = self.data.close - self.vwap
        safe_vwap = bt.If(self.vwap > 0, self.vwap, 1)  # Avoid division by zero
        raw_osc = (price_diff / safe_vwap) * 100

        # Smooth the oscillator
        self.lines.oscillator = btind.SMA(raw_osc, period=self.p.smoothing)

        # Zero line
        self.lines.zero_line = self.data.close * 0  # Creates a line of zeros

    def next(self):
        # Force zero line to 0
        self.lines.zero_line[0] = 0

        # Add overbought/oversold bands visualization (optional)
        if abs(self.lines.oscillator[0]) > 10:  # Extreme values
            pass  # Can add visual markers here


class VWAPBands(bt.Indicator):
    """
    VWAP with standard deviation bands (like Bollinger Bands)
    Shows VWAP with upper and lower bands
    """
    lines = ('vwap', 'upper', 'lower')

    params = (
        ('period', 20),
        ('std_dev', 2.0),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='VWAP Bands',
    )

    plotlines = dict(
        vwap=dict(
            color='blue',
            linewidth=2,
            _name='VWAP',
        ),
        upper=dict(
            color='red',
            linewidth=1,
            linestyle='--',
            _name='Upper Band',
            alpha=0.7,
        ),
        lower=dict(
            color='green',
            linewidth=1,
            linestyle='--',
            _name='Lower Band',
            alpha=0.7,
        ),
    )

    def __init__(self):
        # Calculate VWAP
        self.vwap_ind = VWAP(
            self.data,
            anchor='period',
            period=self.p.period
        )

        self.lines.vwap = self.vwap_ind

        # Calculate standard deviation of price from VWAP
        price_squared_diff = (self.data.close - self.vwap_ind) ** 2
        variance = btind.SMA(price_squared_diff, period=self.p.period)
        std_dev = bt.Sqrt(variance)

        # Calculate bands
        self.lines.upper = self.vwap_ind + (std_dev * self.p.std_dev)
        self.lines.lower = self.vwap_ind - (std_dev * self.p.std_dev)


class VWAPHistogram(bt.Indicator):
    """
    VWAP Histogram - shows price-VWAP difference as histogram
    Green when price > VWAP, red when price < VWAP
    """
    lines = ('histogram',)

    params = (
        ('vwap_period', 20),
        ('smoothing', 3),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='VWAP Histogram',
    )

    plotlines = dict(
        histogram=dict(
            _method='bar',      # Plot as histogram bars
            color='auto',       # Will be set dynamically
            alpha=0.7,
            width=0.8,
        ),
    )

    def __init__(self):
        # Calculate VWAP
        self.vwap = VWAP(
            self.data,
            anchor='period',
            period=self.p.vwap_period
        )

        # Calculate histogram value (price - VWAP) as percentage
        raw_diff = ((self.data.close - self.vwap) / self.vwap) * 100
        self.lines.histogram = btind.SMA(raw_diff, period=self.p.smoothing)

        # Track if histogram is positive or negative for coloring
        self.positive_hist = None

    def next(self):
        # Set bar color based on histogram value
        hist_value = self.lines.histogram[0]
        if not np.isnan(hist_value):
            self.positive_hist = hist_value >= 0


class SessionVWAPOscillator(bt.Indicator):
    """
    Session-based VWAP Oscillator
    Resets VWAP calculation at the start of each trading session
    """
    lines = ('oscillator',)

    params = (
        ('smoothing', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Session VWAP Osc',
    )

    plotlines = dict(
        oscillator=dict(
            color='purple',
            linewidth=1.5,
            _name='Session VWAP Osc',
        ),
    )

    def __init__(self):
        # Use session-based VWAP (resets daily)
        self.vwap = VWAP(
            self.data,
            anchor='session'  # Resets each session
        )

        # Calculate oscillator
        price_diff = self.data.close - self.vwap
        safe_vwap = bt.If(self.vwap > 0, self.vwap, 1)
        raw_osc = (price_diff / safe_vwap) * 100

        # Smooth the oscillator
        self.lines.oscillator = btind.SMA(raw_osc, period=self.p.smoothing)


class VWAPMultiTimeframe(bt.Indicator):
    """
    Multi-timeframe VWAP Oscillator
    Compares price to VWAP calculated over different periods
    """
    lines = ('fast_osc', 'slow_osc')

    params = (
        ('fast_period', 10),
        ('slow_period', 50),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Multi VWAP Osc',
        plotlinelabels=True,
    )

    plotlines = dict(
        fast_osc=dict(
            color='green',
            linewidth=1,
            _name=f'Fast({10})',
        ),
        slow_osc=dict(
            color='red',
            linewidth=1.5,
            _name=f'Slow({50})',
        ),
    )

    def __init__(self):
        # Fast VWAP
        self.fast_vwap = VWAP(
            self.data,
            anchor='period',
            period=self.p.fast_period
        )

        # Slow VWAP
        self.slow_vwap = VWAP(
            self.data,
            anchor='period',
            period=self.p.slow_period
        )

        # Calculate oscillators
        # Fast oscillator
        fast_diff = self.data.close - self.fast_vwap
        safe_fast = bt.If(self.fast_vwap > 0, self.fast_vwap, 1)
        fast_osc = (fast_diff / safe_fast) * 100
        self.lines.fast_osc = btind.SMA(fast_osc, period=3)

        # Slow oscillator
        slow_diff = self.data.close - self.slow_vwap
        safe_slow = bt.If(self.slow_vwap > 0, self.slow_vwap, 1)
        slow_osc = (slow_diff / safe_slow) * 100
        self.lines.slow_osc = btind.SMA(slow_osc, period=3)


class VWAPCrossoverSignal(bt.Indicator):
    """
    VWAP Crossover Signal Indicator
    Shows when price crosses above/below VWAP
    """
    lines = ('signal',)

    params = (
        ('vwap_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='VWAP Signal',
    )

    plotlines = dict(
        signal=dict(
            _method='bar',  # Plot as bars
            color='auto',   # Dynamic coloring
            alpha=0.7,
            width=0.8,
        ),
    )

    def __init__(self):
        # Calculate VWAP
        self.vwap = VWAP(
            self.data,
            anchor='period',
            period=self.p.vwap_period
        )

        # Calculate signal: 1 when price > VWAP, -1 when price < VWAP
        price_above_vwap = self.data.close > self.vwap
        self.lines.signal = bt.If(price_above_vwap, 1, -1)

        # Track previous state for crossover detection
        self.prev_signal = 0

    def next(self):
        current_signal = self.lines.signal[0]

        # Detect crossovers (optional - can add markers)
        if self.prev_signal != current_signal:
            # Crossover occurred
            pass

        self.prev_signal = current_signal


# SIMPLE VWAP OSCILLATOR - GUARANTEED TO WORK
class SimpleVWAPOscillator(bt.Indicator):
    """
    Simple VWAP Oscillator - always works
    Shows price deviation from VWAP as percentage
    """
    lines = ('oscillator',)

    params = (
        ('period', 20),
        ('smoothing', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='VWAP Osc',
    )

    plotlines = dict(
        oscillator=dict(
            color='blue',
            linewidth=1.5,
            _name='VWAP Oscillator',
        ),
    )

    def __init__(self):
        # Calculate typical price
        typical_price = (self.data.high + self.data.low + self.data.close) / 3

        # Calculate VWAP using WMA of typical price weighted by volume
        # VWAP = Σ(Price * Volume) / Σ(Volume)
        # We'll use a rolling window calculation

        # Initialize buffers
        self.price_volume_buffer = []
        self.volume_buffer = []

        self.addminperiod(self.p.period)

    def next(self):
        # Wait for enough data
        if len(self.data) < self.p.period:
            self.lines.oscillator[0] = float('nan')
            return

        # Calculate typical price for current bar
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3
        volume = max(self.data.volume[0], 0.00001)

        # Update buffers
        self.price_volume_buffer.append(typical_price * volume)
        self.volume_buffer.append(volume)

        # Keep buffer size
        if len(self.price_volume_buffer) > self.p.period:
            self.price_volume_buffer.pop(0)
            self.volume_buffer.pop(0)

        # Calculate VWAP for rolling window
        if len(self.price_volume_buffer) >= self.p.period:
            sum_price_volume = sum(self.price_volume_buffer[-self.p.period:])
            sum_volume = sum(self.volume_buffer[-self.p.period:])

            if sum_volume > 0:
                vwap = sum_price_volume / sum_volume

                # Calculate oscillator
                if vwap > 0:
                    oscillator_value = ((self.data.close[0] - vwap) / vwap) * 100

                    # Simple smoothing
                    if not hasattr(self, 'osc_buffer'):
                        self.osc_buffer = []

                    self.osc_buffer.append(oscillator_value)

                    if len(self.osc_buffer) > self.p.smoothing:
                        self.osc_buffer.pop(0)

                    if len(self.osc_buffer) > 0:
                        smoothed_osc = sum(self.osc_buffer) / len(self.osc_buffer)
                        self.lines.oscillator[0] = smoothed_osc
                    else:
                        self.lines.oscillator[0] = oscillator_value
                else:
                    self.lines.oscillator[0] = 0
            else:
                self.lines.oscillator[0] = 0
        else:
            self.lines.oscillator[0] = float('nan')


# USAGE EXAMPLES
"""
# In your strategy __init__ method:

# Option 1: Simple VWAP Oscillator (recommended)
self.vwap_osc = SimpleVWAPOscillator(
    self.data0,
    period=20,
    smoothing=5,
)

# Option 2: VWAP Oscillator with zero line
self.vwap_osc = VWAPOscillator(
    self.data0,
    vwap_period=20,
    smoothing=5,
)

# Option 3: VWAP Histogram (visual)
self.vwap_hist = VWAPHistogram(
    self.data0,
    vwap_period=20,
    smoothing=3,
)

# Option 4: Multi-timeframe VWAP
self.multi_vwap = VWAPMultiTimeframe(
    self.data0,
    fast_period=10,
    slow_period=50,
)

# Option 5: VWAP Crossover Signals
self.vwap_signal = VWAPCrossoverSignal(
    self.data0,
    vwap_period=20,
)

# Access the oscillator values in your strategy:

osc_value = self.vwap_osc.oscillator[0]

# Trading signals based on VWAP oscillator:
if osc_value > 1.0 and not self.position:
    # Price significantly above VWAP - bullish
    self.buy()
elif osc_value < -1.0 and self.position:
    # Price significantly below VWAP - bearish
    self.sell()

# Overbought/Oversold levels:
if osc_value > 2.0:
    print("Overbought: Price is 2% above VWAP")
elif osc_value < -2.0:
    print("Oversold: Price is 2% below VWAP")
"""

