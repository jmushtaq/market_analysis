import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class ForwardEMA(bt.Indicator):
    """
    9-period EMA displaced 5 candles forward on main chart
    """
    lines = ('ema',)

    params = (
        ('period', 9),      # EMA period
        ('displace', 5),    # Forward displacement in candles
    )

    plotinfo = dict(
        plot=True,
        subplot=False,      # Plots on main chart
        plotname='Forward EMA',
        plotlinelabels=True,
        plotymargin=0.05,   # Add margin so line isn't cut off
    )

    plotlines = dict(
        ema=dict(
            color='magenta',
            linewidth=2,
            linestyle='-',
            alpha=0.8,
            _name=f'EMA{9}+{5}',
        ),
    )

    def __init__(self):
        # Calculate the EMA
        self.ema_calc = btind.EMA(self.data.close, period=self.p.period)

        # Add minimum period requirement
        self.addminperiod(self.p.period)

        # Create a buffer to store EMA values
        self.ema_buffer = []

    def next(self):
        # Calculate current EMA value
        current_ema = self.ema_calc[0]

        # Add to buffer
        self.ema_buffer.append(current_ema)

        # Keep buffer size reasonable
        if len(self.ema_buffer) > 100:
            self.ema_buffer.pop(0)

        # If we have enough data for displacement, plot the displaced EMA
        if len(self.ema_buffer) > self.p.displace:
            # Get EMA value from 'displace' bars ago
            displaced_value = self.ema_buffer[-self.p.displace - 1]
            self.lines.ema[0] = displaced_value
        else:
            # Not enough data yet
            self.lines.ema[0] = float('nan')

    def get_plotname(self):
        """Custom plot name showing period and displacement"""
        return f'EMA{self.p.period}+{self.p.displace}'


# SIMPLER VERSION - Direct forward plotting
class SimpleForwardEMA(bt.Indicator):
    """
    Simple version - 9 EMA displaced 5 bars forward
    Always plots on main chart
    """
    lines = ('ema',)

    params = (
        ('period', 9),
        ('displace', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='EMA9+5',
    )

    plotlines = dict(
        ema=dict(
            color='orange',
            linewidth=2,
        ),
    )

    def __init__(self):
        # Create EMA indicator
        self.ema = btind.EMA(self.data.close, period=self.p.period)

        # Buffer for storing EMA values
        self.buffer = []

        # Add minimum period
        self.addminperiod(self.p.period)

    def next(self):
        # Get current EMA value
        ema_value = self.ema[0]

        # Store in buffer
        self.buffer.append(ema_value)

        # Keep buffer size
        if len(self.buffer) > 50:
            self.buffer.pop(0)

        # Plot displaced value if we have enough data
        if len(self.buffer) > self.p.displace:
            # Value from 'displace' bars ago
            self.lines.ema[0] = self.buffer[-self.p.displace - 1]
        else:
            self.lines.ema[0] = float('nan')


# EVEN SIMPLER - Using plotdelay (negative for forward plotting)
class PlotForwardEMA(bt.Indicator):
    """
    Uses Backtrader's plotdelay for forward plotting
    Note: plotdelay with negative values plots forward
    """
    lines = ('ema',)

    params = (
        ('period', 9),
        ('displace', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname=f'EMA9 Forward',
        plotdelay=-5,  # Negative value = forward plotting
    )

    plotlines = dict(
        ema=dict(
            color='yellow',
            linewidth=2,
            _name='EMA9+5',
        ),
    )

    def __init__(self):
        self.ema = btind.EMA(self.data.close, period=self.p.period)
        self.addminperiod(self.p.period)

    def next(self):
        self.lines.ema[0] = self.ema[0]


# DIRECT CALCULATION WITH FORWARD SHIFT
class DirectForwardEMA(bt.Indicator):
    """
    Direct calculation with forward displacement
    Most reliable version
    """
    lines = ('ema',)

    params = (
        ('period', 9),
        ('displace', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Forward EMA',
    )

    plotlines = dict(
        ema=dict(
            color='cyan',
            linewidth=2,
            _plotskip=False,
            _name='EMA+5',
        ),
    )

    def __init__(self):
        self.addminperiod(self.p.period + self.p.displace)

        # For EMA calculation
        self.alpha = 2.0 / (self.p.period + 1)
        self.ema_values = []  # Store calculated EMA values

    def next(self):
        # Calculate EMA using direct formula
        if len(self.data) < self.p.period:
            self.lines.ema[0] = float('nan')
            return

        # Calculate current EMA
        if len(self.ema_values) == 0:
            # Initialize with SMA
            sma = sum(self.data.close.get(size=self.p.period, ago=0)) / self.p.period
            current_ema = sma
        else:
            # Use EMA formula
            prev_ema = self.ema_values[-1]
            current_ema = self.alpha * self.data.close[0] + (1 - self.alpha) * prev_ema

        # Store current EMA
        self.ema_values.append(current_ema)

        # Keep only recent values
        if len(self.ema_values) > 100:
            self.ema_values.pop(0)

        # Output displaced value
        if len(self.ema_values) > self.p.displace:
            # Get value from 'displace' bars ago
            self.lines.ema[0] = self.ema_values[-self.p.displace - 1]
        else:
            self.lines.ema[0] = float('nan')


# CONFIGURABLE VERSION WITH CUSTOM COLORS
class ConfigurableForwardEMA(bt.Indicator):
    """
    Fully configurable forward EMA with custom colors
    """
    lines = ('ema',)

    params = (
        ('period', 9),
        ('displace', 5),
        ('color', 'magenta'),
        ('linewidth', 2),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='',
        plotlinelabels=True,
    )

    def _plotinit(self):
        # Dynamic plotname based on parameters
        self.plotinfo.plotname = f'EMA{self.p.period}+{self.p.displace}'

        # Set plotlines dynamically
        self.plotlines.ema.color = self.p.color
        self.plotlines.ema.linewidth = self.p.linewidth
        self.plotlines.ema._name = f'EMA{self.p.period}+{self.p.displace}'

    def __init__(self):
        self._plotinit()  # Initialize plot settings

        # Create EMA
        self.ema = btind.EMA(self.data.close, period=self.p.period)

        # Buffer for displacement
        self.buffer = []

        # Minimum period
        self.addminperiod(self.p.period + self.p.displace)

    def next(self):
        # Get EMA value
        ema_val = self.ema[0]

        # Store in buffer
        self.buffer.append(ema_val)

        # Keep buffer manageable
        if len(self.buffer) > 100:
            self.buffer.pop(0)

        # Output displaced value
        if len(self.buffer) > self.p.displace:
            self.lines.ema[0] = self.buffer[-self.p.displace - 1]
        else:
            self.lines.ema[0] = float('nan')


# USAGE EXAMPLES
"""
# In your strategy __init__ method:

# Option 1: Basic 9 EMA displaced 5 bars
self.forward_ema = ForwardEMA(
    self.data0,  # or self.data for main data feed
    period=9,
    displace=5,
)

# Option 2: Configurable with custom color
self.forward_ema = ConfigurableForwardEMA(
    self.data0,
    period=9,
    displace=5,
    color='magenta',
    linewidth=2,
)

# Option 3: Simple version (most reliable)
self.forward_ema = SimpleForwardEMA(
    self.data0,
    period=9,
    displace=5,
)

# Access the EMA value in your next() method:
ema_value = self.forward_ema.ema[0]

if not np.isnan(ema_value):
    current_price = self.data.close[0]

    # Example trading logic
    if current_price > ema_value and not self.position:
        # Buy signal
        self.buy()
    elif current_price < ema_value and self.position:
        # Sell signal
        self.sell()
"""

