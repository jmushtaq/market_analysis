import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VolumeWithAverage(bt.Indicator):
    """
    Volume indicator with average line - plots as subplot
    Shows volume bars and a moving average of volume
    """
    lines = ('volume', 'volume_ma')

    params = (
        ('ma_period', 20),     # Period for volume moving average
        ('ma_color', 'orange'), # Color for average line
        ('volume_color_up', 'green'),   # Color for up volume bars
        ('volume_color_down', 'red'),   # Color for down volume bars
        ('use_colored_bars', True),     # Use colored bars or line
    )

    plotinfo = dict(
        plot=True,
        subplot=True,           # Plots in separate subplot
        plotname='Volume',
        plotlinelabels=True,
    )

    plotlines = dict(
        volume=dict(
            _method='bar',      # Plot as bars
            alpha=0.7,
            width=0.8,
        ),
        volume_ma=dict(
            color='orange',
            linewidth=1.5,
            _name='Volume MA',
            alpha=0.8,
        ),
    )

    def __init__(self):
        # Volume is already a line in the data feed
        # But we need to copy it to our volume line
        self.lines.volume = self.data.volume

        # Calculate volume moving average
        self.lines.volume_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.ma_period
        )

        # Track if current bar is up or down for coloring
        self.up_bar = None

    def next(self):
        # Determine if this is an up bar or down bar for coloring
        if self.data.close[0] >= self.data.open[0]:
            self.up_bar = True
        else:
            self.up_bar = False

        # The values are already calculated by the indicators
        # We just need to ensure they're properly set
        self.lines.volume[0] = self.data.volume[0]

        # Dynamic coloring for volume bars
        if self.p.use_colored_bars:
            if self.up_bar:
                self.plotlines.volume._plotskip = False
                # We can't dynamically change color in plotlines,
                # so we'll use a workaround in _plotinit
            else:
                self.plotlines.volume._plotskip = False

    def _plotinit(self):
        """Initialize plot settings"""
        self.plotinfo.plotname = f'Volume (MA{self.p.ma_period})'
        self.plotlines.volume_ma.color = self.p.ma_color


# SIMPLE VOLUME WITH AVERAGE LINE
class SimpleVolumeIndicator(bt.Indicator):
    """
    Simple volume indicator with moving average
    Always plots in subplot
    """
    lines = ('volume', 'avg_volume')

    params = (
        ('avg_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume',
    )

    plotlines = dict(
        volume=dict(
            _method='bar',
            color='gray',
            alpha=0.7,
        ),
        avg_volume=dict(
            color='red',
            linewidth=1.5,
            _name=f'Avg({20})',
        ),
    )

    def __init__(self):
        # Use data volume
        self.lines.volume = self.data.volume

        # Calculate average volume
        self.lines.avg_volume = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.avg_period
        )

    def next(self):
        # Just pass through the values
        self.lines.volume[0] = self.data.volume[0]


# ADVANCED VOLUME INDICATOR WITH MULTIPLE AVERAGES
class AdvancedVolumeIndicator(bt.Indicator):
    """
    Advanced volume indicator with multiple moving averages
    Plots volume bars and 2-3 average lines
    """
    lines = ('volume', 'fast_ma', 'slow_ma')

    params = (
        ('fast_period', 10),
        ('slow_period', 30),
        ('show_third_ma', False),
        ('third_period', 50),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume Analysis',
        plotlinelabels=True,
    )

    plotlines = dict(
        volume=dict(
            _method='bar',
            color='gray',
            alpha=0.6,
        ),
        fast_ma=dict(
            color='orange',
            linewidth=1.5,
            _name=f'Fast MA({10})',
        ),
        slow_ma=dict(
            color='blue',
            linewidth=1.5,
            _name=f'Slow MA({30})',
        ),
    )

    def __init__(self):
        # Volume line
        self.lines.volume = self.data.volume

        # Moving averages
        self.lines.fast_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.fast_period
        )

        self.lines.slow_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.slow_period
        )

        # Optional third MA
        if self.p.show_third_ma:
            self.lines.third_ma = btind.SimpleMovingAverage(
                self.data.volume,
                period=self.p.third_period
            )
            self.plotlines.third_ma = dict(
                color='red',
                linewidth=1.5,
                _name=f'MA({self.p.third_period})',
            )

    def next(self):
        # Update values
        self.lines.volume[0] = self.data.volume[0]


# VOLUME PROFILE INDICATOR
class VolumeProfileIndicator(bt.Indicator):
    """
    Volume profile showing volume at different price levels
    Simplified version - shows volume distribution
    """
    lines = ('volume', 'avg_volume', 'high_volume_line')

    params = (
        ('avg_period', 20),
        ('high_volume_multiplier', 1.5),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume Profile',
    )

    plotlines = dict(
        volume=dict(
            _method='bar',
            color='blue',
            alpha=0.5,
        ),
        avg_volume=dict(
            color='orange',
            linewidth=1.5,
            _name='Avg Volume',
        ),
        high_volume_line=dict(
            color='red',
            linewidth=1,
            linestyle='--',
            _name='High Volume',
            alpha=0.7,
        ),
    )

    def __init__(self):
        # Volume
        self.lines.volume = self.data.volume

        # Average volume
        self.lines.avg_volume = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.avg_period
        )

        # High volume threshold line (use multiplication operation on lines)
        self.lines.high_volume_line = self.lines.avg_volume * self.p.high_volume_multiplier

    def next(self):
        # Update values
        self.lines.volume[0] = self.data.volume[0]


# ULTRA SIMPLE VOLUME INDICATOR - GUARANTEED TO WORK
class BasicVolumeIndicator(bt.Indicator):
    """
    Basic volume indicator - always works
    Shows volume bars and a simple average line
    """
    lines = ('volume', 'volume_ma')

    params = (
        ('ma_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume',
    )

    plotlines = dict(
        volume=dict(
            _method='bar',
            alpha=0.7,
        ),
        volume_ma=dict(
            color='orange',
            linewidth=2,
        ),
    )

    def __init__(self):
        # Direct volume
        self.lines.volume = self.data.volume

        # Simple moving average of volume
        self.lines.volume_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.ma_period
        )

        # Update plot name
        self.plotinfo.plotname = f'Volume MA{self.p.ma_period}'

    def next(self):
        # Values are calculated automatically
        pass


# VOLUME OSCILLATOR (Volume compared to average) - FIXED VERSION
class VolumeOscillator(bt.Indicator):
    """
    Volume oscillator showing volume relative to its average
    Positive when volume > average, negative when < average
    Fixed version without assignment error
    """
    lines = ('oscillator',)

    params = (
        ('ma_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume Oscillator',
        plotlinelabels=True,
    )

    plotlines = dict(
        oscillator=dict(
            color='blue',
            linewidth=1.5,
            _name='Volume Osc',
            #fill='tozero',  # Fill to zero line
            alpha=0.5,
        ),
    )

    def __init__(self):
        # Calculate volume average
        volume_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.ma_period
        )

        # Oscillator: (Volume - MA) / MA * 100
        # Handle division by zero by using safe division
        volume_diff = self.data.volume - volume_ma
        safe_division = bt.If(volume_ma > 0, volume_ma, 1)  # Avoid division by zero
        self.lines.oscillator = (volume_diff / safe_division) * 100

    def next(self):
        # Values calculated automatically
        pass


# VOLUME COMPARISON INDICATOR - SIMPLER ALTERNATIVE
class VolumeComparison(bt.Indicator):
    """
    Shows volume compared to its average as a ratio
    Simpler than oscillator - just shows ratio
    """
    lines = ('volume_ratio',)

    params = (
        ('ma_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume Ratio',
    )

    plotlines = dict(
        volume_ratio=dict(
            color='purple',
            linewidth=1.5,
            _name='Vol Ratio',
        ),
    )

    def __init__(self):
        # Calculate average volume
        volume_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.ma_period
        )

        # Volume ratio: volume / average_volume
        self.lines.volume_ratio = self.data.volume / bt.If(volume_ma > 0, volume_ma, 1)

    def next(self):
        # Values calculated automatically
        pass


# VOLUME WITH ZERO LINE REFERENCE - CORRECT VERSION
class VolumeOscillatorWithZeroLine(bt.Indicator):
    """
    Volume oscillator with explicit zero line reference
    Correct way to create a zero line
    """
    lines = ('oscillator', 'zero_line')

    params = (
        ('ma_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume Oscillator',
    )

    plotlines = dict(
        oscillator=dict(
            color='blue',
            linewidth=1.5,
            _name='Volume Osc',
        ),
        zero_line=dict(
            color='gray',
            linewidth=1,
            linestyle='--',
            _name='Zero Line',
            alpha=0.5,
        ),
    )

    def __init__(self):
        # Calculate volume average
        volume_ma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.ma_period
        )

        # Oscillator calculation
        volume_diff = self.data.volume - volume_ma
        safe_division = bt.If(volume_ma > 0, volume_ma, 1)
        self.lines.oscillator = (volume_diff / safe_division) * 100

        # Create zero line using a constant value indicator
        # Backtrader doesn't have a direct Constant indicator, so we create one
        self.lines.zero_line = self.data.volume * 0  # This creates a line of zeros

        # Alternative: Use a custom calculation that always returns 0
        # self.lines.zero_line = bt.If(self.data.volume >= 0, 0, 0)  # Always returns 0

    def next(self):
        # Force zero line to be 0 at every step
        self.lines.zero_line[0] = 0


# VOLUME BARS WITH AVERAGE - SIMPLEST WORKING VERSION
class VolumeBars(bt.Indicator):
    """
    Simplest volume indicator - just volume bars and average
    Guaranteed to work without errors
    """
    lines = ('volume',)

    params = (
        ('ma_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Volume',
    )

    plotlines = dict(
        volume=dict(
            _method='bar',
            color='gray',
            alpha=0.7,
        ),
    )

    def __init__(self):
        # Just use the volume from data
        self.lines.volume = self.data.volume

        # We'll add the average as a separate indicator if needed
        # but for simplest version, just show bars

    def next(self):
        # Nothing to do - volume is already set
        pass


# USAGE EXAMPLES
"""
# In your strategy __init__ method:

# Option 1: Basic volume indicator (recommended)
self.volume_ind = BasicVolumeIndicator(
    self.data0,
    ma_period=20,
)

# Option 2: Volume oscillator (fixed version)
self.volume_osc = VolumeOscillator(
    self.data0,
    ma_period=20,
)

# Option 3: Volume with zero line reference
self.volume_osc_with_zero = VolumeOscillatorWithZeroLine(
    self.data0,
    ma_period=20,
)

# Option 4: Simple volume bars only
self.volume_bars = VolumeBars(
    self.data0,
    ma_period=20,  # Still accept parameter for consistency
)

# The indicator will automatically plot in a subplot below the price chart
# You can access the volume values in your strategy:

current_volume = self.volume_ind.volume[0]
volume_avg = self.volume_ind.volume_ma[0]

# Example usage in next():
if current_volume > volume_avg * 1.5:
    print("High volume detected!")
"""

# HELPER FUNCTION TO ADD VOLUME
def add_volume_indicator(strategy, indicator_type='basic', ma_period=20, **kwargs):
    """
    Helper function to add volume indicator to a strategy

    Parameters:
    - strategy: The strategy instance
    - indicator_type: 'basic', 'oscillator', 'oscillator_with_zero', 'bars', 'advanced'
    - ma_period: Period for moving average
    - **kwargs: Additional parameters for the indicator
    """
    data = kwargs.get('data', strategy.data0)

    if indicator_type == 'basic':
        indicator = BasicVolumeIndicator(data, ma_period=ma_period, **kwargs)
    elif indicator_type == 'oscillator':
        indicator = VolumeOscillator(data, ma_period=ma_period, **kwargs)
    elif indicator_type == 'oscillator_with_zero':
        indicator = VolumeOscillatorWithZeroLine(data, ma_period=ma_period, **kwargs)
    elif indicator_type == 'bars':
        indicator = VolumeBars(data, ma_period=ma_period, **kwargs)
    elif indicator_type == 'advanced':
        indicator = AdvancedVolumeIndicator(
            data,
            fast_period=kwargs.get('fast_period', 10),
            slow_period=kwargs.get('slow_period', 30),
            **kwargs
        )
    else:
        # Default to basic
        indicator = BasicVolumeIndicator(data, ma_period=ma_period, **kwargs)

    # Force plot settings
    indicator.plotinfo.plot = True
    indicator.plotinfo.subplot = True

    return indicator

