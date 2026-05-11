import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VWAPDeviation(bt.Indicator):
    """
    VWAP Deviation Indicator

    Measures how far the price (configurable OHLC or mid) is above/below VWAP.
    Outputs a signal line centered around zero with scale -100 to +100.

    Positive values: Price above VWAP
    Negative values: Price below VWAP

    Scale:
    +100: Price is 100% above VWAP (or capped)
    -100: Price is 100% below VWAP (or capped)
    0: Price equals VWAP
    """

    lines = ('deviation', 'signal', 'zero_line')

    params = (
        ('vwap_line', None),  # The VWAP line from another indicator
        ('price_source', 'close'),  # 'close', 'open', 'high', 'low', 'mid', 'hl2', 'hlc3', 'ohlc4'
        ('smooth_period', 3),  # Smoothing period for the signal line
        ('cap_at_100', True),  # Cap deviation at ±100%
        ('show_zero_line', True),  # Show zero reference line
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='VWAP Deviation',
        plotymargin=0.1,
    )

    plotlines = dict(
        deviation=dict(
            color='gray',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,  # Hidden by default
        ),
        signal=dict(
            color='blue',
            linewidth=2,
            alpha=0.8,
        ),
        zero_line=dict(
            color='black',
            linewidth=1,
            alpha=0.3,
            linestyle='--',
            _plotskip=lambda self: not self.params.show_zero_line,
        ),
    )

    def __init__(self):
        # Validate VWAP line
        if self.p.vwap_line is None:
            raise ValueError("vwap_line parameter must be provided (e.g., from AnchoredVWAP indicator)")

        # Store the VWAP line
        self.vwap = self.p.vwap_line

        # Set price source
        if self.p.price_source == 'close':
            self.price = self.data.close
        elif self.p.price_source == 'open':
            self.price = self.data.open
        elif self.p.price_source == 'high':
            self.price = self.data.high
        elif self.p.price_source == 'low':
            self.price = self.data.low
        elif self.p.price_source == 'mid':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hl2':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hlc3':
            self.price = (self.data.high + self.data.low + self.data.close) / 3
        elif self.p.price_source == 'ohlc4':
            self.price = (self.data.open + self.data.high + self.data.low + self.data.close) / 4
        else:
            raise ValueError(f"Invalid price_source: {self.p.price_source}")

        # Create a simple zero line indicator
        # We'll handle this in next() method instead of using Constant
        # The zero_line will be populated in next() method

        # Add smoothing if requested - FIXED: Use a separate line for smoothed values
        self.smoothed_signal = None
        if self.p.smooth_period > 1:
            # We'll handle smoothing manually in next()
            self.smooth_buffer = []

    def _calculate_deviation(self):
        """Calculate percentage deviation from VWAP."""
        vwap_val = self.vwap[0]
        price_val = self.price[0]

        # Check for valid values
        if np.isnan(vwap_val) or np.isnan(price_val) or vwap_val == 0:
            return float('nan')

        # Calculate percentage deviation
        deviation = ((price_val - vwap_val) / vwap_val) * 100

        # Cap at ±100% if requested
        if self.p.cap_at_100:
            deviation = max(-100, min(100, deviation))

        return deviation

    def next(self):
        # Calculate raw deviation
        deviation = self._calculate_deviation()

        # Set deviation line
        self.lines.deviation[0] = deviation

        # Handle smoothing manually if requested
        if self.p.smooth_period > 1:
            # Initialize buffer if needed
            if not hasattr(self, 'smooth_buffer'):
                self.smooth_buffer = []

            # Add current deviation to buffer
            if not np.isnan(deviation):
                self.smooth_buffer.append(deviation)

            # Keep only last N values
            if len(self.smooth_buffer) > self.p.smooth_period:
                self.smooth_buffer.pop(0)

            # Calculate smoothed signal
            if len(self.smooth_buffer) > 0:
                signal = np.mean(self.smooth_buffer)
                self.lines.signal[0] = signal
            else:
                self.lines.signal[0] = deviation
        else:
            # No smoothing, use raw deviation
            self.lines.signal[0] = deviation

        # Set zero line (always 0)
        self.lines.zero_line[0] = 0

        # Color the signal line based on value
        if not np.isnan(deviation):
            if deviation > 5:
                self.plotlines.signal.color = 'green'
            elif deviation < -5:
                self.plotlines.signal.color = 'red'
            else:
                self.plotlines.signal.color = 'blue'

    def get_deviation_info(self):
        """Get detailed deviation information."""
        vwap_val = self.vwap[0] if len(self.vwap) > 0 else float('nan')
        price_val = self.price[0] if len(self.price) > 0 else float('nan')
        deviation = self.lines.deviation[0]
        signal = self.lines.signal[0]

        info = {
            'vwap': vwap_val,
            'price': price_val,
            'price_source': self.p.price_source,
            'deviation_raw': deviation,
            'deviation_signal': signal,
            'above_vwap': signal > 0 if not np.isnan(signal) else False,
            'below_vwap': signal < 0 if not np.isnan(signal) else False,
            'at_vwap': abs(signal) < 0.1 if not np.isnan(signal) else False,
            'deviation_strength': self._get_strength_level(signal),
        }

        return info

    def _get_strength_level(self, deviation):
        """Classify deviation strength."""
        if np.isnan(deviation):
            return 'unknown'

        abs_dev = abs(deviation)

        if abs_dev < 1:
            return 'weak'
        elif abs_dev < 3:
            return 'moderate'
        elif abs_dev < 10:
            return 'strong'
        else:
            return 'extreme'


# Simplified version with proper Backtrader pattern
class SimpleVWAPDeviation(bt.Indicator):
    """
    Simple VWAP Deviation indicator using Backtrader's proper patterns
    """
    lines = ('signal', 'zero_line')

    params = (
        ('vwap_line', None),
        ('price_source', 'close'),
        ('smooth_period', 3),
        ('cap_at_100', True),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='VWAP Deviation',
        plotymargin=0.1,
    )

    plotlines = dict(
        signal=dict(
            color='blue',
            linewidth=2,
            alpha=0.8,
        ),
        zero_line=dict(
            color='black',
            linewidth=1,
            alpha=0.3,
            linestyle='--',
        ),
    )

    def __init__(self):
        # Validate VWAP line
        if self.p.vwap_line is None:
            raise ValueError("vwap_line parameter must be provided")

        # Store VWAP line
        self.vwap = self.p.vwap_line

        # Set price source
        if self.p.price_source == 'close':
            self.price = self.data.close
        elif self.p.price_source == 'open':
            self.price = self.data.open
        elif self.p.price_source == 'high':
            self.price = self.data.high
        elif self.p.price_source == 'low':
            self.price = self.data.low
        elif self.p.price_source == 'mid':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hl2':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hlc3':
            self.price = (self.data.high + self.data.low + self.data.close) / 3
        elif self.p.price_source == 'ohlc4':
            self.price = (self.data.open + self.data.high + self.data.low + self.data.close) / 4
        else:
            raise ValueError(f"Invalid price_source: {self.p.price_source}")

        # For horizontal reference lines in plot
        self.plotinfo.plothlines = [-100, -50, -20, -5, 0, 5, 20, 50, 100]

        # Buffer for smoothing
        self.smooth_buffer = []

    def next(self):
        # Get current values
        vwap_val = self.vwap[0]
        price_val = self.price[0]

        # Calculate deviation
        if np.isnan(vwap_val) or np.isnan(price_val) or vwap_val == 0:
            deviation = float('nan')
        else:
            deviation = ((price_val - vwap_val) / vwap_val) * 100
            if self.p.cap_at_100:
                deviation = max(-100, min(100, deviation))

        # Handle smoothing
        if self.p.smooth_period > 1:
            if not np.isnan(deviation):
                self.smooth_buffer.append(deviation)

            # Keep buffer size limited
            if len(self.smooth_buffer) > self.p.smooth_period:
                self.smooth_buffer.pop(0)

            # Calculate smoothed value
            if len(self.smooth_buffer) > 0:
                signal = np.mean(self.smooth_buffer)
            else:
                signal = deviation
        else:
            signal = deviation

        # Set signal line
        self.lines.signal[0] = signal

        # Set zero line
        self.lines.zero_line[0] = 0

        # Color coding
        if not np.isnan(signal):
            if signal > 5:
                self.plotlines.signal.color = 'green'
            elif signal < -5:
                self.plotlines.signal.color = 'red'
            else:
                self.plotlines.signal.color = 'blue'


# Usage example that works with your existing code
def create_vwap_deviation_indicator(strategy, vwap_indicator, price_source='close', smooth_period=3):
    """
    Helper function to create VWAP deviation indicator correctly
    """
    return SimpleVWAPDeviation(
        strategy.data0,
        vwap_line=vwap_indicator.lines.vwap,
        price_source=price_source,
        smooth_period=smooth_period,
        cap_at_100=True,
    )


# Your existing AnchoredVWAP implementation
class AnchoredVWAP(bt.Indicator):
    """
    Your existing AnchoredVWAP implementation
    """
    lines = ('vwap',)

    params = (
        ('anchor', 'session'),
    )

    def __init__(self):
        # Your existing implementation
        # This is just a placeholder - use your actual code
        self.lines.vwap = btind.ExponentialMovingAverage(self.data.close, period=20)

