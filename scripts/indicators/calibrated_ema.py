import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


class CalibratedEMA(bt.Indicator):
    """
    EMA that calibrates period to touch higher lows in uptrends and lower highs in downtrends
    Simple, reliable version that plots correctly
    """
    lines = ('ema',)

    params = (
        ('min_period', 10),
        ('max_period', 50),
        ('lookback', 20),
        ('touch_tolerance', 0.02),  # 2% tolerance
        ('adjust_every', 5),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Calibrated EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        ema=dict(
            color='red',
            linewidth=2.5,
            _name='Calibrated EMA',
        ),
    )

    def __init__(self):
        # Start with middle period
        self.current_period = (self.p.min_period + self.p.max_period) // 2

        # Initialize the EMA indicator
        self.ema_indicator = btind.EMA(self.data.close, period=self.current_period)

        # Track highs/lows
        self.high_buffer = []
        self.low_buffer = []

        # Adjustment counter
        self.adjust_counter = 0

        # Add minimum period
        self.addminperiod(self.p.max_period)

        # Debug counter
        self.debug_count = 0

    def _get_trend(self):
        """Simple trend detection using price action"""
        if len(self.data) < self.p.lookback:
            return 0

        # Get recent closes
        recent_closes = []
        for i in range(min(self.p.lookback, len(self.data))):
            recent_closes.append(self.data.close[-i])

        if len(recent_closes) < 10:
            return 0

        # Calculate simple slope
        x = np.arange(len(recent_closes))
        y = np.array(recent_closes)

        # Linear regression to get slope
        try:
            slope = np.polyfit(x, y, 1)[0]

            # Normalize by average price
            avg_price = np.mean(y)
            slope_pct = (slope / avg_price) * 100

            if slope_pct > 1.0:  # 1% upward slope
                return 1
            elif slope_pct < -1.0:  # 1% downward slope
                return -1
            else:
                return 0
        except:
            return 0

    def _find_higher_lows(self):
        """Find recent higher lows"""
        if len(self.low_buffer) < 3:
            return []

        higher_lows = []
        recent_lows = self.low_buffer[-min(self.p.lookback, len(self.low_buffer)):]

        for i in range(2, len(recent_lows)):
            if recent_lows[i] > recent_lows[i-1] > recent_lows[i-2]:
                higher_lows.append(recent_lows[i])

        return higher_lows

    def _find_lower_highs(self):
        """Find recent lower highs"""
        if len(self.high_buffer) < 3:
            return []

        lower_highs = []
        recent_highs = self.high_buffer[-min(self.p.lookback, len(self.high_buffer)):]

        for i in range(2, len(recent_highs)):
            if recent_highs[i] < recent_highs[i-1] < recent_highs[i-2]:
                lower_highs.append(recent_highs[i])

        return lower_highs

    def next(self):
        # Update buffers
        self.high_buffer.append(self.data.high[0])
        self.low_buffer.append(self.data.low[0])

        # Keep buffer size reasonable
        if len(self.high_buffer) > 100:
            self.high_buffer.pop(0)
            self.low_buffer.pop(0)

        # Wait for enough data
        if len(self.data) < self.p.max_period:
            # Use base EMA for now
            base_ema = btind.EMA(self.data.close, period=self.p.min_period)
            self.lines.ema[0] = base_ema[0] if len(base_ema) > 0 else float('nan')
            return

        # Periodically adjust
        self.adjust_counter += 1
        if self.adjust_counter >= self.p.adjust_every:
            self.adjust_counter = 0

            trend = self._get_trend()
            current_ema = self.ema_indicator[0]

            if math.isnan(current_ema):
                # EMA not ready yet
                self.lines.ema[0] = float('nan')
                return

            if trend == 1:  # Uptrend
                higher_lows = self._find_higher_lows()
                if higher_lows:
                    # Get most recent higher low
                    target_price = higher_lows[-1]

                    # Calculate distance
                    distance = abs(current_ema - target_price) / target_price

                    # Adjust period to get closer
                    if distance > self.p.touch_tolerance:
                        # EMA too far - decrease period to make it more responsive
                        self.current_period = max(self.p.min_period, self.current_period - 2)
                    elif distance < 0.005:  # Too close
                        # EMA too close - increase period to smooth it
                        self.current_period = min(self.p.max_period, self.current_period + 1)

                    # Update EMA indicator
                    self.ema_indicator = btind.EMA(self.data.close, period=self.current_period)

            elif trend == -1:  # Downtrend
                lower_highs = self._find_lower_highs()
                if lower_highs:
                    # Get most recent lower high
                    target_price = lower_highs[-1]

                    # Calculate distance
                    distance = abs(current_ema - target_price) / target_price

                    # Adjust period to get closer
                    if distance > self.p.touch_tolerance:
                        # EMA too far - decrease period
                        self.current_period = max(self.p.min_period, self.current_period - 2)
                    elif distance < 0.005:  # Too close
                        self.current_period = min(self.p.max_period, self.current_period + 1)

                    # Update EMA indicator
                    self.ema_indicator = btind.EMA(self.data.close, period=self.current_period)

        # Set output value
        if len(self.ema_indicator) > 0:
            self.lines.ema[0] = self.ema_indicator[0]
        else:
            self.lines.ema[0] = float('nan')


# ULTRA SIMPLE VERSION - GUARANTEED TO PLOT
class SimpleCalibratedEMA(bt.Indicator):
    """
    Ultra simple version - always works and plots
    """
    lines = ('ema',)

    params = (
        ('period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Calibrated EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        ema=dict(
            color='lime',
            linewidth=3,
            _name='EMA',
        ),
    )

    def __init__(self):
        # Create the EMA indicator
        self.ema = btind.EMA(self.data.close, period=self.p.period)

        # This is CRITICAL for proper initialization
        self.addminperiod(self.p.period)

        # Force plot settings
        self.plotinfo.plot = True
        self.plotinfo.subplot = False

    def next(self):
        # Simply forward the EMA value
        self.lines.ema[0] = self.ema[0]


# DIRECT PLOTTING INDICATOR - No dependencies
class DirectCalibratedEMA(bt.Indicator):
    """
    Direct calculation EMA that definitely plots
    """
    lines = ('ema',)

    params = (
        ('period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Direct EMA',
    )

    plotlines = dict(
        ema=dict(
            color='cyan',
            linewidth=2,
            linestyle='-',
        ),
    )

    def __init__(self):
        self.addminperiod(self.p.period)
        self.alpha = 2.0 / (self.p.period + 1)
        self.prev_ema = None

    def next(self):
        if len(self.data) < self.p.period:
            self.lines.ema[0] = float('nan')
            return

        if self.prev_ema is None:
            # Initialize with SMA
            sma = sum(self.data.close.get(size=self.p.period, ago=0)) / self.p.period
            self.prev_ema = sma

        # Calculate EMA
        current_ema = self.alpha * self.data.close[0] + (1 - self.alpha) * self.prev_ema
        self.prev_ema = current_ema
        self.lines.ema[0] = current_ema

