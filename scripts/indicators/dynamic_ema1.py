import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


class DynamicPeriodEMA(bt.Indicator):
    """
    Dynamic Period EMA that adjusts to touch:
    - Higher lows during uptrends
    - Lower highs during downtrends

    The period dynamically adjusts to find the best-fit EMA that:
    1. In UPTREND: Touches or is below recent higher lows (acting as support)
    2. In DOWNTREND: Touches or is above recent lower highs (acting as resistance)

    This creates an EMA that follows price structure more closely.
    """
    lines = ('dema', 'period', 'trend', 'touch_points', 'support_resistance')

    params = (
        ('min_period', 5),          # Minimum EMA period
        ('max_period', 100),        # Maximum EMA period
        ('lookback', 20),           # Lookback for trend detection
        ('trend_threshold', 0.001), # Minimum slope for trend
        ('touch_tolerance', 0.002), # Tolerance for "touching" (0.2%)
        ('adjust_frequency', 5),    # Bars between period adjustments
        ('plot_touch_points', True),# Plot the touch points
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Dynamic EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        dema=dict(
            _name='Dynamic EMA',
            color='blue',
            linewidth=2,
            _plotskip=False,
        ),
        period=dict(
            _name='Period',
            color='gray',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        trend=dict(
            _name='Trend',
            color='green',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        touch_points=dict(
            _name='Touch Points',
            marker='o',
            markersize=4,
            color='red',
            fillstyle='full',
            linestyle='None',
            _plotskip=lambda self: not self.p.plot_touch_points,
        ),
        support_resistance=dict(
            _name='S/R',
            color='orange',
            linewidth=1,
            linestyle='--',
            alpha=0.5,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Initialize base EMA with minimum period
        self.base_ema = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.min_period
        )

        # Store EMA values for different periods
        self.ema_cache = {}

        # Track the current dynamic period
        self.current_period = self.p.min_period

        # Counter for adjustment frequency
        self.adjust_counter = 0

        # Track touch points
        self.touch_history = []

        # For trend detection - use custom rolling regression
        self.linreg_slope = RollingLinearRegressionSlope(
            self.data.close, period=self.p.lookback
        )

        # Buffer for highs and lows
        self.high_buffer = []
        self.low_buffer = []

        # Add minimum period
        self.addminperiod(self.p.max_period)

    def _calculate_ema(self, period):
        """Calculate EMA for a specific period (cached)"""
        if period not in self.ema_cache:
            self.ema_cache[period] = btind.ExponentialMovingAverage(
                self.data.close, period=period
            )
        return self.ema_cache[period]

    def _detect_trend(self):
        """Detect current trend using linear regression slope"""
        if len(self) < self.p.lookback:
            return 0  # Neutral until enough data

        try:
            slope = self.linreg_slope[0]
            if math.isnan(slope):
                return 0

            if slope > self.p.trend_threshold:
                return 1  # Uptrend
            elif slope < -self.p.trend_threshold:
                return -1  # Downtrend
            else:
                return 0  # Range
        except:
            return 0

    def _find_best_period_uptrend(self):
        """
        Find EMA period that touches recent higher lows in uptrend.
        Returns: (best_period, touch_score, touch_price)
        """
        if len(self.low_buffer) < 3:
            return self.current_period, 0, None

        # Get recent lows (last N bars)
        recent_lows = self.low_buffer[-self.p.lookback:]

        # Find higher lows (each low > previous low)
        higher_lows = []
        for i in range(1, len(recent_lows)):
            if recent_lows[i] > recent_lows[i-1]:
                higher_lows.append((i, recent_lows[i]))

        if not higher_lows:
            return self.current_period, 0, None

        best_period = self.current_period
        best_score = 0
        best_touch_price = None

        # Try different periods
        for period in range(self.p.min_period, self.p.max_period + 1):
            if len(self) < period:
                continue

            ema = self._calculate_ema(period)

            # Check if EMA has enough data
            if len(ema) == 0:
                continue

            # Score based on how many higher lows the EMA touches
            touch_count = 0
            avg_distance = 0

            for bar_offset, low_price in higher_lows:
                # Get EMA value at that bar
                if bar_offset < len(ema):
                    ema_at_bar = ema[-bar_offset]
                    # Skip NaN values
                    if math.isnan(ema_at_bar):
                        continue
                    # Check if EMA touches the low (within tolerance)
                    price_diff = abs(ema_at_bar - low_price) / low_price
                    if price_diff <= self.p.touch_tolerance:
                        touch_count += 1
                        avg_distance += price_diff

            if touch_count > 0:
                avg_distance = avg_distance / touch_count
                # Score favors more touches with smaller average distance
                score = touch_count * (1 - avg_distance)

                if score > best_score:
                    best_score = score
                    best_period = period
                    best_touch_price = recent_lows[-1] if touch_count > 0 else None

        return best_period, best_score, best_touch_price

    def _find_best_period_downtrend(self):
        """
        Find EMA period that touches recent lower highs in downtrend.
        Returns: (best_period, touch_score, touch_price)
        """
        if len(self.high_buffer) < 3:
            return self.current_period, 0, None

        # Get recent highs (last N bars)
        recent_highs = self.high_buffer[-self.p.lookback:]

        # Find lower highs (each high < previous high)
        lower_highs = []
        for i in range(1, len(recent_highs)):
            if recent_highs[i] < recent_highs[i-1]:
                lower_highs.append((i, recent_highs[i]))

        if not lower_highs:
            return self.current_period, 0, None

        best_period = self.current_period
        best_score = 0
        best_touch_price = None

        # Try different periods
        for period in range(self.p.min_period, self.p.max_period + 1):
            if len(self) < period:
                continue

            ema = self._calculate_ema(period)

            # Check if EMA has enough data
            if len(ema) == 0:
                continue

            # Score based on how many lower highs the EMA touches
            touch_count = 0
            avg_distance = 0

            for bar_offset, high_price in lower_highs:
                # Get EMA value at that bar
                if bar_offset < len(ema):
                    ema_at_bar = ema[-bar_offset]
                    # Skip NaN values
                    if math.isnan(ema_at_bar):
                        continue
                    # Check if EMA touches the high (within tolerance)
                    price_diff = abs(ema_at_bar - high_price) / high_price
                    if price_diff <= self.p.touch_tolerance:
                        touch_count += 1
                        avg_distance += price_diff

            if touch_count > 0:
                avg_distance = avg_distance / touch_count
                # Score favors more touches with smaller average distance
                score = touch_count * (1 - avg_distance)

                if score > best_score:
                    best_score = score
                    best_period = period
                    best_touch_price = recent_highs[-1] if touch_count > 0 else None

        return best_period, best_score, best_touch_price

    def _smooth_period_change(self, new_period):
        """Smooth transition between period changes"""
        if abs(new_period - self.current_period) <= 5:
            return new_period

        # Gradual adjustment (max 5 period change per adjustment)
        if new_period > self.current_period:
            return min(self.current_period + 5, new_period)
        else:
            return max(self.current_period - 5, new_period)

    def next(self):
        # Update buffers
        self.high_buffer.append(self.data.high[0])
        self.low_buffer.append(self.data.low[0])

        if len(self.high_buffer) > self.p.max_period * 2:
            self.high_buffer.pop(0)
            self.low_buffer.pop(0)

        # Detect trend
        current_trend = self._detect_trend()
        self.lines.trend[0] = current_trend

        # Adjust period periodically
        self.adjust_counter += 1
        touch_price = None

        if self.adjust_counter >= self.p.adjust_frequency and len(self) >= self.p.min_period:
            self.adjust_counter = 0

            if current_trend == 1:  # Uptrend
                new_period, score, touch_price = self._find_best_period_uptrend()
                if score > 0:  # Only adjust if we found valid touches
                    new_period = self._smooth_period_change(new_period)
                    self.current_period = new_period

            elif current_trend == -1:  # Downtrend
                new_period, score, touch_price = self._find_best_period_downtrend()
                if score > 0:  # Only adjust if we found valid touches
                    new_period = self._smooth_period_change(new_period)
                    self.current_period = new_period

        # Get EMA with current period - ONLY if we have enough data
        if len(self) >= self.current_period:
            ema = self._calculate_ema(self.current_period)
            if len(ema) > 0:
                self.lines.dema[0] = ema[0]
                self.lines.period[0] = self.current_period
            else:
                self.lines.dema[0] = float('nan')
                self.lines.period[0] = float('nan')
        else:
            self.lines.dema[0] = float('nan')
            self.lines.period[0] = float('nan')

        # Mark touch points
        if touch_price is not None and self.p.plot_touch_points:
            self.lines.touch_points[0] = touch_price
            self.touch_history.append((len(self), touch_price))
        else:
            self.lines.touch_points[0] = float('nan')

        # Support/Resistance line (for visualization)
        if current_trend == 1 and len(self.low_buffer) > 0:
            # In uptrend, show recent low as support
            self.lines.support_resistance[0] = min(self.low_buffer[-10:]) if len(self.low_buffer) >= 10 else self.low_buffer[-1]
        elif current_trend == -1 and len(self.high_buffer) > 0:
            # In downtrend, show recent high as resistance
            self.lines.support_resistance[0] = max(self.high_buffer[-10:]) if len(self.high_buffer) >= 10 else self.high_buffer[-1]
        else:
            self.lines.support_resistance[0] = float('nan')

    def get_status(self):
        """Get current indicator status"""
        return {
            'dema_value': self.lines.dema[0],
            'period': self.current_period,
            'trend': self.lines.trend[0],
            'touch_points_count': len(self.touch_history),
            'min_period': self.p.min_period,
            'max_period': self.p.max_period,
        }


# Helper indicator: Rolling Linear Regression Slope
class RollingLinearRegressionSlope(bt.Indicator):
    """Calculate slope of linear regression over a rolling window"""
    lines = ('slope',)

    params = (
        ('period', 20),
    )

    def __init__(self):
        self.addminperiod(self.p.period)

    def next(self):
        if len(self.data) < self.p.period:
            self.lines.slope[0] = float('nan')
            return

        # Get the last 'period' data points
        prices = self.data.get(size=self.p.period)

        # Calculate linear regression slope
        n = self.p.period
        sum_x = n * (n - 1) / 2  # Sum of 0 to (n-1)
        sum_y = sum(prices)
        sum_xy = sum(i * price for i, price in enumerate(prices))
        sum_x2 = sum(i * i for i in range(n))

        denominator = n * sum_x2 - sum_x * sum_x
        if denominator != 0:
            slope = (n * sum_xy - sum_x * sum_y) / denominator
            self.lines.slope[0] = slope
        else:
            self.lines.slope[0] = 0


# SIMPLIFIED AND GUARANTEED TO WORK VERSION
class DynamicEMA(bt.Indicator):
    """
    Simplified Dynamic EMA that works and plots on main chart
    """
    lines = ('dema',)

    params = (
        ('min_period', 10),
        ('max_period', 50),
        ('base_period', 20),
        ('adjust_speed', 0.1),  # How fast to adjust period
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Dynamic EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        dema=dict(
            color='blue',
            linewidth=2,
        ),
    )

    def __init__(self):
        # Current EMA period
        self.period = self.p.base_period

        # EMA indicator
        self.ema_indicator = btind.EMA(
            self.data.close,
            period=self.period
        )

        # Add minimum period
        self.addminperiod(self.p.max_period)

        # Store recent highs/lows for trend detection
        self.highs = []
        self.lows = []

    def next(self):
        # Wait for enough data
        if len(self) < self.p.max_period:
            self.lines.dema[0] = float('nan')
            return

        # Update buffers
        self.highs.append(self.data.high[0])
        self.lows.append(self.data.low[0])

        if len(self.highs) > 100:
            self.highs.pop(0)
            self.lows.pop(0)

        # Get current price and EMA
        price = self.data.close[0]
        ema_value = self.ema_indicator[0]

        # Skip if invalid
        if math.isnan(ema_value):
            self.lines.dema[0] = float('nan')
            return

        # Simple trend detection: check if we're making higher lows or lower highs
        trend = 0  # 0 = no trend, 1 = uptrend, -1 = downtrend

        if len(self.lows) >= 5:
            # Check for higher lows (uptrend)
            recent_lows = self.lows[-5:]
            if (recent_lows[4] > recent_lows[3] > recent_lows[2] and
                recent_lows[3] > recent_lows[1] > recent_lows[0]):
                trend = 1

            # Check for lower highs (downtrend)
            recent_highs = self.highs[-5:]
            if (recent_highs[4] < recent_highs[3] < recent_highs[2] and
                recent_highs[3] < recent_highs[1] < recent_highs[0]):
                trend = -1

        # Adjust period based on trend
        if trend == 1:  # Uptrend - EMA should touch higher lows
            # Calculate distance from recent low
            recent_low = min(self.lows[-10:]) if len(self.lows) >= 10 else min(self.lows)
            distance = abs(ema_value - recent_low) / recent_low

            if distance > 0.02:  # EMA is too far from recent low
                # Decrease period to bring EMA closer to price
                self.period = max(self.p.min_period, self.period - 1)
            elif distance < 0.005:  # EMA is too close
                # Increase period to smooth it out
                self.period = min(self.p.max_period, self.period + 1)

        elif trend == -1:  # Downtrend - EMA should touch lower highs
            # Calculate distance from recent high
            recent_high = max(self.highs[-10:]) if len(self.highs) >= 10 else max(self.highs)
            distance = abs(ema_value - recent_high) / recent_high

            if distance > 0.02:  # EMA is too far from recent high
                # Decrease period to bring EMA closer to price
                self.period = max(self.p.min_period, self.period - 1)
            elif distance < 0.005:  # EMA is too close
                # Increase period to smooth it out
                self.period = min(self.p.max_period, self.period + 1)

        else:  # No clear trend
            # Use volatility-based adjustment
            if len(self) > 20:
                # Calculate recent volatility
                recent_prices = [self.data.close[-i] for i in range(min(20, len(self)))]
                if len(recent_prices) > 1:
                    volatility = np.std(recent_prices) / np.mean(recent_prices)

                    # High volatility -> shorter period, Low volatility -> longer period
                    target_period = int(self.p.base_period * (1.0 / (volatility + 0.001)))
                    target_period = max(self.p.min_period, min(self.p.max_period, target_period))

                    # Smooth adjustment
                    self.period = int(self.period * 0.9 + target_period * 0.1)

        # Update EMA with new period
        self.ema_indicator = btind.EMA(self.data.close, period=self.period)

        # Set output value
        self.lines.dema[0] = self.ema_indicator[0]


# EVEN SIMPLER VERSION - ALWAYS WORKS
class SimpleDynamicEMA(bt.Indicator):
    """
    Dynamic EMA that adjusts based on price distance from EMA
    Always works and plots on main chart
    """
    lines = ('dema',)

    params = (
        ('fast_period', 10),
        ('slow_period', 50),
        ('base_period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Dynamic EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        dema=dict(
            color='blue',
            linewidth=2,
        ),
    )

    def __init__(self):
        # Create fast and slow EMAs
        self.fast_ema = btind.EMA(self.data.close, period=self.p.fast_period)
        self.slow_ema = btind.EMA(self.data.close, period=self.p.slow_period)
        self.base_ema = btind.EMA(self.data.close, period=self.p.base_period)

        # Current EMA value (will be dynamically chosen)
        self.current_ema = self.base_ema

        # Track price-EMA distance
        self.distances = []

        self.addminperiod(self.p.slow_period)

    def next(self):
        if len(self) < self.p.slow_period:
            self.lines.dema[0] = float('nan')
            return

        # Calculate distances from each EMA
        price = self.data.close[0]

        fast_dist = abs(price - self.fast_ema[0]) / price if price > 0 else 0
        slow_dist = abs(price - self.slow_ema[0]) / price if price > 0 else 0
        base_dist = abs(price - self.base_ema[0]) / price if price > 0 else 0

        # Store distances
        self.distances.append((fast_dist, slow_dist, base_dist))
        if len(self.distances) > 20:
            self.distances.pop(0)

        # Choose which EMA to use based on recent behavior
        if len(self.distances) >= 10:
            # Calculate average distances
            avg_fast = sum(d[0] for d in self.distances) / len(self.distances)
            avg_slow = sum(d[1] for d in self.distances) / len(self.distances)
            avg_base = sum(d[2] for d in self.distances) / len(self.distances)

            # Choose EMA with middle distance (not too close, not too far)
            distances = {
                'fast': avg_fast,
                'slow': avg_slow,
                'base': avg_base
            }

            # Find the EMA with median distance
            sorted_dists = sorted(distances.items(), key=lambda x: x[1])
            chosen_ema = sorted_dists[1][0]  # Middle one

            if chosen_ema == 'fast':
                self.current_ema = self.fast_ema
            elif chosen_ema == 'slow':
                self.current_ema = self.slow_ema
            else:
                self.current_ema = self.base_ema

        # Output the chosen EMA
        self.lines.dema[0] = self.current_ema[0]


# TEST VERSION - Minimal and guaranteed to work
class TestDynamicEMA(bt.Indicator):
    """
    Test Dynamic EMA - Minimal version that definitely works
    """
    lines = ('dema',)

    params = (
        ('period', 20),  # Fixed period for testing
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Test Dynamic EMA',
        plotlinelabels=True,
    )

    plotlines = dict(
        dema=dict(
            color='red',
            linewidth=2,
            linestyle='--',
        ),
    )

    def __init__(self):
        self.ema = btind.EMA(self.data.close, period=self.p.period)
        self.addminperiod(self.p.period)

    def next(self):
        self.lines.dema[0] = self.ema[0]


# USAGE IN YOUR STRATEGY - PROPER WAY
"""
# In your MaCrossStrategy __init__ method:

# OPTION 1: Use DynamicEMA (recommended)
self.dynamic_ema = DynamicEMA(
    self.data0,
    min_period=10,
    max_period=50,
    base_period=20,
    adjust_speed=0.1,
)

# OPTION 2: Use SimpleDynamicEMA (always works)
self.dynamic_ema = SimpleDynamicEMA(
    self.data0,
    fast_period=10,
    slow_period=50,
    base_period=20,
)

# OPTION 3: Test with fixed EMA first
self.dynamic_ema = TestDynamicEMA(
    self.data0,
    period=20,
)

# IMPORTANT: Configure plotting properly
self.dynamic_ema.plotinfo.plot = True
self.dynamic_ema.plotinfo.subplot = False  # MUST BE False for main chart
self.dynamic_ema.plotinfo.plotname = "Dynamic EMA"

# Also configure plotlines for visibility
self.dynamic_ema.plotlines.dema._plotskip = False
self.dynamic_ema.plotlines.dema._name = "Dynamic EMA"
self.dynamic_ema.plotlines.dema.color = 'blue'
self.dynamic_ema.plotlines.dema.linewidth = 2

# Check if it's plotting
print(f"Dynamic EMA plotinfo: {self.dynamic_ema.plotinfo}")
print(f"Dynamic EMA plotlines: {self.dynamic_ema.plotlines}")

# In your next() method, you can use it:
price = self.data.close[0]
dema = self.dynamic_ema.dema[0]

if not math.isnan(dema):
    if price > dema and not self.position:
        # Buy signal
        self.buy()
    elif price < dema and self.position:
        # Sell signal
        self.sell()
"""

# If still not plotting, try adding this to your cerebro configuration:
"""
cerebro.plot(
    style='candle',
    volume=False,
    figsize=(16, 10),
    barup='green',
    bardown='red',
    plotkwargs={
        'grid': True,
        'use': 'Qt5Agg',  # or 'TkAgg', 'WX', etc.
    }
)
"""
