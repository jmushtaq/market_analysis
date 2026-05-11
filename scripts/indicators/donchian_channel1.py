import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


class DonchianChannel(bt.Indicator):
    """
    Donchian Channel Indicator with Breakout Signals

    The Donchian Channel consists of:
    - Upper Band: Highest high over N periods
    - Lower Band: Lowest low over N periods
    - Middle Band: Average of Upper and Lower

    Breakout signals:
    - +1: Bullish breakout (price closes above upper band)
    - -1: Bearish breakout (price closes below lower band)
    - 0: No breakout
    """
    lines = ('upper', 'lower', 'middle', 'breakout', 'breakout_strength', 'width')

    params = (
        ('period', 20),                # Lookback period for channel
        ('breakout_confirmation', 1),  # Bars to confirm breakout (1 = immediate)
        ('plot_middle', True),         # Plot middle line
        ('plot_breakout_signals', True), # Plot breakout signals
        ('fill_channel', False),       # Fill area between upper/lower
        ('breakout_threshold', 0.0),   # Minimum % above/below channel for breakout
        ('atr_multiplier', 0.0),       # Use ATR-based confirmation (0 = disabled)
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Donchian Channel',
        plotlinelabels=True,
    )

    plotlines = dict(
        upper=dict(
            _name='Upper',
            color='green',
            linewidth=1.5,
            linestyle='-',
            alpha=0.7,
            _plotskip=False,
        ),
        lower=dict(
            _name='Lower',
            color='red',
            linewidth=1.5,
            linestyle='-',
            alpha=0.7,
            _plotskip=False,
        ),
        middle=dict(
            _name='Middle',
            color='yellow',
            linewidth=1,
            linestyle='--',
            alpha=0.5,
            _plotskip=lambda self: not self.p.plot_middle,
        ),
        breakout=dict(
            _name='Breakout',
            marker='o',
            markersize=8,
            color='white',
            fillstyle='full',
            linestyle='None',
            _plotskip=lambda self: not self.p.plot_breakout_signals,
        ),
        breakout_strength=dict(
            _name='Strength',
            color='gray',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        width=dict(
            _name='Width',
            color='purple',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Calculate Donchian Channels
        self.highest = btind.Highest(self.data.high, period=self.p.period)
        self.lowest = btind.Lowest(self.data.low, period=self.p.period)

        # Calculate middle line
        self.lines.upper = self.highest
        self.lines.lower = self.lowest
        self.lines.middle = (self.highest + self.lowest) / 2

        # Calculate channel width
        self.lines.width = self.highest - self.lowest

        # For breakout tracking
        self.breakout_counter = 0
        self.current_breakout = 0
        self.breakout_prices = []  # Store breakout prices for analysis

        # For ATR confirmation if enabled
        if self.p.atr_multiplier > 0:
            self.atr = btind.ATR(self.data, period=14)

        # Add minimum period
        self.addminperiod(self.p.period)

    def _calculate_breakout_strength(self, price, band, is_upper=True):
        """Calculate breakout strength as percentage beyond band"""
        if band == 0:
            return 0

        if is_upper:
            return ((price - band) / band) * 100
        else:
            return ((band - price) / band) * 100

    def _check_breakout_confirmation(self):
        """Check if breakout is confirmed based on settings"""
        if self.p.breakout_confirmation == 1:
            return True  # Immediate confirmation

        # Multi-bar confirmation logic
        if self.breakout_counter >= self.p.breakout_confirmation:
            return True

        return False

    def _is_valid_breakout(self, price, band, is_upper=True):
        """Check if breakout meets threshold requirements"""
        if self.p.breakout_threshold > 0:
            strength = self._calculate_breakout_strength(price, band, is_upper)
            return abs(strength) >= self.p.breakout_threshold

        return True

    def next(self):
        # Calculate current values
        current_close = self.data.close[0]
        current_upper = self.lines.upper[0]
        current_lower = self.lines.lower[0]

        # Skip if not enough data
        if (math.isnan(current_close) or math.isnan(current_upper) or
            math.isnan(current_lower) or len(self) < self.p.period):
            self.lines.breakout[0] = float('nan')
            self.lines.breakout_strength[0] = 0
            return

        # Check for bullish breakout (above upper band)
        bullish_breakout = False
        bearish_breakout = False

        if current_close > current_upper and self._is_valid_breakout(current_close, current_upper, True):
            self.breakout_counter += 1
            bullish_breakout = True
        # Check for bearish breakout (below lower band)
        elif current_close < current_lower and self._is_valid_breakout(current_close, current_lower, False):
            self.breakout_counter += 1
            bearish_breakout = True
        else:
            # Reset counter if price is back inside channel
            if (current_close <= current_upper and current_close >= current_lower):
                self.breakout_counter = 0
                self.current_breakout = 0

        # Check for confirmed breakout
        if bullish_breakout and self._check_breakout_confirmation():
            self.lines.breakout[0] = current_close
            self.current_breakout = 1
            self.breakout_prices.append((len(self), current_close, 'bullish'))

            # Calculate breakout strength
            strength = self._calculate_breakout_strength(current_close, current_upper, True)
            self.lines.breakout_strength[0] = strength

        elif bearish_breakout and self._check_breakout_confirmation():
            self.lines.breakout[0] = current_close
            self.current_breakout = -1
            self.breakout_prices.append((len(self), current_close, 'bearish'))

            # Calculate breakout strength
            strength = self._calculate_breakout_strength(current_close, current_lower, False)
            self.lines.breakout_strength[0] = strength

        else:
            # No breakout signal
            self.lines.breakout[0] = float('nan')
            self.lines.breakout_strength[0] = 0

        # Additional ATR-based confirmation
        if (self.p.atr_multiplier > 0 and len(self.atr) > 0 and
            self.current_breakout != 0):
            atr_value = self.atr[0]
            required_move = atr_value * self.p.atr_multiplier

            if self.current_breakout == 1:
                # For bullish breakout, check if close is above upper + ATR threshold
                if current_close < (current_upper + required_move):
                    self.lines.breakout[0] = float('nan')  # Cancel signal
                    self.current_breakout = 0
            elif self.current_breakout == -1:
                # For bearish breakout, check if close is below lower - ATR threshold
                if current_close > (current_lower - required_move):
                    self.lines.breakout[0] = float('nan')  # Cancel signal
                    self.current_breakout = 0

    def get_breakout_status(self):
        """Get current breakout status"""
        return {
            'breakout': self.current_breakout,
            'upper_band': self.lines.upper[0],
            'lower_band': self.lines.lower[0],
            'middle_band': self.lines.middle[0],
            'channel_width': self.lines.width[0],
            'breakout_strength': self.lines.breakout_strength[0],
            'breakout_count': len(self.breakout_prices),
            'price_position': 'above' if self.data.close[0] > self.lines.upper[0]
                            else 'below' if self.data.close[0] < self.lines.lower[0]
                            else 'inside',
        }

    def get_recent_breakouts(self, count=5):
        """Get recent breakout events"""
        if not self.breakout_prices:
            return []

        return self.breakout_prices[-count:]


class DonchianBreakoutSystem(bt.Indicator):
    """
    Enhanced Donchian Breakout System with multiple timeframes
    and trend filtering
    """
    lines = ('signal', 'upper', 'lower', 'trend_filter', 'volatility')

    params = (
        ('period', 20),                # Donchian period
        ('fast_period', 10),           # Fast Donchian for early signals
        ('trend_period', 50),          # Trend filter (SMA period)
        ('volatility_period', 14),     # ATR period for volatility
        ('min_breakout_pct', 1.0),     # Minimum % breakout required
        ('trend_confirmation', True),  # Require trend confirmation
        ('volume_confirmation', False), # Require volume confirmation
    )

    plotinfo = dict(
        plot=True,
        subplot=True,  # Plot in separate subplot for signals
        plotname='Donchian Breakout System',
        plotlinelabels=True,
        plotymargin=0.1,
        plothlines=[-1, 0, 1],
        plotyticks=[-1, 0, 1],
    )

    plotlines = dict(
        signal=dict(
            _name='Signal',
            color='blue',
            linewidth=2,
            _plotskip=False,
        ),
        upper=dict(
            _name='Upper',
            color='green',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        lower=dict(
            _name='Lower',
            color='red',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        trend_filter=dict(
            _name='Trend',
            color='orange',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        volatility=dict(
            _name='Volatility',
            color='purple',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Standard Donchian Channel
        self.donchian = DonchianChannel(
            self.data,
            period=self.p.period,
            plot_middle=False,
            plot_breakout_signals=False,
        )

        # Fast Donchian for early signals
        self.fast_donchian = DonchianChannel(
            self.data,
            period=self.p.fast_period,
            plot_middle=False,
            plot_breakout_signals=False,
        )

        # Trend filter (Simple Moving Average)
        self.trend_sma = btind.SimpleMovingAverage(
            self.data.close,
            period=self.p.trend_period
        )

        # Volatility filter (ATR)
        self.atr = btind.ATR(
            self.data,
            period=self.p.volatility_period
        )

        # Volume indicator (if needed)
        if self.p.volume_confirmation:
            self.volume_sma = btind.SimpleMovingAverage(
                self.data.volume,
                period=20
            )

        # Signal tracking
        self.signal_active = False
        self.active_signal = 0
        self.signal_duration = 0

        # Add minimum period
        self.addminperiod(max(self.p.period, self.p.trend_period, self.p.volatility_period))

    def _calculate_trend_direction(self):
        """Determine trend direction"""
        if len(self.trend_sma) < 2:
            return 0

        current_sma = self.trend_sma[0]
        prev_sma = self.trend_sma[-1]

        if current_sma > prev_sma:
            return 1  # Uptrend
        elif current_sma < prev_sma:
            return -1  # Downtrend
        else:
            return 0  # Neutral

    def _check_volume_confirmation(self):
        """Check if volume confirms breakout"""
        if not self.p.volume_confirmation:
            return True

        if len(self.volume_sma) == 0:
            return False

        current_volume = self.data.volume[0]
        avg_volume = self.volume_sma[0]

        # Volume should be above average for valid breakout
        return current_volume > avg_volume * 1.2

    def _check_volatility_condition(self):
        """Check if volatility conditions are met"""
        if len(self.atr) == 0:
            return True

        current_atr = self.atr[0]
        current_price = self.data.close[0]

        if current_price == 0:
            return False

        # Calculate ATR as percentage of price
        atr_pct = (current_atr / current_price) * 100

        # Avoid breakouts during extremely low volatility (choppy markets)
        # and extremely high volatility (panic selling/buying)
        return 0.5 <= atr_pct <= 5.0

    def next(self):
        # Get current values
        current_close = self.data.close[0]
        current_upper = self.donchian.lines.upper[0]
        current_lower = self.donchian.lines.lower[0]
        fast_upper = self.fast_donchian.lines.upper[0]
        fast_lower = self.fast_donchian.lines.lower[0]

        # Skip if not enough data
        if (math.isnan(current_close) or math.isnan(current_upper) or
            math.isnan(current_lower) or len(self) < self.p.period):
            self.lines.signal[0] = 0
            self.lines.upper[0] = float('nan')
            self.lines.lower[0] = float('nan')
            self.lines.trend_filter[0] = 0
            self.lines.volatility[0] = 0
            return

        # Calculate trend
        trend = self._calculate_trend_direction()
        self.lines.trend_filter[0] = trend

        # Calculate volatility
        volatility = self.atr[0] if len(self.atr) > 0 else 0
        self.lines.volatility[0] = volatility

        # Set lines for reference
        self.lines.upper[0] = current_upper
        self.lines.lower[0] = current_lower

        # Check conditions
        volume_ok = self._check_volume_confirmation()
        volatility_ok = self._check_volatility_condition()

        # Initialize signal
        signal = 0

        # Check for bullish breakout with conditions
        if (current_close > current_upper and
            volume_ok and volatility_ok):

            # Check trend confirmation if required
            if not self.p.trend_confirmation or trend >= 0:
                # Check minimum breakout percentage
                breakout_pct = ((current_close - current_upper) / current_upper) * 100
                if breakout_pct >= self.p.min_breakout_pct:
                    signal = 1

        # Check for bearish breakout with conditions
        elif (current_close < current_lower and
              volume_ok and volatility_ok):

            # Check trend confirmation if required
            if not self.p.trend_confirmation or trend <= 0:
                # Check minimum breakout percentage
                breakout_pct = ((current_lower - current_close) / current_lower) * 100
                if breakout_pct >= self.p.min_breakout_pct:
                    signal = -1

        # Check for fast channel breakouts (early signals)
        elif current_close > fast_upper and current_close <= current_upper:
            # Early bullish signal (price above fast channel but below main channel)
            signal = 0.5  # Weak bullish signal
        elif current_close < fast_lower and current_close >= current_lower:
            # Early bearish signal (price below fast channel but above main channel)
            signal = -0.5  # Weak bearish signal

        # Handle signal persistence
        if signal != 0:
            self.signal_active = True
            self.active_signal = signal
            self.signal_duration = 0
        elif self.signal_active:
            self.signal_duration += 1
            # Keep signal active for up to 3 bars
            if self.signal_duration <= 3:
                signal = self.active_signal
            else:
                self.signal_active = False
                self.active_signal = 0

        # Set final signal
        self.lines.signal[0] = signal

    def get_system_status(self):
        """Get complete system status"""
        return {
            'signal': self.lines.signal[0],
            'price': self.data.close[0],
            'upper_band': self.lines.upper[0],
            'lower_band': self.lines.lower[0],
            'trend': self.lines.trend_filter[0],
            'volatility': self.lines.volatility[0],
            'distance_to_upper': ((self.data.close[0] - self.lines.upper[0]) / self.lines.upper[0]) * 100
                                if self.lines.upper[0] > 0 else 0,
            'distance_to_lower': ((self.lines.lower[0] - self.data.close[0]) / self.lines.lower[0]) * 100
                                if self.lines.lower[0] > 0 else 0,
            'channel_width': self.lines.upper[0] - self.lines.lower[0]
                           if not math.isnan(self.lines.upper[0]) and not math.isnan(self.lines.lower[0]) else 0,
            'signal_active': self.signal_active,
            'signal_duration': self.signal_duration,
        }


class MultiTimeframeDonchian(bt.Indicator):
    """
    Multi-Timeframe Donchian Breakout System
    Uses multiple timeframes for confirmation
    """
    lines = ('signal', 'primary_upper', 'primary_lower', 'secondary_upper', 'secondary_lower')

    params = (
        ('primary_period', 20),       # Primary timeframe period
        ('secondary_period', 50),     # Secondary timeframe period
        ('require_both', True),       # Require both timeframes to agree
        ('weighted_signal', False),   # Use weighted signals
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Multi-Timeframe Donchian',
        plotlinelabels=True,
        plothlines=[-1, 0, 1],
    )

    plotlines = dict(
        signal=dict(
            color='purple',
            linewidth=2,
        ),
        primary_upper=dict(
            color='lightgreen',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        primary_lower=dict(
            color='lightcoral',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        secondary_upper=dict(
            color='darkgreen',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        secondary_lower=dict(
            color='darkred',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Primary Donchian (shorter term)
        self.primary_donchian = DonchianChannel(
            self.data,
            period=self.p.primary_period,
            plot_middle=False,
            plot_breakout_signals=False,
        )

        # Secondary Donchian (longer term)
        self.secondary_donchian = DonchianChannel(
            self.data,
            period=self.p.secondary_period,
            plot_middle=False,
            plot_breakout_signals=False,
        )

        # Set lines
        self.lines.primary_upper = self.primary_donchian.lines.upper
        self.lines.primary_lower = self.primary_donchian.lines.lower
        self.lines.secondary_upper = self.secondary_donchian.lines.upper
        self.lines.secondary_lower = self.secondary_donchian.lines.lower

        self.addminperiod(max(self.p.primary_period, self.p.secondary_period))

    def next(self):
        current_close = self.data.close[0]
        primary_upper = self.lines.primary_upper[0]
        primary_lower = self.lines.primary_lower[0]
        secondary_upper = self.lines.secondary_upper[0]
        secondary_lower = self.lines.secondary_lower[0]

        # Check if we have valid data
        if any(math.isnan(x) for x in [current_close, primary_upper, primary_lower, secondary_upper, secondary_lower]):
            self.lines.signal[0] = 0
            return

        # Check breakouts on both timeframes
        primary_bullish = current_close > primary_upper
        primary_bearish = current_close < primary_lower
        secondary_bullish = current_close > secondary_upper
        secondary_bearish = current_close < secondary_lower

        # Generate signal based on configuration
        signal = 0

        if self.p.require_both:
            # Require both timeframes to agree
            if primary_bullish and secondary_bullish:
                signal = 1
            elif primary_bearish and secondary_bearish:
                signal = -1
        else:
            # Either timeframe can trigger signal
            if primary_bullish or secondary_bullish:
                signal = 1
            elif primary_bearish or secondary_bearish:
                signal = -1

        # Weighted signal option
        if self.p.weighted_signal and signal != 0:
            # Calculate strength based on how many timeframes confirm
            strength = 0
            if primary_bullish:
                strength += 0.5
            if secondary_bullish:
                strength += 0.5
            if primary_bearish:
                strength -= 0.5
            if secondary_bearish:
                strength -= 0.5

            # Scale signal by strength
            signal = signal * abs(strength)

        self.lines.signal[0] = signal


# Simple version for quick testing
class SimpleDonchianBreakout(bt.Indicator):
    """
    Simple Donchian Breakout - Easy to use and understand
    """
    lines = ('upper', 'lower', 'signal')

    params = (
        ('period', 20),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Donchian Breakout',
        plotlinelabels=True,
    )

    plotlines = dict(
        upper=dict(
            _name='Upper',
            color='green',
            linewidth=1,
            _plotskip=False,
        ),
        lower=dict(
            _name='Lower',
            color='red',
            linewidth=1,
            _plotskip=False,
        ),
        signal=dict(
            _name='Breakout',
            marker='^',
            markersize=10,
            color='gold',
            fillstyle='full',
            linestyle='None',
            _plotskip=False,
        ),
    )

    def __init__(self):
        # Calculate Donchian channels
        self.highest = btind.Highest(self.data.high, period=self.p.period)
        self.lowest = btind.Lowest(self.data.low, period=self.p.period)

        # Set channel lines
        self.lines.upper = self.highest
        self.lines.lower = self.lowest

        self.addminperiod(self.p.period)

    def next(self):
        current_close = self.data.close[0]
        upper = self.lines.upper[0]
        lower = self.lines.lower[0]

        # Skip if not enough data
        if math.isnan(current_close) or math.isnan(upper) or math.isnan(lower):
            self.lines.signal[0] = float('nan')
            return

        # Check for breakouts
        if current_close > upper:
            # Bullish breakout
            self.lines.signal[0] = current_close  # Plot marker at breakout price
        elif current_close < lower:
            # Bearish breakout
            self.lines.signal[0] = current_close  # Plot marker at breakout price
        else:
            self.lines.signal[0] = float('nan')


# Usage instructions for your strategy
"""
# In your MaCrossStrategy __init__ method:

# Option 1: Basic Donchian Channel with breakout signals
self.donchian = DonchianChannel(
    self.data0,
    period=20,
    plot_middle=True,
    plot_breakout_signals=True,
    fill_channel=True,  # Fill area between bands
)

# Option 2: Enhanced Donchian Breakout System with filters
self.donchian_system = DonchianBreakoutSystem(
    self.data0,
    period=20,
    fast_period=10,
    trend_period=50,
    min_breakout_pct=1.0,
    trend_confirmation=True,
    volume_confirmation=True,
)

# Option 3: Multi-timeframe confirmation
self.multi_donchian = MultiTimeframeDonchian(
    self.data0,
    primary_period=20,
    secondary_period=50,
    require_both=True,
)

# Option 4: Simple version for testing
self.simple_donchian = SimpleDonchianBreakout(
    self.data0,
    period=20,
)

# Configure plotting
self.donchian.plotinfo.plot = True
self.donchian.plotinfo.subplot = False  # Main chart
self.donchian.plotinfo.plotname = "Donchian Channel"

# For the system version (plots in subplot)
self.donchian_system.plotinfo.plot = True
self.donchian_system.plotinfo.subplot = True
self.donchian_system.plotinfo.plotname = "Breakout System"

# Trading logic example:
def next(self):
    # Using basic Donchian
    status = self.donchian.get_breakout_status()

    if status['breakout'] == 1 and not self.position:
        # Bullish breakout - BUY
        self.buy()
        print(f"BUY: Bullish breakout at {self.data.close[0]}")

    elif status['breakout'] == -1 and self.position:
        # Bearish breakout - SELL
        self.sell()
        print(f"SELL: Bearish breakout at {self.data.close[0]}")

    # Using system version
    system_status = self.donchian_system.get_system_status()

    if system_status['signal'] == 1 and not self.position:
        # Strong buy signal with filters
        self.buy()

    elif system_status['signal'] == -1 and self.position:
        # Strong sell signal with filters
        self.sell()

    # Simple breakout detection
    if not math.isnan(self.simple_donchian.signal[0]):
        breakout_price = self.simple_donchian.signal[0]
        current_price = self.data.close[0]

        if current_price > breakout_price and not self.position:
            # Price closed above upper band
            self.buy()
        elif current_price < breakout_price and self.position:
            # Price closed below lower band
            self.sell()
"""
