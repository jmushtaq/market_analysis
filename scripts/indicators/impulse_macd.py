import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


class ImpulseMACD(bt.Indicator):
    """
    Impulse MACD Indicator
    Combines traditional MACD with momentum and impulse signals for faster, more responsive entries.

    Features:
    1. Traditional MACD (12,26,9)
    2. Momentum oscillator (Rate of Change)
    3. Impulse Line (EMA of MACD histogram)
    4. Impulse Signal (when MACD and Momentum align)
    5. Impulse Strength (measure of signal strength)
    6. Color-coded histogram based on impulse conditions

    Lines:
    - macd: Traditional MACD line
    - signal: Traditional signal line
    - histo: Traditional MACD histogram
    - momentum: Momentum oscillator (ROC)
    - impulse_line: Impulse line (EMA of histogram)
    - impulse_signal: Impulse signal (-1, 0, 1)
    - impulse_strength: Signal strength (0-100)
    """

    lines = ('macd', 'signal', 'histo', 'momentum', 'impulse_line', 'impulse_signal', 'impulse_strength')

    params = (
        ('fast', 12),            # Fast EMA period
        ('slow', 26),            # Slow EMA period
        ('signal_period', 9),    # Signal line period
        ('momentum_period', 10), # Momentum period (ROC)
        ('impulse_period', 5),   # Impulse line period (EMA of histogram)
        ('momentum_threshold', 0.5), # Momentum threshold for impulse
        ('histogram_smooth', 3), # Histogram smoothing factor
        ('plot_momentum', True), # Plot momentum line
        ('plot_impulse_line', True), # Plot impulse line
        ('color_histogram', True), # Color histogram based on impulse
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Impulse MACD',
        plotlinelabels=True,
        plotymargin=0.15,
    )

    plotlines = dict(
        macd=dict(
            _name='MACD',
            color='blue',
            linewidth=1.5,
            _plotskip=False,
        ),
        signal=dict(
            _name='Signal',
            color='red',
            linewidth=1.5,
            linestyle='--',
            _plotskip=False,
        ),
        histo=dict(
            _name='Histogram',
            _method='bar',
            alpha=0.7,
            _plotskip=False,
        ),
        momentum=dict(
            _name='Momentum',
            color='purple',
            linewidth=1,
            alpha=0.5,
            _plotskip=lambda self: not self.p.plot_momentum,
        ),
        impulse_line=dict(
            _name='Impulse Line',
            color='green',
            linewidth=2,
            _plotskip=lambda self: not self.p.plot_impulse_line,
        ),
        impulse_signal=dict(
            _name='Impulse Signal',
            marker='o',
            markersize=8,
            color='gold',
            fillstyle='full',
            linestyle='None',
            _plotskip=True,
        ),
        impulse_strength=dict(
            _name='Strength',
            color='gray',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Traditional MACD
        self.macd_indicator = btind.MACD(
            self.data.close,
            period_me1=self.p.fast,
            period_me2=self.p.slow,
            period_signal=self.p.signal_period
        )

        # Momentum oscillator (Rate of Change)
        self.momentum_indicator = btind.RateOfChange(
            self.data.close,
            period=self.p.momentum_period
        )

        # Impulse line (EMA of MACD histogram)
        self.impulse_line_indicator = btind.ExponentialMovingAverage(
            self.macd_indicator.macd - self.macd_indicator.signal,
            period=self.p.impulse_period
        )

        # Smoothed histogram
        self.histogram_sma = btind.SimpleMovingAverage(
            self.macd_indicator.macd - self.macd_indicator.signal,
            period=self.p.histogram_smooth
        )

        # For histogram coloring
        self.histogram_colors = []
        self.current_color = 'gray'

        # Signal tracking
        self.last_impulse_signal = 0
        self.impulse_signal_strength = 0

        # Add minimum period
        self.addminperiod(max(self.p.slow, self.p.signal_period, self.p.momentum_period))

    def _calculate_impulse_signal(self):
        """Calculate impulse signal based on MACD and momentum alignment"""
        macd_value = self.macd_indicator.macd[0]
        signal_value = self.macd_indicator.signal[0]
        momentum_value = self.momentum_indicator[0]

        if (math.isnan(macd_value) or math.isnan(signal_value) or
            math.isnan(momentum_value)):
            return 0, 0

        # Calculate histogram value
        histo_value = macd_value - signal_value

        # Check MACD conditions
        macd_above_signal = macd_value > signal_value
        macd_below_signal = macd_value < signal_value
        histo_positive = histo_value > 0
        histo_negative = histo_value < 0

        # Check momentum conditions
        momentum_positive = momentum_value > self.p.momentum_threshold
        momentum_negative = momentum_value < -self.p.momentum_threshold

        # Calculate impulse signal
        impulse = 0
        strength = 0

        if momentum_value>0.5 or momentum_value<-0.5:
            print(f'JM: {momentum_value}')

        # Bullish impulse: MACD above signal AND momentum positive
        if macd_above_signal and momentum_positive:
            print('JM: 1')
            impulse = 1
            # Strength based on how far MACD is above signal and momentum value
            strength = (abs(histo_value) + abs(momentum_value)) / 2
            strength = min(strength * 10, 100)  # Normalize to 0-100

        # Bearish impulse: MACD below signal AND momentum negative
        elif macd_below_signal and momentum_negative:
            print('JM: 2')
            impulse = -1
            # Strength based on how far MACD is below signal and momentum value
            strength = (abs(histo_value) + abs(momentum_value)) / 2
            strength = min(strength * 10, 100)  # Normalize to 0-100

        # Weak signal: MACD crossover without momentum confirmation
        elif macd_above_signal and histo_positive:
            #print('JM: 3')
            impulse = 0.5  # Weak bullish
            strength = abs(histo_value) * 5

        elif macd_below_signal and histo_negative:
            #print('JM: 4')
            impulse = -0.5  # Weak bearish
            strength = abs(histo_value) * 5

        return impulse, strength

    def _get_histogram_color(self, impulse_signal):
        """Get histogram color based on impulse signal"""
        if impulse_signal == 1:
            return 'green'  # Strong bullish
        elif impulse_signal == -1:
            return 'red'    # Strong bearish
        elif impulse_signal == 0.5:
            return 'lightgreen'  # Weak bullish
        elif impulse_signal == -0.5:
            return 'lightcoral'  # Weak bearish
        else:
            return 'gray'   # Neutral

    def next(self):
        # Traditional MACD values
        self.lines.macd[0] = self.macd_indicator.macd[0]
        self.lines.signal[0] = self.macd_indicator.signal[0]

        # Smoothed histogram
        histo_value = self.histogram_sma[0] if len(self.histogram_sma) > 0 else 0
        self.lines.histo[0] = histo_value

        # Momentum
        self.lines.momentum[0] = self.momentum_indicator[0]

        # Impulse line
        self.lines.impulse_line[0] = self.impulse_line_indicator[0]

        # Impulse signal and strength
        impulse, strength = self._calculate_impulse_signal()
        self.lines.impulse_signal[0] = float('nan')  # Reset marker

        if impulse != 0 and impulse != self.last_impulse_signal:
            # Signal change - place marker
            self.lines.impulse_signal[0] = self.lines.macd[0]

        self.lines.impulse_signal[0] = impulse
        self.lines.impulse_strength[0] = strength

        self.last_impulse_signal = impulse
        self.impulse_signal_strength = strength

        # Update histogram color if coloring is enabled
        if self.p.color_histogram:
            self.current_color = self._get_histogram_color(impulse)
            self.histogram_colors.append(self.current_color)
            if len(self.histogram_colors) > 100:
                self.histogram_colors.pop(0)

    def get_signals(self):
        """Get comprehensive impulse signals"""
        signals = {
            'macd': self.lines.macd[0],
            'signal': self.lines.signal[0],
            'histogram': self.lines.histo[0],
            'momentum': self.lines.momentum[0],
            'impulse_line': self.lines.impulse_line[0],
            'impulse_signal': self.lines.impulse_signal[0],
            'impulse_strength': self.lines.impulse_strength[0],
        }

        # Generate trading signals
        buy_signal = False
        sell_signal = False
        signal_strength = 0

        impulse = self.lines.impulse_signal[0]

        if impulse == 1:
            buy_signal = True
            signal_strength = self.lines.impulse_strength[0]
        elif impulse == -1:
            sell_signal = True
            signal_strength = self.lines.impulse_strength[0]
        elif impulse == 0.5:
            buy_signal = True
            signal_strength = self.lines.impulse_strength[0] * 0.5
        elif impulse == -0.5:
            sell_signal = True
            signal_strength = self.lines.impulse_strength[0] * 0.5

        signals.update({
            'buy_signal': buy_signal,
            'sell_signal': sell_signal,
            'signal_strength': signal_strength,
            'histogram_color': self.current_color if self.p.color_histogram else 'gray',
        })

        return signals

    def is_bullish_impulse(self):
        """Check for bullish impulse signal"""
        return self.lines.impulse_signal[0] in [1, 0.5]

    def is_bearish_impulse(self):
        """Check for bearish impulse signal"""
        return self.lines.impulse_signal[0] in [-1, -0.5]

    def get_impulse_strength(self):
        """Get current impulse strength"""
        return self.lines.impulse_strength[0]


class ImpulseMACDHistogram(bt.Indicator):
    """
    Impulse MACD - Histogram Only Version
    Focuses on the impulse histogram with color coding
    """
    lines = ('histo', 'impulse_line', 'signal_strength')

    params = (
        ('fast', 12),
        ('slow', 26),
        ('signal_period', 9),
        ('momentum_period', 10),
        ('impulse_period', 5),
        ('color_bullish', 'green'),
        ('color_bearish', 'red'),
        ('color_weak_bull', 'lightgreen'),
        ('color_weak_bear', 'lightcoral'),
        ('color_neutral', 'gray'),
        ('histogram_height', 2),  # Multiplier for histogram visibility
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Impulse MACD Histogram',
        plotlinelabels=True,
    )

    plotlines = dict(
        histo=dict(
            _name='Impulse Histogram',
            _method='bar',
            alpha=0.8,
            _plotskip=False,
        ),
        impulse_line=dict(
            _name='Impulse Line',
            color='blue',
            linewidth=1,
            _plotskip=True,
        ),
        signal_strength=dict(
            _name='Strength',
            color='purple',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Create full ImpulseMACD
        self.impulse_macd = ImpulseMACD(
            self.data,
            fast=self.p.fast,
            slow=self.p.slow,
            signal_period=self.p.signal_period,
            momentum_period=self.p.momentum_period,
            impulse_period=self.p.impulse_period,
            plot_momentum=False,
            plot_impulse_line=False,
            color_histogram=False,
        )

        # For dynamic coloring
        self.current_color = self.p.color_neutral

        self.addminperiod(max(self.p.slow, self.p.signal_period, self.p.momentum_period))

    def next(self):
        # Get values from ImpulseMACD
        histo_value = self.impulse_macd.lines.histo[0]
        impulse_line_value = self.impulse_macd.lines.impulse_line[0]
        impulse_signal = self.impulse_macd.lines.impulse_signal[0]
        strength = self.impulse_macd.lines.impulse_strength[0]

        # Apply height multiplier to histogram for better visibility
        self.lines.histo[0] = histo_value * self.p.histogram_height
        self.lines.impulse_line[0] = impulse_line_value
        self.lines.signal_strength[0] = strength

        # Set histogram color based on impulse signal
        if impulse_signal == 1:
            self.current_color = self.p.color_bullish
        elif impulse_signal == -1:
            self.current_color = self.p.color_bearish
        elif impulse_signal == 0.5:
            self.current_color = self.p.color_weak_bull
        elif impulse_signal == -0.5:
            self.current_color = self.p.color_weak_bear
        else:
            self.current_color = self.p.color_neutral

    def _plotinit(self):
        """Initialize plot with dynamic colors"""
        super(ImpulseMACDHistogram, self)._plotinit()
        # This method is called by backtrader for plotting setup

    def _plotlabel(self):
        """Return label for legend"""
        return [f'Impulse MACD ({self.p.fast}/{self.p.slow}/{self.p.signal_period})']


class ImpulseMACDSignal(bt.Indicator):
    """
    Impulse MACD Signal Generator
    Provides clear buy/sell signals on main chart based on impulse conditions
    """
    lines = ('buy_signal', 'sell_signal', 'signal_strength')

    params = (
        ('fast', 12),
        ('slow', 26),
        ('signal_period', 9),
        ('momentum_period', 10),
        ('impulse_period', 5),
        ('strength_threshold', 30),  # Minimum impulse strength for signal
        ('require_confirmation', True),  # Require histogram above/below zero
        ('plot_on_main', True),  # Plot signals on main chart
    )

    plotinfo = dict(
        plot=True,
        subplot=False if params[-2][1] else True,  # Plot on main if enabled
        plotname='Impulse MACD Signals',
        plotlinelabels=True,
    )

    plotlines = dict(
        buy_signal=dict(
            _name='Buy',
            marker='^',
            markersize=12,
            color='lime',
            fillstyle='full',
            linestyle='None',
            _plotskip=False,
        ),
        sell_signal=dict(
            _name='Sell',
            marker='v',
            markersize=12,
            color='red',
            fillstyle='full',
            linestyle='None',
            _plotskip=False,
        ),
        signal_strength=dict(
            _name='Strength',
            color='blue',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Create ImpulseMACD
        self.impulse_macd = ImpulseMACD(
            self.data,
            fast=self.p.fast,
            slow=self.p.slow,
            signal_period=self.p.signal_period,
            momentum_period=self.p.momentum_period,
            impulse_period=self.p.impulse_period,
            plot_momentum=False,
            plot_impulse_line=False,
            color_histogram=False,
        )

        # Signal tracking
        self.buy_active = False
        self.sell_active = False
        self.last_buy_price = 0
        self.last_sell_price = 0

        self.addminperiod(max(self.p.slow, self.p.signal_period, self.p.momentum_period))

    def next(self):
        # Reset signal markers
        self.lines.buy_signal[0] = float('nan')
        self.lines.sell_signal[0] = float('nan')

        # Get impulse signals
        signals = self.impulse_macd.get_signals()
        impulse_signal = signals['impulse_signal']
        impulse_strength = signals['impulse_strength']
        histogram = signals['histogram']

        # Update signal strength line
        self.lines.signal_strength[0] = impulse_strength

        # Generate buy signal
        if (impulse_signal in [1, 0.5] and
            impulse_strength >= self.p.strength_threshold and
            (not self.p.require_confirmation or histogram > 0) and
            not self.buy_active):

            self.lines.buy_signal[0] = self.data.low[0] * 0.97  # Place below price
            self.buy_active = True
            self.sell_active = False
            self.last_buy_price = self.data.close[0]

        # Generate sell signal
        elif (impulse_signal in [-1, -0.5] and
              impulse_strength >= self.p.strength_threshold and
              (not self.p.require_confirmation or histogram < 0) and
              not self.sell_active):

            self.lines.sell_signal[0] = self.data.high[0] * 1.03  # Place above price
            self.sell_active = True
            self.buy_active = False
            self.last_sell_price = self.data.close[0]

        # Reset active signals if conditions change
        current_price = self.data.close[0]

        if self.buy_active:
            # Cancel buy if impulse turns bearish or price drops significantly
            if (impulse_signal in [-1, -0.5] or
                (current_price < self.last_buy_price * 0.98)):
                self.buy_active = False

        if self.sell_active:
            # Cancel sell if impulse turns bullish or price rises significantly
            if (impulse_signal in [1, 0.5] or
                (current_price > self.last_sell_price * 1.02)):
                self.sell_active = False

    def get_current_signal(self):
        """Get current trading signal"""
        return {
            'buy_signal': self.buy_active,
            'sell_signal': self.sell_active,
            'signal_strength': self.lines.signal_strength[0],
            'last_buy_price': self.last_buy_price,
            'last_sell_price': self.last_sell_price,
            'impulse_signals': self.impulse_macd.get_signals(),
        }


class ImpulseMACDZeroLineCross(bt.Indicator):
    """
    Impulse MACD Zero Line Crossover Signal
    Specialized version that focuses on zero-line crossovers with impulse confirmation
    """
    lines = ('macd', 'zero_cross_signal', 'impulse_confirmation')

    params = (
        ('fast', 12),
        ('slow', 26),
        ('signal_period', 9),
        ('momentum_period', 10),
        ('impulse_period', 5),
        ('confirmation_bars', 2),  # Bars of confirmation required
        ('plot_macd', True),  # Plot MACD line
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Impulse MACD Zero Cross',
        plotlinelabels=True,
    )

    plotlines = dict(
        macd=dict(
            _name='MACD',
            color='blue',
            linewidth=1.5,
            _plotskip=lambda self: not self.p.plot_macd,
        ),
        zero_cross_signal=dict(
            _name='Zero Cross',
            marker='s',
            markersize=8,
            color='orange',
            fillstyle='full',
            linestyle='None',
            _plotskip=False,
        ),
        impulse_confirmation=dict(
            _name='Impulse',
            marker='o',
            markersize=6,
            color='green',
            fillstyle='full',
            linestyle='None',
            _plotskip=False,
        ),
    )

    def __init__(self):
        # Create ImpulseMACD
        self.impulse_macd = ImpulseMACD(
            self.data,
            fast=self.p.fast,
            slow=self.p.slow,
            signal_period=self.p.signal_period,
            momentum_period=self.p.momentum_period,
            impulse_period=self.p.impulse_period,
        )

        # Zero line crossover tracking
        self.above_zero = False
        self.below_zero = False
        self.cross_above_count = 0
        self.cross_below_count = 0

        self.addminperiod(max(self.p.slow, self.p.signal_period, self.p.momentum_period))

    def next(self):
        # Get MACD value
        macd_value = self.impulse_macd.lines.macd[0]
        self.lines.macd[0] = macd_value

        # Reset signal markers
        self.lines.zero_cross_signal[0] = float('nan')
        self.lines.impulse_confirmation[0] = float('nan')

        # Check zero line crossover
        if not math.isnan(macd_value):
            # Cross above zero
            if macd_value > 0 and not self.above_zero:
                self.cross_above_count += 1
                if self.cross_above_count >= self.p.confirmation_bars:
                    self.lines.zero_cross_signal[0] = 0  # Place at zero line
                    self.above_zero = True
                    self.below_zero = False
            elif macd_value <= 0:
                self.above_zero = False
                self.cross_above_count = 0

            # Cross below zero
            if macd_value < 0 and not self.below_zero:
                self.cross_below_count += 1
                if self.cross_below_count >= self.p.confirmation_bars:
                    self.lines.zero_cross_signal[0] = 0  # Place at zero line
                    self.below_zero = True
                    self.above_zero = False
            elif macd_value >= 0:
                self.below_zero = False
                self.cross_below_count = 0

        # Impulse confirmation
        impulse_signal = self.impulse_macd.lines.impulse_signal[0]
        if impulse_signal != 0:
            # Place confirmation marker at MACD level
            self.lines.impulse_confirmation[0] = macd_value

    def get_cross_signals(self):
        """Get zero cross signals with impulse confirmation"""
        signals = {
            'macd_above_zero': self.above_zero,
            'macd_below_zero': self.below_zero,
            'cross_above_count': self.cross_above_count,
            'cross_below_count': self.cross_below_count,
            'impulse_signal': self.impulse_macd.lines.impulse_signal[0],
            'impulse_strength': self.impulse_macd.lines.impulse_strength[0],
        }

        # Generate combined signals
        if self.above_zero and self.impulse_macd.is_bullish_impulse():
            signals['buy_signal'] = True
            signals['signal_type'] = 'bullish_zero_cross'
        elif self.below_zero and self.impulse_macd.is_bearish_impulse():
            signals['sell_signal'] = True
            signals['signal_type'] = 'bearish_zero_cross'
        else:
            signals['buy_signal'] = False
            signals['sell_signal'] = False
            signals['signal_type'] = 'none'

        return signals


class ImpulseMACDMultiTimeframe(bt.Indicator):
    """
    Impulse MACD with multiple timeframe confirmation
    Uses higher timeframe to confirm signals
    """
    lines = ('impulse_signal', 'confirmation_strength', 'multi_tf_signal')

    params = (
        ('fast', 12),
        ('slow', 26),
        ('signal_period', 9),
        ('momentum_period', 10),
        ('higher_tf_data', None),  # Higher timeframe data feed
        ('confirmation_weight', 0.7),  # Weight of higher TF confirmation
        ('plot_signals', True),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Multi TF Impulse MACD',
        plotlinelabels=True,
    )

    plotlines = dict(
        impulse_signal=dict(
            _name='Impulse',
            color='blue',
            linewidth=1,
            _plotskip=False,
        ),
        confirmation_strength=dict(
            _name='Confirmation',
            color='green',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        multi_tf_signal=dict(
            _name='Multi TF',
            marker='*',
            markersize=10,
            color='gold',
            fillstyle='full',
            linestyle='None',
            _plotskip=lambda self: not self.p.plot_signals,
        ),
    )

    def __init__(self):
        # Primary timeframe ImpulseMACD
        self.impulse_macd = ImpulseMACD(
            self.data,
            fast=self.p.fast,
            slow=self.p.slow,
            signal_period=self.p.signal_period,
            momentum_period=self.p.momentum_period,
        )

        # Higher timeframe MACD (if provided)
        if self.p.higher_tf_data:
            self.higher_tf_macd = btind.MACD(
                self.p.higher_tf_data.close,
                period_me1=self.p.fast,
                period_me2=self.p.slow,
                period_signal=self.p.signal_period
            )

        # Signal alignment tracking
        self.signal_alignment = 0
        self.confirmed_signals = []

        self.addminperiod(max(self.p.slow, self.p.signal_period, self.p.momentum_period))

    def next(self):
        # Get primary signals
        primary_impulse = self.impulse_macd.lines.impulse_signal[0]
        primary_strength = self.impulse_macd.lines.impulse_strength[0]

        self.lines.impulse_signal[0] = primary_impulse

        # Check higher timeframe confirmation if available
        confirmation = 0
        if hasattr(self, 'higher_tf_macd'):
            higher_tf_macd = self.higher_tf_macd.macd[0]
            higher_tf_signal = self.higher_tf_macd.signal[0]

            if not math.isnan(higher_tf_macd) and not math.isnan(higher_tf_signal):
                # Higher TF bullish if MACD above signal
                higher_tf_bullish = higher_tf_macd > higher_tf_signal
                higher_tf_bearish = higher_tf_macd < higher_tf_signal

                # Check alignment
                if (primary_impulse > 0 and higher_tf_bullish):
                    confirmation = self.p.confirmation_weight
                elif (primary_impulse < 0 and higher_tf_bearish):
                    confirmation = self.p.confirmation_weight
                elif (primary_impulse != 0):
                    # Opposite signals
                    confirmation = -self.p.confirmation_weight * 0.5

        self.lines.confirmation_strength[0] = confirmation

        # Generate multi-timeframe signal
        self.lines.multi_tf_signal[0] = float('nan')

        if abs(primary_impulse) > 0.5 and confirmation > 0:
            # Strong confirmed signal
            combined_strength = primary_strength * (1 + confirmation)
            if combined_strength > 50:  # Threshold
                self.lines.multi_tf_signal[0] = primary_impulse * 0.1  # Place near zero

    def get_multi_tf_signals(self):
        """Get multi-timeframe signals"""
        signals = {
            'primary_impulse': self.lines.impulse_signal[0],
            'primary_strength': self.impulse_macd.lines.impulse_strength[0],
            'confirmation': self.lines.confirmation_strength[0],
            'combined_strength': (self.impulse_macd.lines.impulse_strength[0] *
                                 (1 + self.lines.confirmation_strength[0])),
        }

        # Generate trading signal
        if (abs(signals['primary_impulse']) > 0.5 and
            signals['confirmation'] > 0 and
            signals['combined_strength'] > 50):

            if signals['primary_impulse'] > 0:
                signals['buy_signal'] = True
                signals['signal_quality'] = 'high'
            else:
                signals['sell_signal'] = True
                signals['signal_quality'] = 'high'
        else:
            signals['buy_signal'] = False
            signals['sell_signal'] = False
            signals['signal_quality'] = 'low'

        return signals


# Usage examples for your strategy
"""
# In your MaCrossStrategy __init__ method:

# Option 1: Full Impulse MACD with all components
self.impulse_macd = ImpulseMACD(
    self.data0,
    fast=12,
    slow=26,
    signal_period=9,
    momentum_period=10,
    impulse_period=5,
    plot_momentum=True,
    plot_impulse_line=True,
    color_histogram=True,
)

# Option 2: Impulse MACD histogram only (clean visualization)
self.impulse_macd = ImpulseMACDHistogram(
    self.data0,
    fast=12,
    slow=26,
    signal_period=9,
    momentum_period=10,
    impulse_period=5,
    color_bullish='green',
    color_bearish='red',
    color_weak_bull='lightgreen',
    color_weak_bear='lightcoral',
)

# Option 3: Impulse MACD signals on main chart
self.impulse_signals = ImpulseMACDSignal(
    self.data0,
    fast=12,
    slow=26,
    signal_period=9,
    momentum_period=10,
    impulse_period=5,
    strength_threshold=30,
    require_confirmation=True,
    plot_on_main=True,
)

# Option 4: Zero-line crossover signals
self.zero_cross = ImpulseMACDZeroLineCross(
    self.data0,
    fast=12,
    slow=26,
    signal_period=9,
    momentum_period=10,
    impulse_period=5,
    confirmation_bars=2,
    plot_macd=True,
)

# Option 5: Multi-timeframe confirmation (requires higher TF data)
if hasattr(self, 'data1'):  # Assuming data1 is higher timeframe
    self.multi_tf = ImpulseMACDMultiTimeframe(
        self.data0,
        fast=12,
        slow=26,
        signal_period=9,
        momentum_period=10,
        higher_tf_data=self.data1,
        confirmation_weight=0.7,
        plot_signals=True,
    )

# Configure plotting
self.impulse_macd.plotinfo.plotname = "Impulse MACD"
self.impulse_macd.plotinfo.subplot = True

# For signals on main chart:
if hasattr(self, 'impulse_signals'):
    self.impulse_signals.plotinfo.subplot = False
    self.impulse_signals.plotinfo.plotname = "Impulse Signals"

# Use in trading logic
def next(self):
    # Get impulse signals
    signals = self.impulse_macd.get_signals()

    if signals['buy_signal'] and not self.position:
        self.buy()
    elif signals['sell_signal'] and self.position:
        self.sell()

    # Or use signal markers
    if hasattr(self, 'impulse_signals'):
        if self.impulse_signals.buy_active:
            if not self.position:
                self.buy()
        elif self.impulse_signals.sell_active:
            if self.position:
                self.sell()

# Check impulse strength
strength = self.impulse_macd.get_impulse_strength()
if strength > 50:
    print(f"Strong impulse signal: {strength}")

# Zero-line cross signals
if hasattr(self, 'zero_cross'):
    cross_signals = self.zero_cross.get_cross_signals()
    if cross_signals.get('buy_signal'):
        print("Bullish zero cross with impulse confirmation")
"""
