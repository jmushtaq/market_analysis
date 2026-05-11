import backtrader as bt
import backtrader.indicators as btind


class TrendContinuation(bt.Indicator):
    """
    Trend Continuation Indicator

    Generates BUY/SELL signals based on:
    1. EMA crossover (configurable periods)
    2. Price move > X% within last N candles (using MovePercentIndicator logic)
    3. VCP Signal > threshold
    4. Dual Stochastic RSI TF2 > TF1 signal

    Signal values:
    - +1: BUY signal (trend continuation long)
    - 0: Do nothing
    - -1: SELL signal (trend continuation short)
    """

    lines = (
        'signal',           # Main signal (-1, 0, +1)
        'ema_signal',       # EMA crossover signal (-1, 0, +1)
        'move_signal',      # Price move signal (0 or 1)
        'vcp_signal',       # VCP condition signal (0 or 1)
        'stoch_signal',     # Stochastic condition signal (-1, 0, +1)
        'signal_strength',  # Overall signal strength (0-100)
    )

    params = (
        ('ema_fast_period', 50),          # Fast EMA period
        ('ema_slow_period', 150),         # Slow EMA period
        ('move_lookback', 50),            # Lookback for percentage move
        ('move_threshold', 3.0),          # Required percentage move
        ('vcp_threshold', 70),            # VCP signal threshold
        ('use_vcp', True),                # Use VCP condition
        ('use_stoch', True),              # Use Stochastic condition
        ('use_move', True),               # Use price move condition
        ('require_all', True),            # Require all conditions for signal
        ('signal_duration', 5),           # Bars to hold signal active
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Trend Continuation',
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
        ema_signal=dict(
            _name='EMA Signal',
            color='cyan',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        move_signal=dict(
            _name='Move Signal',
            color='green',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        vcp_signal=dict(
            _name='VCP Signal',
            color='orange',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        stoch_signal=dict(
            _name='Stoch Signal',
            color='magenta',
            linewidth=1,
            alpha=0.6,
            _plotskip=True,
        ),
        signal_strength=dict(
            _name='Signal Strength',
            color='gray',
            linewidth=1,
            linestyle='--',
            alpha=0.4,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Calculate EMAs
        self.ema_fast = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.ema_fast_period)
        self.ema_slow = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.ema_slow_period)

        # Initialize signal tracking
        self.signal_active = False
        self.active_signal = 0
        self.signal_counter = 0

        # Buffers for calculations
        self.move_percent_buffer = []
        self.price_buffer = []

        # For tracking max/min prices in lookback window
        self.lookback_high = btind.Highest(self.data.high, period=self.p.move_lookback)
        self.lookback_low = btind.Lowest(self.data.low, period=self.p.move_lookback)

        # State for external indicators (to be set by strategy)
        self.vcp_indicator = None
        self.dual_stoch_indicator = None
        self.move_percent_indicator = None

    def set_vcp_indicator(self, vcp_ind):
        """Set the VCP indicator reference"""
        self.vcp_indicator = vcp_ind

    def set_dual_stoch_indicator(self, stoch_ind):
        """Set the Dual Stochastic RSI indicator reference"""
        self.dual_stoch_indicator = stoch_ind

    def set_move_percent_indicator(self, move_ind):
        """Set the Move Percent indicator reference"""
        self.move_percent_indicator = move_ind

    def _check_ema_condition(self):
        """Check EMA crossover condition"""
        if len(self) < self.p.ema_slow_period:
            return 0

        ema_fast_val = self.ema_fast[0]
        ema_slow_val = self.ema_slow[0]

        if ema_fast_val > ema_slow_val:
            return 1  # BUY signal from EMA
        elif ema_fast_val < ema_slow_val:
            return -1  # SELL signal from EMA
        else:
            return 0

    def _check_move_condition(self):
        """Check price move > threshold condition"""
        if not self.p.use_move:
            return 1  # Always true if not using move condition

        if len(self) < self.p.move_lookback:
            return 0

        # Method 1: Use external MovePercentIndicator if available
        if self.move_percent_indicator is not None:
            try:
                # Try to access move_percent line
                move_pct = self.move_percent_indicator.lines.move_percent[0]
                if move_pct > self.p.move_threshold:
                    return 1
            except:
                pass

        # Method 2: Manual calculation as fallback
        current_price = self.data.close[0]
        lookback_low = self.lookback_low[0]
        lookback_high = self.lookback_high[0]

        # Calculate percentage moves from recent extremes
        move_up_pct = ((current_price - lookback_low) / lookback_low * 100) if lookback_low > 0 else 0
        move_down_pct = ((lookback_high - current_price) / lookback_high * 100) if lookback_high > 0 else 0

        # Check if either move exceeds threshold
        if move_up_pct > self.p.move_threshold or move_down_pct > self.p.move_threshold:
            return 1

        return 0

    def _check_vcp_condition(self):
        """Check VCP signal > threshold condition"""
        if not self.p.use_vcp or self.vcp_indicator is None:
            return 1  # Always true if not using VCP

        try:
            # Access VCP signal line (assuming it's named vcp_signal)
            vcp_signal = self.vcp_indicator.lines.vcp_signal[0]
            if vcp_signal > self.p.vcp_threshold:
                return 1
        except AttributeError:
            # Try alternative line names
            try:
                vcp_signal = self.vcp_indicator.lines.signal[0]
                if vcp_signal > self.p.vcp_threshold:
                    return 1
            except:
                pass

        return 0

    def _check_stoch_condition(self, ema_direction):
        """Check Dual Stochastic RSI condition: TF2 > TF1"""
        if not self.p.use_stoch or self.dual_stoch_indicator is None:
            return 1 if ema_direction != 0 else 0

        try:
            # Access Dual Stochastic RSI lines
            stoch1_k = self.dual_stoch_indicator.lines.stoch1_k[0]
            stoch2_k = self.dual_stoch_indicator.lines.stoch2_k[0]

            if ema_direction == 1:  # BUY condition
                # For BUY: TF2 should be greater than TF1
                return 1 if stoch2_k > stoch1_k else 0
            elif ema_direction == -1:  # SELL condition
                # For SELL: TF2 should be less than TF1
                return 1 if stoch2_k < stoch1_k else 0
            else:
                return 0
        except AttributeError:
            return 0

    def _calculate_signal_strength(self, ema_sig, move_sig, vcp_sig, stoch_sig):
        """Calculate overall signal strength (0-100)"""
        strength = 0

        # EMA signal contribution (max 40)
        if ema_sig != 0:
            strength += 40

        # Move condition contribution (max 20)
        if move_sig:
            strength += 20

        # VCP condition contribution (max 20)
        if vcp_sig:
            strength += 20

        # Stochastic condition contribution (max 20)
        if stoch_sig:
            strength += 20

        return strength

    def next(self):
        # Check individual conditions
        ema_signal = self._check_ema_condition()
        move_signal = self._check_move_condition()
        vcp_signal = self._check_vcp_condition()
        stoch_signal = self._check_stoch_condition(ema_signal)

        # Set line values for individual signals
        self.lines.ema_signal[0] = ema_signal
        self.lines.move_signal[0] = move_signal
        self.lines.vcp_signal[0] = vcp_signal
        self.lines.stoch_signal[0] = stoch_signal if ema_signal != 0 else 0

        # Calculate signal strength
        signal_strength = self._calculate_signal_strength(
            ema_signal, move_signal, vcp_signal, stoch_signal
        )
        self.lines.signal_strength[0] = signal_strength

        # Determine final signal
        final_signal = 0

        if self.p.require_all:
            # Require ALL conditions to be met
            if (ema_signal != 0 and move_signal and vcp_signal and stoch_signal):
                final_signal = ema_signal
        else:
            # Use weighted approach based on signal strength
            if signal_strength >= 70:  # At least 70% strength
                final_signal = ema_signal

        # Handle active signal duration
        if final_signal != 0:
            self.signal_active = True
            self.active_signal = final_signal
            self.signal_counter = 0
        elif self.signal_active:
            self.signal_counter += 1
            if self.signal_counter <= self.p.signal_duration:
                final_signal = self.active_signal
            else:
                self.signal_active = False
                self.active_signal = 0

        # Set final signal line
        self.lines.signal[0] = final_signal

        # Update buffers
        current_price = self.data.close[0]
        self.price_buffer.append(current_price)
        if len(self.price_buffer) > self.p.move_lookback * 2:
            self.price_buffer.pop(0)

    def get_signal_status(self):
        """Get current signal status"""
        return {
            'signal': self.lines.signal[0],
            'ema_signal': self.lines.ema_signal[0],
            'move_signal': bool(self.lines.move_signal[0]),
            'vcp_signal': bool(self.lines.vcp_signal[0]),
            'stoch_signal': self.lines.stoch_signal[0],
            'signal_strength': self.lines.signal_strength[0],
            'ema_fast': self.ema_fast[0] if len(self) >= self.p.ema_fast_period else None,
            'ema_slow': self.ema_slow[0] if len(self) >= self.p.ema_slow_period else None,
            'signal_active': self.signal_active,
            'active_signal': self.active_signal,
            'signal_counter': self.signal_counter,
        }

    def _plotlabel(self):
        """Return labels for the legend"""
        labels = [
            f'Trend Continuation (EMA{self.p.ema_fast_period}/{self.p.ema_slow_period})',
            f'Move: {self.p.move_threshold}% in {self.p.move_lookback} bars',
            f'VCP > {self.p.vcp_threshold}',
        ]
        if not self.p.require_all:
            labels.append('Weighted Mode')
        return labels


# Alternative: Simple version without external dependencies
class SimpleTrendContinuation(bt.Indicator):
    """
    Simple Trend Continuation Indicator
    (Self-contained version that calculates everything internally)
    """

    lines = ('signal',)

    params = (
        ('ema_fast_period', 50),
        ('ema_slow_period', 150),
        ('move_lookback', 20),
        ('move_threshold', 3.0),
    )

    plotinfo = dict(
        subplot=True,
        plotname='Simple Trend Continuation',
        plothlines=[-1, 0, 1],
    )

    def __init__(self):
        # EMAs
        self.ema_fast = btind.EMA(self.data.close, period=self.p.ema_fast_period)
        self.ema_slow = btind.EMA(self.data.close, period=self.p.ema_slow_period)

        # For move detection
        self.highest = btind.Highest(self.data.high, period=self.p.move_lookback)
        self.lowest = btind.Lowest(self.data.low, period=self.p.move_lookback)

        # Simple Stochastic for demonstration (replace with your actual indicator)
        self.stoch = btind.Stochastic(self.data, period=14)

    def next(self):
        if len(self) < max(self.p.ema_slow_period, self.p.move_lookback, 14):
            self.lines.signal[0] = 0
            return

        # EMA condition
        ema_condition = 1 if self.ema_fast[0] > self.ema_slow[0] else -1

        # Move condition
        current_price = self.data.close[0]
        move_up_pct = ((current_price - self.lowest[0]) / self.lowest[0] * 100) if self.lowest[0] > 0 else 0
        move_down_pct = ((self.highest[0] - current_price) / self.highest[0] * 100) if self.highest[0] > 0 else 0

        move_condition = move_up_pct > self.p.move_threshold or move_down_pct > self.p.move_threshold

        # Simple condition (replace with your VCP and Stochastic conditions)
        stoch_condition = self.stoch.percK[0] > self.stoch.percD[0]

        # Generate signal
        if ema_condition == 1 and move_condition and stoch_condition:
            self.lines.signal[0] = 1
        elif ema_condition == -1 and move_condition and not stoch_condition:
            self.lines.signal[0] = -1
        else:
            self.lines.signal[0] = 0


# Usage example for your strategy:
"""
In your strategy's __init__ method:

# Create the indicators
self.vcp = VolatilityContractionPattern(self.data1)
self.move_percent = MovePercentIndicator(self.data0)
self.dual_stoch = DualDataStochRSI(self.data1, self.data2)

# Create the TrendContinuation indicator
self.trend_cont = TrendContinuation(self.data0)

# Link external indicators
self.trend_cont.set_vcp_indicator(self.vcp)
self.trend_cont.set_move_percent_indicator(self.move_percent)
self.trend_cont.set_dual_stoch_indicator(self.dual_stoch)

# Configure parameters
self.trend_cont.params.ema_fast_period = 50
self.trend_cont.params.ema_slow_period = 150
self.trend_cont.params.move_threshold = 3.0
self.trend_cont.params.vcp_threshold = 70

# In your strategy logic, check the signal:
if self.trend_cont.lines.signal[0] == 1:
    # BUY signal
    pass
elif self.trend_cont.lines.signal[0] == -1:
    # SELL signal
    pass
"""
