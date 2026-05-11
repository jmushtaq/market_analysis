import backtrader as bt
import backtrader.indicators as btind
import backtrader.talib as talib
import numpy as np


class EMAPullbackStrategy(bt.Indicator):
    """
    EMA Pullback Strategy Indicator

    Identifies:
    1. Price moves by X% (configurable)
    2. Retracement to 9 EMA with touch/close below/above (configurable)
    3. Reversal candle closing in trend direction
    4. Optional Stochastic RSI confirmation
    5. Trend direction based on EMAs 55 and 89

    Trading Rules:
    - Long: Price moves up X%, pulls back to 9 EMA, then closes above 9 EMA
    - Short: Price moves down X%, pulls back to 9 EMA, then closes below 9 EMA
    - Confirmed by Stochastic RSI (optional)
    - Only in trend direction (EMA55 > EMA89 for long, EMA55 < EMA89 for short)
    """

    lines = (
        'signal',           # Main signal (0: no signal, 1: buy, -1: sell)
        'signal_strength',  # Signal strength (0-100)
        'trend_direction',  # 1: uptrend, -1: downtrend, 0: neutral
        'move_percent',     # Percentage move from swing point (scaled 0-100)
        'ema_touch',        # EMA touch condition (0-100)
        'continuation',     # Continuation confirmation (0-100)
        'stoch_rsi_conf',   # Stochastic RSI confirmation (0-100)
        'setup_complete',   # All conditions met (0-100)
    )

    params = (
        ('move_percent', 3.0),          # Required percentage move
        ('ema_period', 21),             # EMA period for pullback
        ('ema_med_period', 100),        # EMA 55 period for trend
        ('ema_slow_period', 200),       # EMA 89 period for trend
        ('touch_type', 'close'),        # 'touch' or 'close' for EMA condition
        ('use_stoch_rsi', True),        # Use Stochastic RSI confirmation
        ('stoch_rsi_period', 14),       # Stochastic RSI period
        ('stoch_rsi_smooth_k', 3),      # Stochastic RSI %K smoothing
        ('stoch_rsi_smooth_d', 3),      # Stochastic RSI %D smoothing
        ('stoch_rsi_oversold', 20),     # Oversold level
        ('stoch_rsi_overbought', 80),   # Overbought level
        ('lookback_period', 20),        # Lookback for swing points
        ('min_move_bars', 5),           # Minimum bars for the move
        ('max_move_bars', 50),          # Maximum bars for the move
        ('require_trend', True),        # Require trend alignment
        ('signal_duration', 5),         # Bars to hold signal active
    )

    plotinfo = dict(
        subplot=True,
        plotname='EMA Pullback Strategy',
        plotlinelabels=True,
        plotymargin=0.05,
        plothlines=[-100, -50, 0, 50, 100],
        plotyticks=[-100, -50, 0, 50, 100],
    )

    plotlines = dict(
        signal=dict(
            _name='Signal',
            color='blue',
            linewidth=2,
            _plotskip=False,
        ),
        signal_strength=dict(
            _name='Signal Strength',
            color='green',
            linewidth=1,
            linestyle='--',
            alpha=0.7,
            _plotskip=False,
        ),
        trend_direction=dict(
            _name='Trend Direction',
            color='gray',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        move_percent=dict(
            _name='Move %',
            color='cyan',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        ema_touch=dict(
            _name='EMA Touch',
            color='orange',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        continuation=dict(
            _name='Continuation',
            color='magenta',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        stoch_rsi_conf=dict(
            _name='Stoch RSI',
            color='red',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        setup_complete=dict(
            _name='Setup Complete',
            color='darkgreen',
            linewidth=0,
            marker='o',
            markersize=10,
            fillstyle='full',
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Calculate EMAs
        self.ema9 = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.ema_period)
        self.ema55 = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.ema_med_period)
        self.ema89 = btind.ExponentialMovingAverage(
            self.data.close, period=self.p.ema_slow_period)

        # Calculate Stochastic RSI if enabled
        self.stoch_rsi = None
        if self.p.use_stoch_rsi:
            try:
                # Try to use talib if available
                self.stoch_rsi = talib.STOCHRSI(
                    self.data.close,
                    timeperiod=self.p.stoch_rsi_period,
                    fastk_period=self.p.stoch_rsi_smooth_k,
                    fastd_period=self.p.stoch_rsi_smooth_d
                )
            except (AttributeError, ImportError):
                # Fallback to manual calculation if talib not available
                print("TA-Lib not available, implementing manual Stochastic RSI")
                self.stoch_rsi = self._manual_stoch_rsi()

        # For tracking swing points
        self.swing_low = btind.Lowest(self.data.low, period=self.p.lookback_period)
        self.swing_high = btind.Highest(self.data.high, period=self.p.lookback_period)

        # State tracking
        self.move_detected = False
        self.move_direction = 0  # 1: up, -1: down
        self.move_start_price = 0
        self.move_start_idx = 0
        self.pullback_detected = False
        self.continuation_detected = False
        self.signal_active = False
        self.signal_counter = 0
        self.signal_direction = 0

        # Buffers for calculations
        self.move_buffer = []
        self.pullback_buffer = []
        self.continuation_buffer = []

    def _manual_stoch_rsi(self):
        """Manual implementation of Stochastic RSI"""
        # Calculate RSI
        rsi = btind.RSI(self.data.close, period=self.p.stoch_rsi_period)

        # Create a custom indicator that mimics STOCHRSI output
        class ManualStochRSI(bt.Indicator):
            lines = ('fastk', 'fastd')

            def __init__(self):
                # Calculate lowest and highest RSI
                self.lowest_rsi = btind.Lowest(rsi, period=self.p.stoch_rsi_period)
                self.highest_rsi = btind.Highest(rsi, period=self.p.stoch_rsi_period)

                # Calculate %K
                rsi_range = self.highest_rsi - self.lowest_rsi
                stoch_k = bt.If(rsi_range > 0, (rsi - self.lowest_rsi) / rsi_range * 100, 50)

                # Smooth %K
                self.lines.fastk = btind.SimpleMovingAverage(stoch_k, period=self.p.stoch_rsi_smooth_k)

                # Calculate %D
                self.lines.fastd = btind.SimpleMovingAverage(self.lines.fastk, period=self.p.stoch_rsi_smooth_d)

        return ManualStochRSI()

    def _calculate_trend_direction(self):
        """Calculate trend direction based on EMAs 55 and 89"""
        if len(self) < self.p.ema_slow_period:
            return 0

        ema55_current = self.ema55[0]
        ema89_current = self.ema89[0]

        # Check if EMAs are aligned
        if ema55_current > ema89_current:
            return 1  # Uptrend
        elif ema55_current < ema89_current:
            return -1  # Downtrend
        else:
            return 0  # Neutral

    def _detect_percentage_move(self):
        """Detect if price has moved by the required percentage"""
        if len(self) < self.p.lookback_period:
            return False, 0, 0

        # Find swing points within the move window
        lookback = min(len(self), self.p.lookback_period)

        # Find lowest low in the lookback period (excluding current bar)
        lowest_low = min(self.data.low.get(size=lookback)[:-1])
        # Find highest high in the lookback period (excluding current bar)
        highest_high = max(self.data.high.get(size=lookback)[:-1])

        current_price = self.data.close[0]

        # Calculate percentage moves
        move_up_pct = ((current_price - lowest_low) / lowest_low * 100) if lowest_low > 0 else 0
        move_down_pct = ((highest_high - current_price) / highest_high * 100) if highest_high > 0 else 0

        # Check if moves meet threshold
        if move_up_pct >= self.p.move_percent:
            return True, 1, move_up_pct
        elif move_down_pct >= self.p.move_percent:
            return True, -1, move_down_pct

        return False, 0, 0

    def _check_ema_touch(self):
        """Check if price touches or closes beyond the 9 EMA"""
        current_close = self.data.close[0]
        current_high = self.data.high[0]
        current_low = self.data.low[0]
        ema9_current = self.ema9[0]

        if self.p.touch_type == 'touch':
            # Touch condition: price touches EMA9
            if self.move_direction == 1:  # Uptrend pullback
                return current_low <= ema9_current <= current_high
            elif self.move_direction == -1:  # Downtrend pullback
                return current_low <= ema9_current <= current_high
        else:
            # Close condition: price closes beyond EMA9
            if self.move_direction == 1:  # Uptrend pullback
                return current_close <= ema9_current
            elif self.move_direction == -1:  # Downtrend pullback
                return current_close >= ema9_current

        return False

    def _check_continuation(self):
        """Check for continuation candle"""
        current_close = self.data.close[0]
        ema9_current = self.ema9[0]

        if self.move_direction == 1:  # Uptrend continuation
            return current_close > ema9_current
        elif self.move_direction == -1:  # Downtrend continuation
            return current_close < ema9_current

        return False

    def _check_stoch_rsi_confirmation(self):
        """Check Stochastic RSI confirmation"""
        if not self.p.use_stoch_rsi or self.stoch_rsi is None:
            return True

        if len(self) < self.p.stoch_rsi_period * 2:
            return False

        # Handle both talib and manual implementations
        if hasattr(self.stoch_rsi, 'fastk'):
            # talib version
            stoch_rsi_k = self.stoch_rsi.fastk[0]
        elif hasattr(self.stoch_rsi.lines, 'fastk'):
            # Manual version with lines
            stoch_rsi_k = self.stoch_rsi.lines.fastk[0]
        else:
            # Try direct access
            try:
                stoch_rsi_k = self.stoch_rsi[0]
            except:
                return False

        if self.move_direction == 1:  # Long confirmation
            # For long, want Stoch RSI to be oversold or rising from oversold
            oversold_condition = stoch_rsi_k <= self.p.stoch_rsi_oversold

            # Check if rising (need at least 2 bars of history)
            rising_condition = False
            if len(self) >= 2:
                if hasattr(self.stoch_rsi, 'fastk'):
                    prev_k = self.stoch_rsi.fastk[-1]
                elif hasattr(self.stoch_rsi.lines, 'fastk'):
                    prev_k = self.stoch_rsi.lines.fastk[-1]
                else:
                    try:
                        prev_k = self.stoch_rsi[-1]
                    except:
                        prev_k = stoch_rsi_k

                rising_condition = (stoch_rsi_k > prev_k and
                                   prev_k <= self.p.stoch_rsi_oversold)

            return oversold_condition or rising_condition
        elif self.move_direction == -1:  # Short confirmation
            # For short, want Stoch RSI to be overbought or falling from overbought
            overbought_condition = stoch_rsi_k >= self.p.stoch_rsi_overbought

            # Check if falling (need at least 2 bars of history)
            falling_condition = False
            if len(self) >= 2:
                if hasattr(self.stoch_rsi, 'fastk'):
                    prev_k = self.stoch_rsi.fastk[-1]
                elif hasattr(self.stoch_rsi.lines, 'fastk'):
                    prev_k = self.stoch_rsi.lines.fastk[-1]
                else:
                    try:
                        prev_k = self.stoch_rsi[-1]
                    except:
                        prev_k = stoch_rsi_k

                falling_condition = (stoch_rsi_k < prev_k and
                                    prev_k >= self.p.stoch_rsi_overbought)

            return overbought_condition or falling_condition

        return False

    def _calculate_signal_strength(self, move_pct, ema_touch, continuation, stoch_conf, trend_align):
        """Calculate overall signal strength (0-100)"""
        strength = 0

        # Move percentage contribution (max 30)
        move_score = min(30, (move_pct / self.p.move_percent) * 30)
        strength += move_score

        # EMA touch contribution (max 20)
        if ema_touch:
            strength += 20

        # Continuation contribution (max 20)
        if continuation:
            strength += 20

        # Stochastic RSI contribution (max 15)
        if stoch_conf:
            strength += 15

        # Trend alignment contribution (max 15)
        if trend_align:
            strength += 15

        return min(100, strength)

    def _reset_state(self):
        """Reset state variables"""
        self.move_detected = False
        self.move_direction = 0
        self.pullback_detected = False
        self.continuation_detected = False
        self.signal_active = False
        self.signal_counter = 0

    def next(self):
        # Calculate trend direction
        trend_dir = self._calculate_trend_direction()
        self.lines.trend_direction[0] = trend_dir * 100  # Scale to ±100

        # Detect percentage move
        move_detected, move_dir, move_pct = self._detect_percentage_move()

        # Update move detection
        if move_detected and not self.move_detected:
            self.move_detected = True
            self.move_direction = move_dir
            self.move_start_price = self.data.close[0]
            self.move_start_idx = len(self)

        # Scale move percentage for display - FIX: Use raw percentage values
        # Instead of scaling to 0-100, just use the raw percentage
        self.lines.move_percent[0] = move_pct

        # Check EMA touch condition
        ema_touch = False
        if self.move_detected:
            ema_touch = self._check_ema_touch()

        self.lines.ema_touch[0] = 100 if ema_touch else 0

        # Check continuation condition
        continuation = False
        if ema_touch:
            continuation = self._check_continuation()

        self.lines.continuation[0] = 100 if continuation else 0

        # Check Stochastic RSI confirmation
        stoch_conf = self._check_stoch_rsi_confirmation()
        stoch_conf_scaled = 100 if stoch_conf else 0
        self.lines.stoch_rsi_conf[0] = stoch_conf_scaled

        # Check trend alignment
        trend_align = False
        if self.p.require_trend:
            if self.move_direction == 1 and trend_dir == 1:
                trend_align = True
            elif self.move_direction == -1 and trend_dir == -1:
                trend_align = True
        else:
            trend_align = True

        # Calculate signal strength
        signal_strength = self._calculate_signal_strength(
            move_pct, ema_touch, continuation, stoch_conf, trend_align
        )
        self.lines.signal_strength[0] = signal_strength

        # Generate signal
        signal = 0
        setup_complete = False

        if (self.move_detected and ema_touch and continuation and
            stoch_conf and trend_align and signal_strength >= 70):

            setup_complete = True

            # Determine signal direction
            if self.move_direction == 1:
                signal = 1  # Buy signal
                self.signal_direction = 1
            elif self.move_direction == -1:
                signal = -1  # Sell signal
                self.signal_direction = -1

            # Activate signal
            self.signal_active = True
            self.signal_counter = 0

        # Handle active signal duration
        if self.signal_active:
            self.signal_counter += 1
            if self.signal_counter <= self.p.signal_duration:
                signal = self.signal_direction
            else:
                self._reset_state()

        # Set line values
        self.lines.signal[0] = signal * 100  # Scale to ±100 for display
        self.lines.setup_complete[0] = 100 if setup_complete else 0

        # Update buffers
        self.move_buffer.append(move_pct)
        self.pullback_buffer.append(1 if ema_touch else 0)
        self.continuation_buffer.append(1 if continuation else 0)

        # Limit buffer sizes
        if len(self.move_buffer) > 100:
            self.move_buffer.pop(0)
        if len(self.pullback_buffer) > 100:
            self.pullback_buffer.pop(0)
        if len(self.continuation_buffer) > 100:
            self.continuation_buffer.pop(0)

    def get_signal_status(self):
        """Get current signal status"""
        return {
            'signal': self.lines.signal[0] / 100,  # Convert back to ±1
            'signal_strength': self.lines.signal_strength[0],
            'trend_direction': self.lines.trend_direction[0] / 100,
            'move_percent': self.move_buffer[-1] if self.move_buffer else 0,
            'ema_touch': bool(self.lines.ema_touch[0] > 50),
            'continuation': bool(self.lines.continuation[0] > 50),
            'stoch_rsi_conf': bool(self.lines.stoch_rsi_conf[0] > 50),
            'setup_complete': bool(self.lines.setup_complete[0] > 50),
            'move_detected': self.move_detected,
            'move_direction': self.move_direction,
        }

    def _plotlabel(self):
        """Return labels for the legend"""
        labels = [f'EMA Pullback ({self.p.move_percent}% Move)']
        if self.p.use_stoch_rsi:
            labels.append('Stoch RSI ON')
        if self.p.require_trend:
            labels.append(f'Trend Filter: EMA{self.p.ema_med_period}/{self.p.ema_slow_period}')
        return labels


# Optional: Enhanced version with additional filters
class EnhancedEMAPullback(EMAPullbackStrategy):
    """
    Enhanced EMA Pullback with additional filters:
    - Volume confirmation
    - Multiple timeframe trend alignment
    - Pattern completion scoring
    """

    lines = ('volume_confirmation', 'pattern_score')

    params = (
        ('volume_multiplier', 1.5),      # Volume spike multiplier
        ('volume_lookback', 20),         # Volume lookback period
        ('pattern_score_threshold', 80), # Minimum pattern score
    )

    plotlines = dict(
        volume_confirmation=dict(
            _name='Volume Conf',
            color='brown',
            linewidth=1,
            alpha=0.7,
            _plotskip=False,
        ),
        pattern_score=dict(
            _name='Pattern Score',
            color='gold',
            linewidth=2,
            _plotskip=False,
        ),
    )

    def __init__(self):
        super().__init__()

        # Volume indicators
        self.avg_volume = btind.SimpleMovingAverage(
            self.data.volume, period=self.p.volume_lookback)

        # Additional state
        self.volume_spike = False

    def _check_volume_confirmation(self):
        """Check for volume confirmation on continuation"""
        if len(self) < self.p.volume_lookback:
            return False

        current_volume = self.data.volume[0]
        avg_volume = self.avg_volume[0]

        return current_volume > avg_volume * self.p.volume_multiplier

    def _calculate_pattern_score(self, base_strength, volume_conf):
        """Calculate enhanced pattern score"""
        score = base_strength

        # Add volume confirmation bonus
        if volume_conf:
            score = min(100, score + 20)

        # Add trend strength bonus
        trend_strength = abs(self.lines.trend_direction[0])
        score = min(100, score + (trend_strength * 0.2))

        return score

    def next(self):
        super().next()

        # Check volume confirmation
        volume_conf = self._check_volume_confirmation()
        self.lines.volume_confirmation[0] = 100 if volume_conf else 0

        # Calculate enhanced pattern score
        pattern_score = self._calculate_pattern_score(
            self.lines.signal_strength[0], volume_conf)
        self.lines.pattern_score[0] = pattern_score

        # Enhance signal based on pattern score
        if (self.lines.setup_complete[0] > 50 and
            pattern_score >= self.p.pattern_score_threshold):
            # Boost signal strength
            self.lines.signal_strength[0] = min(100, self.lines.signal_strength[0] + 10)


# Alternative: Simple version with just move_percent in separate indicator
class MovePercentIndicator(bt.Indicator):
    """
    Separate indicator to show move percentage in its own subplot
    """

    lines = ('move_percent',)

    params = (
        ('lookback_period', 20),
        ('move_percent_cap', 10.0),
    )

    plotinfo = dict(
        subplot=True,
        plotname='Move % Indicator',
        plotlinelabels=True,
        plotymargin=0.1,
        plothlines=[0, 2.5, 5],
        plotyticks=[0, 2.5, 5],
    )

    plotlines = dict(
        move_percent=dict(
            _name='Move %',
            color='red',
            linewidth=1,
            alpha=0.8,
        ),
    )

    def __init__(self):
        # For tracking swing points
        self.swing_low = btind.Lowest(self.data.low, period=self.p.lookback_period)
        self.swing_high = btind.Highest(self.data.high, period=self.p.lookback_period)

    def _calculate_percentage_move(self):
        """Calculate percentage move"""
        if len(self) < self.p.lookback_period:
            return 0

        # Find swing points within the move window
        lookback = min(len(self), self.p.lookback_period)

        # Find lowest low in the lookback period (excluding current bar)
        lowest_low = min(self.data.low.get(size=lookback)[:-1])
        # Find highest high in the lookback period (excluding current bar)
        highest_high = max(self.data.high.get(size=lookback)[:-1])

        current_price = self.data.close[0]

        # Calculate percentage moves
        move_up_pct = ((current_price - lowest_low) / lowest_low * 100) if lowest_low > 0 else 0
        move_down_pct = ((highest_high - current_price) / highest_high * 100) if highest_high > 0 else 0

        # Return the maximum move (absolute value)
        return max(move_up_pct, move_down_pct)

    def next(self):
        move_pct = self._calculate_percentage_move()
        # Cap the value for display
        self.lines.move_percent[0] = min(move_pct, self.p.move_percent_cap)

