import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


class TripleEMAConvergence(bt.Indicator):
    """
    Triple EMA Convergence/Divergence Indicator
    Detects when three lines (typically EMAs) are:
    - Strongly converging: Signal -1 (potential trend reversal/consolidation)
    - Strongly diverging: Signal +1 (strong trend established)
    - Neutral: Signal 0

    Signal Logic:
    +1: Fast > Medium > Slow (uptrend divergence) OR Fast < Medium < Slow (downtrend divergence) with strong spread
    -1: All three lines are close together (converging)
    0: Neutral state

    Lines:
    - signal: Main signal (-1, 0, +1)
    - convergence: Convergence strength (0-100)
    - divergence: Divergence strength (0-100)
    - spread_pct: Percentage spread between lines
    - alignment: Line alignment (-1, 0, +1)
    """

    lines = ('signal', 'convergence', 'divergence', 'spread_pct', 'alignment', 'fast_line', 'medium_line', 'slow_line')

    params = (
        ('fast_period', 10),     # Period for fast line
        ('medium_period', 20),   # Period for medium line
        ('slow_period', 50),     # Period for slow line
        ('convergence_threshold', 0.02),  # 2% max spread for convergence
        ('divergence_threshold', 0.05),   # 5% min spread for divergence
        ('alignment_strength', 0.7),      # Required alignment strength (0-1)
        ('use_ema', True),       # Use EMA (True) or SMA (False)
        ('smooth_signal', True), # Smooth signal output
        ('plot_lines', True),    # Plot the three lines
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Triple EMA Convergence',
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
        convergence=dict(
            _name='Convergence',
            color='green',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        divergence=dict(
            _name='Divergence',
            color='red',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        spread_pct=dict(
            _name='Spread %',
            color='gray',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        alignment=dict(
            _name='Alignment',
            color='purple',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        fast_line=dict(
            _name='Fast Line',
            color='cyan',
            linewidth=1,
            alpha=0.5,
            _plotskip=lambda self: not self.p.plot_lines,
        ),
        medium_line=dict(
            _name='Medium Line',
            color='blue',
            linewidth=1,
            alpha=0.5,
            _plotskip=lambda self: not self.p.plot_lines,
        ),
        slow_line=dict(
            _name='Slow Line',
            color='darkblue',
            linewidth=1,
            alpha=0.5,
            _plotskip=lambda self: not self.p.plot_lines,
        ),
    )

    def __init__(self):
        # Create the three moving averages
        if self.p.use_ema:
            self.fast = btind.ExponentialMovingAverage(
                self.data.close, period=self.p.fast_period
            )
            self.medium = btind.ExponentialMovingAverage(
                self.data.close, period=self.p.medium_period
            )
            self.slow = btind.ExponentialMovingAverage(
                self.data.close, period=self.p.slow_period
            )
        else:
            self.fast = btind.SimpleMovingAverage(
                self.data.close, period=self.p.fast_period
            )
            self.medium = btind.SimpleMovingAverage(
                self.data.close, period=self.p.medium_period
            )
            self.slow = btind.SimpleMovingAverage(
                self.data.close, period=self.p.slow_period
            )

        # Buffer for signal smoothing
        self.signal_buffer = []
        self.buffer_size = 3

        # Add minimum period
        self.addminperiod(max(self.p.fast_period, self.p.medium_period, self.p.slow_period))

    def _calculate_spread(self, fast_val, medium_val, slow_val):
        """Calculate spread percentage between the three lines"""
        if (math.isnan(fast_val) or math.isnan(medium_val) or math.isnan(slow_val)):
            return 0

        # Find max and min values
        max_val = max(fast_val, medium_val, slow_val)
        min_val = min(fast_val, medium_val, slow_val)

        # Calculate average for normalization
        avg_val = (fast_val + medium_val + slow_val) / 3.0

        if avg_val != 0:
            spread_pct = (max_val - min_val) / avg_val
            return spread_pct
        return 0

    def _calculate_alignment(self, fast_val, medium_val, slow_val):
        """
        Calculate line alignment:
        +1: Fast > Medium > Slow (perfect uptrend alignment)
        -1: Fast < Medium < Slow (perfect downtrend alignment)
        0: Mixed alignment
        Also returns alignment strength (0-1)
        """
        if (math.isnan(fast_val) or math.isnan(medium_val) or math.isnan(slow_val)):
            return 0, 0

        # Check perfect uptrend alignment
        if fast_val > medium_val > slow_val:
            # Calculate alignment strength - use relative differences
            # Make sure we're not dividing by zero
            if fast_val != 0 and medium_val != 0:
                strength = (
                    (fast_val - medium_val) / abs(fast_val) +
                    (medium_val - slow_val) / abs(medium_val)
                ) / 2.0
                return 1, max(0, min(1, abs(strength)))
            return 1, 0.7  # Default strength if we can't calculate

        # Check perfect downtrend alignment
        elif fast_val < medium_val < slow_val:
            # Calculate alignment strength
            if fast_val != 0 and medium_val != 0:
                strength = (
                    (medium_val - fast_val) / abs(fast_val) +
                    (slow_val - medium_val) / abs(medium_val)
                ) / 2.0
                return -1, max(0, min(1, abs(strength)))
            return -1, 0.7

        # Check partial alignments - FIXED LOGIC
        else:
            alignment_score = 0

            # Check if they're mostly aligned
            diff1 = fast_val - medium_val
            diff2 = medium_val - slow_val

            # If both differences have same sign, we have partial alignment
            if diff1 > 0 and diff2 > 0:
                # Partial uptrend alignment
                if fast_val != 0 and medium_val != 0:
                    strength = (abs(diff1)/abs(fast_val) + abs(diff2)/abs(medium_val)) / 2.0
                    return 0.5, max(0, min(1, strength))
                return 0.5, 0.5
            elif diff1 < 0 and diff2 < 0:
                # Partial downtrend alignment
                if fast_val != 0 and medium_val != 0:
                    strength = (abs(diff1)/abs(fast_val) + abs(diff2)/abs(medium_val)) / 2.0
                    return -0.5, max(0, min(1, strength))
                return -0.5, 0.5

            return 0, 0

    def _calculate_convergence_strength(self, spread_pct):
        """Calculate how strongly lines are converging (0-100)"""
        if spread_pct <= self.p.convergence_threshold:
            # Lines are converging
            convergence_strength = (1 - (spread_pct / self.p.convergence_threshold)) * 100
            return max(0, min(100, convergence_strength))
        return 0

    def _calculate_divergence_strength(self, spread_pct, alignment, alignment_strength):
        """Calculate how strongly lines are diverging (0-100)"""
        # FIXED: Changed from abs(alignment) >= to alignment_strength >=
        if (spread_pct >= self.p.divergence_threshold and
            alignment_strength >= self.p.alignment_strength):
            # Lines are diverging with good alignment
            divergence_strength = (
                (spread_pct / self.p.divergence_threshold) *
                alignment_strength * 100
            )
            return max(0, min(100, divergence_strength))
        return 0

    def next(self):
        # Get current values
        fast_val = self.fast[0]
        medium_val = self.medium[0]
        slow_val = self.slow[0]

        # Set line values for plotting
        self.lines.fast_line[0] = fast_val
        self.lines.medium_line[0] = medium_val
        self.lines.slow_line[0] = slow_val

        # Skip if not enough data
        if (math.isnan(fast_val) or math.isnan(medium_val) or math.isnan(slow_val)):
            self.lines.signal[0] = 0
            self.lines.convergence[0] = 0
            self.lines.divergence[0] = 0
            self.lines.spread_pct[0] = 0
            self.lines.alignment[0] = 0
            return

        # Calculate metrics
        spread_pct = self._calculate_spread(fast_val, medium_val, slow_val)
        alignment, alignment_strength = self._calculate_alignment(fast_val, medium_val, slow_val)
        convergence_strength = self._calculate_convergence_strength(spread_pct)
        divergence_strength = self._calculate_divergence_strength(spread_pct, alignment, alignment_strength)

        # Set metric lines
        self.lines.spread_pct[0] = spread_pct * 100  # Convert to percentage
        self.lines.alignment[0] = alignment
        self.lines.convergence[0] = convergence_strength
        self.lines.divergence[0] = divergence_strength

        # Determine main signal - FIXED LOGIC
        signal = 0

        # Strong convergence signal (-1)
        if convergence_strength > 70:
            signal = -1

        # Strong divergence signal (+1 or -1 based on alignment)
        elif divergence_strength > 70:
            # Positive signal for uptrend alignment, negative for downtrend
            if alignment > 0:  # Uptrend alignment
                signal = 1
            elif alignment < 0:  # Downtrend alignment
                signal = -1
            else:
                signal = 0

        # Weak signals (partial convergence/divergence)
        elif convergence_strength > 40:
            signal = -0.5
        elif divergence_strength > 40:
            if alignment > 0:
                signal = 0.5
            elif alignment < 0:
                signal = -0.5
            else:
                signal = 0

        # Smooth signal if enabled
        if self.p.smooth_signal:
            self.signal_buffer.append(signal)
            if len(self.signal_buffer) > self.buffer_size:
                self.signal_buffer.pop(0)

            if len(self.signal_buffer) > 0:
                # Use weighted average with recent signals having more weight
                weights = np.arange(1, len(self.signal_buffer) + 1)
                weighted_sum = sum(s * w for s, w in zip(self.signal_buffer, weights))
                weight_sum = sum(weights)
                smoothed_signal = weighted_sum / weight_sum

                # Round to nearest signal value
                if smoothed_signal > 0.75:
                    signal = 1
                elif smoothed_signal > 0.25:
                    signal = 0.5
                elif smoothed_signal < -0.75:
                    signal = -1
                elif smoothed_signal < -0.25:
                    signal = -0.5
                else:
                    signal = 0

        # Set final signal
        self.lines.signal[0] = signal

    def get_current_state(self):
        """Get detailed current state"""
        return {
            'signal': self.lines.signal[0],
            'convergence_strength': self.lines.convergence[0],
            'divergence_strength': self.lines.divergence[0],
            'spread_pct': self.lines.spread_pct[0],
            'alignment': self.lines.alignment[0],
            'fast_value': self.lines.fast_line[0],
            'medium_value': self.lines.medium_line[0],
            'slow_value': self.lines.slow_line[0],
            'is_converging': self.lines.convergence[0] > 50,
            'is_diverging': self.lines.divergence[0] > 50,
            'is_uptrend_aligned': self.lines.alignment[0] > 0,
            'is_downtrend_aligned': self.lines.alignment[0] < 0,
        }


class TripleLineConvergence(bt.Indicator):
    """
    Generalized Triple Line Convergence Indicator
    Works with ANY three input lines (not just EMAs)
    """

    lines = ('signal', 'convergence', 'divergence')

    params = (
        ('line1', None),  # First line (fast)
        ('line2', None),  # Second line (medium)
        ('line3', None),  # Third line (slow)
        ('convergence_threshold', 0.015),  # 1.5% for convergence
        ('divergence_threshold', 0.04),    # 4% for divergence
        ('alignment_threshold', 0.6),      # Alignment strength required
        ('signal_smoothing', 2),           # Bars to smooth signal
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Triple Line Convergence',
        plotlinelabels=True,
        plothlines=[-1, 0, 1],
    )

    plotlines = dict(
        signal=dict(
            color='blue',
            linewidth=2,
        ),
        convergence=dict(
            color='green',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
        divergence=dict(
            color='red',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Store the three input lines
        self.line1 = self.p.line1
        self.line2 = self.p.line2
        self.line3 = self.p.line3

        # Validate inputs
        if self.line1 is None or self.line2 is None or self.line3 is None:
            raise ValueError("All three lines must be provided")

        # Signal buffer for smoothing
        self.signal_history = []

        # Track previous states
        self.prev_spread = 0
        self.prev_alignment = 0

    def _calculate_metrics(self, val1, val2, val3):
        """Calculate all metrics from three values"""
        if (math.isnan(val1) or math.isnan(val2) or math.isnan(val3)):
            return 0, 0, 0, 0

        # Calculate spread
        max_val = max(val1, val2, val3)
        min_val = min(val1, val2, val3)
        avg_val = (val1 + val2 + val3) / 3.0

        if avg_val != 0:
            spread = (max_val - min_val) / avg_val
        else:
            spread = 0

        # Calculate alignment
        alignment = 0
        alignment_strength = 0

        # Perfect uptrend alignment
        if val1 > val2 > val3:
            alignment = 1
            if val1 != 0 and val2 != 0:
                alignment_strength = (
                    (val1 - val2) / abs(val1) +
                    (val2 - val3) / abs(val2)
                ) / 2.0

        # Perfect downtrend alignment
        elif val1 < val2 < val3:
            alignment = -1
            if val1 != 0 and val2 != 0:
                alignment_strength = (
                    (val2 - val1) / abs(val1) +
                    (val3 - val2) / abs(val2)
                ) / 2.0

        # Partial alignments
        else:
            diff1 = val1 - val2
            diff2 = val2 - val3

            if diff1 > 0 and diff2 > 0:
                alignment = 0.5
                if val1 != 0 and val2 != 0:
                    alignment_strength = (abs(diff1)/abs(val1) + abs(diff2)/abs(val2)) / 2.0
            elif diff1 < 0 and diff2 < 0:
                alignment = -0.5
                if val1 != 0 and val2 != 0:
                    alignment_strength = (abs(diff1)/abs(val1) + abs(diff2)/abs(val2)) / 2.0

        # Calculate convergence/divergence strengths
        convergence = 0
        divergence = 0

        if spread <= self.p.convergence_threshold:
            convergence = (1 - (spread / self.p.convergence_threshold)) * 100

        if (spread >= self.p.divergence_threshold and
            abs(alignment_strength) >= self.p.alignment_threshold):  # FIXED
            divergence = min(100, (spread / self.p.divergence_threshold) * 100)

        return spread, alignment, convergence, divergence

    def next(self):
        # Get current values
        val1 = self.line1[0]
        val2 = self.line2[0]
        val3 = self.line3[0]

        # Skip if missing data
        if (math.isnan(val1) or math.isnan(val2) or math.isnan(val3)):
            self.lines.signal[0] = 0
            self.lines.convergence[0] = 0
            self.lines.divergence[0] = 0
            return

        # Calculate metrics
        spread, alignment, convergence, divergence = self._calculate_metrics(val1, val2, val3)

        self.lines.convergence[0] = convergence
        self.lines.divergence[0] = divergence

        # Determine signal
        signal = 0

        # Strong convergence
        if convergence > 75:
            signal = -1

        # Strong divergence with alignment
        elif divergence > 75:
            if alignment > 0:
                signal = 1
            elif alignment < 0:
                signal = -1

        # Moderate signals
        elif convergence > 50:
            signal = -0.5
        elif divergence > 50:
            if alignment > 0:
                signal = 0.5
            elif alignment < 0:
                signal = -0.5

        # Smooth signal
        self.signal_history.append(signal)
        if len(self.signal_history) > self.p.signal_smoothing * 2:
            self.signal_history.pop(0)

        if len(self.signal_history) >= self.p.signal_smoothing:
            recent_signals = self.signal_history[-self.p.signal_smoothing:]

            # Use mode (most common signal) for smoothing
            from collections import Counter
            signal_counts = Counter(recent_signals)
            most_common = signal_counts.most_common(1)[0][0]

            # Only change signal if consistent
            if signal_counts[most_common] >= len(recent_signals) * 0.7:
                signal = most_common

        self.lines.signal[0] = signal


