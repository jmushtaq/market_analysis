import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class TripleEMAConvergence(bt.Indicator):
    """
    Indicator that detects convergence/alignment of triple EMAs by measuring
    convergence between two pairs: fast-medium (50-100) and medium-slow (100-150)
    and compares with higher timeframe 200 EMA for trend direction confirmation.
    """
    lines = ('signal', 'fast_medium_convergence', 'medium_slow_convergence')

    params = (
        ('ema1_period', 50),      # Fast EMA period
        ('ema2_period', 100),     # Medium EMA period
        ('ema3_period', 150),     # Slow EMA period
        ('htf_ema_period', 200),  # Higher timeframe EMA period
        ('convergence_threshold', 0.015),  # Max % difference for convergence (1.5%)
        ('min_convergence_strength', 0.4),  # Minimum convergence strength (40%)
        ('require_htf_confirmation', True),  # Require HTF EMA alignment
        ('gradient_lookback', 3),  # Bars to look back for gradient calculation
        ('min_gradient', 0.0005),  # Minimum gradient for direction
    )

    plotinfo = dict(
        subplot=True,
        plotname='Triple EMA Convergence',
        plotyticks=[-1, 0, 1],
    )

    plotlines = dict(
        signal=dict(
            _name='Signal',
            color='blue',
            linewidth=2,
            marker='o',
            markersize=8,
            fillstyle='full',
        ),
        fast_medium_convergence=dict(
            _name='Fast-Medium Conv',
            color='green',
            linewidth=1,
            linestyle='--',
            _plotskip=False,  # Enable for debugging
        ),
        medium_slow_convergence=dict(
            _name='Medium-Slow Conv',
            color='red',
            linewidth=1,
            linestyle='--',
            _plotskip=False,  # Enable for debugging
        ),
    )

    def __init__(self):
        # Calculate triple EMAs on primary data (self.data0)
        self.ema1 = btind.EMA(self.data0, period=self.p.ema1_period)
        self.ema2 = btind.EMA(self.data0, period=self.p.ema2_period)
        self.ema3 = btind.EMA(self.data0, period=self.p.ema3_period)

        # Calculate higher timeframe EMA (self.data1)
        self.htf_ema = btind.EMA(self.data1, period=self.p.htf_ema_period)

        # Store history for gradient calculation
        self.fm_spread_history = []
        self.ms_spread_history = []

    def _calculate_pair_convergence(self, ema_fast, ema_slow):
        """Calculate convergence between two EMAs"""
        if np.isnan(ema_fast[0]) or np.isnan(ema_slow[0]):
            return 0, 0  # Return zeros instead of None

        # Calculate spread
        spread = abs(ema_fast[0] - ema_slow[0])

        # Normalize by average price
        avg_price = (ema_fast[0] + ema_slow[0]) / 2
        if avg_price == 0:
            return 0, 0

        normalized_spread = spread / avg_price

        # Calculate convergence strength (0 to 1, higher means more converged)
        # If normalized_spread is less than threshold, convergence is strong
        convergence_strength = max(0, 1 - (normalized_spread / self.p.convergence_threshold))

        return normalized_spread, convergence_strength

    def _calculate_gradient(self, ema_fast, ema_slow, spread_history):
        """Calculate gradient (direction) of convergence"""
        if np.isnan(ema_fast[0]) or np.isnan(ema_slow[0]):
            return 0

        # Calculate current spread (with sign - important!)
        current_spread = ema_fast[0] - ema_slow[0]

        # Store in history
        spread_history.append(current_spread)
        if len(spread_history) > self.p.gradient_lookback:
            spread_history.pop(0)

        # Need at least 2 values to calculate gradient
        if len(spread_history) < 2:
            return 0

        # Simple gradient: change over lookback period
        # Positive gradient means fast EMA is rising faster than slow EMA (bullish)
        # Negative gradient means fast EMA is falling faster than slow EMA (bearish)
        gradient = (spread_history[-1] - spread_history[0]) / len(spread_history)

        # Normalize by current price for consistency
        avg_price = (ema_fast[0] + ema_slow[0]) / 2
        if avg_price != 0:
            normalized_gradient = gradient / avg_price
        else:
            normalized_gradient = 0

        return normalized_gradient

    def _get_ema_alignment(self):
        """Check if EMAs are aligned (all moving in same direction)"""
        # Simple alignment check: all EMAs above/below each other in correct order
        # For bullish: ema1 > ema2 > ema3
        # For bearish: ema1 < ema2 < ema3

        if np.isnan(self.ema1[0]) or np.isnan(self.ema2[0]) or np.isnan(self.ema3[0]):
            return 0

        # Check if EMAs are in bullish alignment (fastest above slowest)
        if self.ema1[0] > self.ema2[0] > self.ema3[0]:
            return 1  # Bullish alignment

        # Check if EMAs are in bearish alignment (fastest below slowest)
        elif self.ema1[0] < self.ema2[0] < self.ema3[0]:
            return -1  # Bearish alignment

        return 0  # Not aligned

    def _get_htf_ema_direction(self):
        """Get higher timeframe EMA direction"""
        if len(self.htf_ema) < 2 or np.isnan(self.htf_ema[0]) or np.isnan(self.htf_ema[-1]):
            return 0

        # Simple direction based on slope
        lookback = min(5, len(self.htf_ema))
        if lookback > 1:
            if self.htf_ema[0] > self.htf_ema[-lookback]:
                return 1  # Up
            elif self.htf_ema[0] < self.htf_ema[-lookback]:
                return -1  # Down

        return 0  # Flat

    def next(self):
        # Initialize with default values
        self.lines.signal[0] = 0
        self.lines.fast_medium_convergence[0] = 0
        self.lines.medium_slow_convergence[0] = 0

        # Calculate convergence for both pairs
        fm_spread, fm_strength = self._calculate_pair_convergence(self.ema1, self.ema2)
        ms_spread, ms_strength = self._calculate_pair_convergence(self.ema2, self.ema3)

        # Store convergence strengths
        self.lines.fast_medium_convergence[0] = fm_strength
        self.lines.medium_slow_convergence[0] = ms_strength

        # Check if both pairs have sufficient convergence
        both_converging = (
            fm_strength >= self.p.min_convergence_strength and
            ms_strength >= self.p.min_convergence_strength
        )

        if not both_converging:
            return  # No signal if not converging

        # Calculate convergence gradients (direction)
        fm_gradient = self._calculate_gradient(self.ema1, self.ema2, self.fm_spread_history)
        ms_gradient = self._calculate_gradient(self.ema2, self.ema3, self.ms_spread_history)

        # Check EMA alignment
        ema_alignment = self._get_ema_alignment()

        # Get HTF direction
        htf_direction = self._get_htf_ema_direction()

        # Determine gradient directions
        fm_upward = fm_gradient > self.p.min_gradient
        fm_downward = fm_gradient < -self.p.min_gradient
        ms_upward = ms_gradient > self.p.min_gradient
        ms_downward = ms_gradient < -self.p.min_gradient

        # Generate signals based on convergence direction
        signal = 0

        # BUY SIGNAL: Both pairs converging upward + EMA alignment bullish
        if fm_upward and ms_upward and ema_alignment == 1:
            if self.p.require_htf_confirmation:
                if htf_direction == 1:  # HTF also bullish
                    signal = 1  # Strong buy
                elif htf_direction == 0:  # HTF neutral
                    signal = 0.5  # Weak buy
            else:
                signal = 1  # Buy without HTF confirmation

        # SELL SIGNAL: Both pairs converging downward + EMA alignment bearish
        elif fm_downward and ms_downward and ema_alignment == -1:
            if self.p.require_htf_confirmation:
                if htf_direction == -1:  # HTF also bearish
                    signal = -1  # Strong sell
                elif htf_direction == 0:  # HTF neutral
                    signal = -0.5  # Weak sell
            else:
                signal = -1  # Sell without HTF confirmation

        # Apply the signal
        self.lines.signal[0] = signal

    def _plotlabel(self):
        """Return labels for the legend"""
        return [f'Triple EMA Conv ({self.p.ema1_period}/{self.p.ema2_period}/{self.p.ema3_period})']

    def get_signal_info(self):
        """Get detailed signal information"""
        signal = self.lines.signal[0]

        if signal > 0:
            signal_type = "BUY"
            strength = "Strong" if signal == 1 else "Weak (HTF not confirming)"
        elif signal < 0:
            signal_type = "SELL"
            strength = "Strong" if signal == -1 else "Weak (HTF not confirming)"
        else:
            signal_type = "NEUTRAL"
            strength = "No signal"

        return {
            'signal': signal,
            'signal_type': signal_type,
            'strength': strength,
            'fast_medium_convergence': self.lines.fast_medium_convergence[0],
            'medium_slow_convergence': self.lines.medium_slow_convergence[0],
            'ema_alignment': self._get_ema_alignment(),
            'htf_direction': self._get_htf_ema_direction(),
            'ema_values': {
                'ema1': self.ema1[0],
                'ema2': self.ema2[0],
                'ema3': self.ema3[0],
                'htf_ema': self.htf_ema[0] if not np.isnan(self.htf_ema[0]) else None
            }
        }

    def debug_info(self):
        """Return debug information for troubleshooting"""
        return {
            'current_bar': len(self.data0),
            'fm_strength': self.lines.fast_medium_convergence[0],
            'ms_strength': self.lines.medium_slow_convergence[0],
            'fm_gradient': self._calculate_gradient(self.ema1, self.ema2, self.fm_spread_history) if hasattr(self, 'fm_spread_history') else 0,
            'ms_gradient': self._calculate_gradient(self.ema2, self.ema3, self.ms_spread_history) if hasattr(self, 'ms_spread_history') else 0,
            'ema_alignment': self._get_ema_alignment(),
            'htf_direction': self._get_htf_ema_direction(),
            'convergence_threshold': self.p.convergence_threshold,
            'min_convergence_strength': self.p.min_convergence_strength,
            'min_gradient': self.p.min_gradient,
        }

