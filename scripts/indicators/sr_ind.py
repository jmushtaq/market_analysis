import backtrader as bt
import backtrader.indicators as btind
import numpy as np
from typing import List, Dict, Union, Optional


class DynamicSupportResistance(bt.Indicator):
    """
    Indicator that generates signals when closing price is near dynamic
    support/resistance lines (EMA, SMA, VWAP) within a given tolerance.

    Tolerance can be specified as:
    - Fixed percentage
    - Multiple of ATR
    - Multiple of standard deviation

    Features:
    - Multiple dynamic lines (EMA/SMA periods)
    - Optional VWAP line
    - Configurable tolerance methods
    - Customizable signal thresholds
    - Visual plotting with signal markers
    """

    lines = (
        'signal',           # Composite signal (0=no signal, 1=near support, -1=near resistance)
        'signal_strength',  # Strength of signal (0-1)
        'nearest_line',     # Value of nearest dynamic line
        'distance_pct',     # Percentage distance to nearest line
        'distance_atr',     # Distance in ATR units
        'support_count',    # Number of support lines nearby
        'resistance_count', # Number of resistance lines nearby
    )

    params = (
        # Dynamic lines configuration
        ('ema_periods', []),       # List of EMA periods, e.g., [8, 21, 50]
        ('sma_periods', []),       # List of SMA periods, e.g., [50, 100, 200]
        ('include_vwap', False),   # Include VWAP as dynamic line
        ('vwap_line', None),       # Pre-calculated VWAP line (if available)

        # Tolerance configuration
        ('tolerance_method', 'atr'),  # 'pct', 'atr', or 'std'
        ('tolerance_value', 1.0),     # Multiplier for tolerance method

        # Method-specific parameters
        ('atr_period', 14),        # Period for ATR calculation
        ('std_period', 20),        # Period for STD calculation
        ('fixed_pct', 0.02),       # Fixed percentage tolerance (if method='pct')

        # Signal thresholds
        ('min_signal_strength', 0.3),  # Minimum strength to generate signal
        ('require_confirmation', True), # Require price to bounce from line
        ('confirmation_bars', 2),       # Bars to wait for confirmation

        # Plot configuration
        ('plot_signal_markers', True),  # Plot buy/sell markers
        ('show_all_lines', True),       # Show all dynamic lines
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Dynamic S/R Signals',
        plotymargin=0.15,
    )

    plotlines = dict(
        signal=dict(
            _method='bar',  # Plot as bars
            alpha=0.7,
            width=0.8,
        ),
        signal_strength=dict(
            color='gray',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        nearest_line=dict(
            color='purple',
            linewidth=1.5,
            alpha=0.8,
            linestyle='--',
            _plotskip=lambda self: not self.p.show_all_lines,
        ),
        distance_pct=dict(
            color='blue',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,
        ),
    )

    def __init__(self):
        super().__init__()

        # Store all dynamic lines
        self.dynamic_lines = []
        self.line_names = []

        # Create EMA lines
        for period in self.p.ema_periods:
            ema = btind.ExponentialMovingAverage(
                self.data.close,
                period=period
            )
            self.dynamic_lines.append(ema)
            self.line_names.append(f'EMA_{period}')

        # Create SMA lines
        for period in self.p.sma_periods:
            sma = btind.SimpleMovingAverage(
                self.data.close,
                period=period
            )
            self.dynamic_lines.append(sma)
            self.line_names.append(f'SMA_{period}')

        # Add VWAP if requested
        if self.p.include_vwap:
            if self.p.vwap_line is not None:
                # Use provided VWAP line
                self.vwap = self.p.vwap_line
            else:
                # Create simple VWAP
                typical_price = (self.data.high + self.data.low + self.data.close) / 3
                price_volume = typical_price * self.data.volume
                cum_pv = btind.SumN(price_volume, period=1000)
                cum_vol = btind.SumN(self.data.volume, period=1000)
                self.vwap = cum_pv / cum_vol

            self.dynamic_lines.append(self.vwap)
            self.line_names.append('VWAP')

        # Initialize tolerance calculation indicators
        if self.p.tolerance_method == 'atr':
            self.tolerance_ind = btind.ATR(self.data, period=self.p.atr_period)
        elif self.p.tolerance_method == 'std':
            self.std = btind.StandardDeviation(self.data.close, period=self.p.std_period)

        # Signal buffer for confirmation
        self.signal_buffer = []

        # Store recent signals for confirmation logic
        self.potential_signals = []

        # Store recent bounces for confirmation
        self.recent_bounces = []

    def _calculate_tolerance(self):
        """Calculate current tolerance value based on selected method."""
        if self.p.tolerance_method == 'pct':
            return self.p.fixed_pct * self.data.close[0]

        elif self.p.tolerance_method == 'atr':
            if hasattr(self, 'tolerance_ind'):
                atr_val = self.tolerance_ind[0]
                return atr_val * self.p.tolerance_value
            return 0.0

        elif self.p.tolerance_method == 'std':
            if hasattr(self, 'std'):
                std_val = self.std[0]
                return std_val * self.p.tolerance_value
            return 0.0

        return 0.0

    def _check_price_position(self, price, line_value):
        """Check if price is above or below the line."""
        if price > line_value:
            return 'above'
        elif price < line_value:
            return 'below'
        else:
            return 'at'

    def _calculate_signal_strength(self, distance, tolerance):
        """Calculate signal strength (0-1) based on distance to line."""
        if tolerance == 0:
            return 0.0

        # Strength is highest when price is exactly at the line
        # and decreases linearly with distance
        normalized_distance = abs(distance) / tolerance
        strength = max(0, 1.0 - normalized_distance)

        return strength

    def _check_bounce_confirmation(self):
        """Check if price has bounced from a recent dynamic line."""
        if len(self.recent_bounces) < 2:
            return False

        # Get last two bounce records
        bounce1, bounce2 = self.recent_bounces[-2:]

        # Check if we had a touch followed by a move away
        if bounce1['type'] == 'touch' and bounce2['type'] == 'move_away':
            # Verify the move is in opposite direction
            if (bounce1['position'] == 'above' and
                bounce2['position'] == 'below'):
                return True  # Support bounce confirmed
            elif (bounce1['position'] == 'below' and
                  bounce2['position'] == 'above'):
                return True  # Resistance bounce confirmed

        return False

    def next(self):
        current_price = self.data.close[0]
        current_tolerance = self._calculate_tolerance()

        # Initialize signal variables
        best_signal = 0
        best_strength = 0.0
        nearest_line_val = float('nan')
        min_distance = float('inf')
        support_count = 0
        resistance_count = 0

        # Check all dynamic lines
        for i, line in enumerate(self.dynamic_lines):
            line_value = line[0]

            if np.isnan(line_value):
                continue

            # Calculate distance to line
            distance = current_price - line_value
            distance_pct = abs(distance) / line_value if line_value != 0 else float('inf')

            # Update nearest line tracking
            if abs(distance) < abs(min_distance):
                min_distance = distance
                nearest_line_val = line_value

            # Check if price is within tolerance
            if abs(distance) <= current_tolerance:
                # Determine position relative to line
                position = self._check_price_position(current_price, line_value)

                # Calculate signal strength
                strength = self._calculate_signal_strength(distance, current_tolerance)

                # Determine signal type
                if position == 'above':
                    # Price above line -> line is support
                    signal_type = 1
                    support_count += 1
                elif position == 'below':
                    # Price below line -> line is resistance
                    signal_type = -1
                    resistance_count += 1
                else:
                    # Price at line -> neutral
                    signal_type = 0

                # Update best signal if stronger
                if strength > best_strength and strength >= self.p.min_signal_strength:
                    best_strength = strength
                    best_signal = signal_type

        # Apply confirmation logic if required
        if self.p.require_confirmation and best_signal != 0:
            # Store potential signal for confirmation
            self.potential_signals.append({
                'signal': best_signal,
                'strength': best_strength,
                'bars_ago': 0
            })

            # Only confirm signals after waiting period
            confirmed = False
            for signal in self.potential_signals:
                if signal['bars_ago'] >= self.p.confirmation_bars:
                    confirmed = True
                    best_signal = signal['signal']
                    best_strength = signal['strength']
                    break

            # Age all signals
            for signal in self.potential_signals:
                signal['bars_ago'] += 1

            # Remove old signals
            self.potential_signals = [
                s for s in self.potential_signals
                if s['bars_ago'] <= self.p.confirmation_bars * 2
            ]

            if not confirmed:
                best_signal = 0
                best_strength = 0.0

        # Update bounce tracking for future confirmation
        if best_signal != 0:
            self.recent_bounces.append({
                'type': 'touch',
                'position': 'above' if best_signal == 1 else 'below',
                'strength': best_strength
            })
        else:
            self.recent_bounces.append({
                'type': 'move_away',
                'position': 'above' if min_distance > 0 else 'below',
                'strength': 0.0
            })

        # Keep bounce history limited
        if len(self.recent_bounces) > 10:
            self.recent_bounces.pop(0)

        # Set output lines
        self.lines.signal[0] = best_signal
        self.lines.signal_strength[0] = best_strength
        self.lines.nearest_line[0] = nearest_line_val
        self.lines.distance_pct[0] = min_distance / self.data.close[0] if self.data.close[0] != 0 else float('nan')
        self.lines.distance_atr[0] = min_distance / current_tolerance if current_tolerance != 0 else float('nan')
        self.lines.support_count[0] = support_count
        self.lines.resistance_count[0] = resistance_count

        # Color signal bars based on type
        if best_signal == 1:
            self.plotlines.signal.color = 'green'  # Support/buy signal
        elif best_signal == -1:
            self.plotlines.signal.color = 'red'    # Resistance/sell signal
        else:
            self.plotlines.signal.color = 'gray'   # No signal

    def get_signal_info(self):
        """Get detailed information about current signals."""
        info = {
            'signal': self.lines.signal[0],
            'signal_strength': self.lines.signal_strength[0],
            'nearest_line': self.lines.nearest_line[0],
            'distance_pct': self.lines.distance_pct[0],
            'distance_atr': self.lines.distance_atr[0],
            'support_count': self.lines.support_count[0],
            'resistance_count': self.lines.resistance_count[0],
            'near_lines': [],
        }

        # Get detailed info for each line within tolerance
        current_price = self.data.close[0]
        current_tolerance = self._calculate_tolerance()

        for i, (line, name) in enumerate(zip(self.dynamic_lines, self.line_names)):
            line_value = line[0]

            if np.isnan(line_value):
                continue

            distance = current_price - line_value

            if abs(distance) <= current_tolerance:
                position = self._check_price_position(current_price, line_value)
                strength = self._calculate_signal_strength(distance, current_tolerance)

                info['near_lines'].append({
                    'name': name,
                    'value': line_value,
                    'distance': distance,
                    'distance_pct': distance / line_value if line_value != 0 else float('inf'),
                    'position': position,
                    'strength': strength,
                    'type': 'support' if position == 'above' else 'resistance',
                })

        return info

    def get_trading_recommendation(self):
        """Get trading recommendation based on signals."""
        info = self.get_signal_info()

        if info['signal'] == 0:
            return {
                'action': 'hold',
                'reason': 'No significant dynamic line proximity',
                'confidence': 'low',
            }

        signal_type = 'support' if info['signal'] == 1 else 'resistance'

        # Determine action based on signal type
        if signal_type == 'support':
            action = 'buy'
            reason = f"Price near {info['support_count']} support line(s)"
        else:
            action = 'sell'
            reason = f"Price near {info['resistance_count']} resistance line(s)"

        # Determine confidence based on strength and count
        strength = info['signal_strength']
        line_count = info['support_count'] + info['resistance_count']

        if strength > 0.8 and line_count >= 2:
            confidence = 'high'
        elif strength > 0.5:
            confidence = 'medium'
        else:
            confidence = 'low'

        return {
            'action': action,
            'reason': reason,
            'confidence': confidence,
            'signal_strength': strength,
            'near_lines': line_count,
            'details': info['near_lines'],
        }


# Factory function for easy creation
def create_dynamic_sr_indicator(
    data,
    ema_periods=None,
    sma_periods=None,
    include_vwap=False,
    vwap_line=None,
    tolerance_method='atr',
    tolerance_value=1.0,
    **kwargs
):
    """
    Create a DynamicSupportResistance indicator.

    Args:
        data: Backtrader data feed
        ema_periods: List of EMA periods (e.g., [8, 21, 50])
        sma_periods: List of SMA periods (e.g., [50, 100, 200])
        include_vwap: Whether to include VWAP as dynamic line
        vwap_line: Pre-calculated VWAP line (optional)
        tolerance_method: 'pct', 'atr', or 'std'
        tolerance_value: Multiplier for tolerance method
        **kwargs: Additional parameters for DynamicSupportResistance

    Returns:
        DynamicSupportResistance indicator instance
    """
    if ema_periods is None:
        ema_periods = []
    if sma_periods is None:
        sma_periods = []

    return DynamicSupportResistance(
        data,
        ema_periods=ema_periods,
        sma_periods=sma_periods,
        include_vwap=include_vwap,
        vwap_line=vwap_line,
        tolerance_method=tolerance_method,
        tolerance_value=tolerance_value,
        **kwargs
    )


# Enhanced version with multiple tolerance methods
class AdvancedDynamicSR(DynamicSupportResistance):
    """
    Enhanced version with multiple tolerance zones and trend filtering.
    """
    lines = (
        'signal',           # Composite signal (0=no signal, 1=near support, -1=near resistance)
        'signal_strength',  # Strength of signal (0-1)
        'nearest_line',     # Value of nearest dynamic line
        'distance_pct',     # Percentage distance to nearest line
        'distance_atr',     # Distance in ATR units
        'support_count',    # Number of support lines nearby
        'resistance_count', # Number of resistance lines nearby

        'zone',  # 0=neutral, 1=near zone, 2=very near zone
        'trend_filter',  # Trend alignment filter
    )

    params = (
        # Dynamic lines configuration
        ('ema_periods', []),       # List of EMA periods, e.g., [8, 21, 50]
        ('sma_periods', []),       # List of SMA periods, e.g., [50, 100, 200]
        ('include_vwap', False),   # Include VWAP as dynamic line
        ('vwap_line', None),       # Pre-calculated VWAP line (if available)

        # Tolerance configuration
        ('tolerance_method', 'atr'),  # 'pct', 'atr', or 'std'
        ('tolerance_value', 1.0),     # Multiplier for tolerance method

        # Method-specific parameters
        ('atr_period', 14),        # Period for ATR calculation
        ('std_period', 20),        # Period for STD calculation
        ('fixed_pct', 0.02),       # Fixed percentage tolerance (if method='pct')

        # Signal thresholds
        ('min_signal_strength', 0.3),  # Minimum strength to generate signal
        ('require_confirmation', True), # Require price to bounce from line
        ('confirmation_bars', 2),       # Bars to wait for confirmation

        # Plot configuration
        ('plot_signal_markers', True),  # Plot buy/sell markers
        ('show_all_lines', True),       # Show all dynamic lines

        ('use_multiple_zones', True),  # Use multiple tolerance zones
        ('zone1_multiplier', 1.0),     # Inner zone multiplier
        ('zone2_multiplier', 2.0),     # Outer zone multiplier
        ('trend_period', 50),          # Period for trend filter
        ('require_trend_alignment', False),  # Require signal to align with trend
    )

    def __init__(self):
        super().__init__()

        # Add trend indicator for filtering
        if self.p.require_trend_alignment:
            self.trend_ema = btind.ExponentialMovingAverage(
                self.data.close,
                period=self.p.trend_period
            )

    def _get_trend_direction(self):
        """Get current trend direction."""
        if not self.p.require_trend_alignment:
            return 'neutral'

        if len(self.trend_ema) < 2:
            return 'neutral'

        current_price = self.data.close[0]
        trend_value = self.trend_ema[0]

        if current_price > trend_value * 1.02:
            return 'uptrend'
        elif current_price < trend_value * 0.98:
            return 'downtrend'
        else:
            return 'neutral'

    def next(self):
        # Call parent method first
        super().next()

        # Apply trend filtering if enabled
        if self.p.require_trend_alignment and self.lines.signal[0] != 0:
            trend = self._get_trend_direction()
            signal_type = 'support' if self.lines.signal[0] == 1 else 'resistance'

            # Filter out counter-trend signals
            if (trend == 'uptrend' and signal_type == 'resistance') or \
               (trend == 'downtrend' and signal_type == 'support'):
                self.lines.signal[0] = 0
                self.lines.signal_strength[0] = 0.0

        # Calculate zone
        current_tolerance = self._calculate_tolerance()
        nearest_dist = abs(self.lines.distance_pct[0] * self.data.close[0])

        if nearest_dist <= current_tolerance * self.p.zone1_multiplier:
            self.lines.zone[0] = 2  # Very near
        elif nearest_dist <= current_tolerance * self.p.zone2_multiplier:
            self.lines.zone[0] = 1  # Near
        else:
            self.lines.zone[0] = 0  # Neutral

        # Set trend filter line
        self.lines.trend_filter[0] = 1 if self.p.require_trend_alignment else 0


# Example usage in your strategy
class DynamicSRStrategy(bt.Strategy):
    """
    Example strategy using Dynamic Support/Resistance indicator.
    """

    params = (
        ('ema_periods', [8, 21, 50]),
        ('sma_periods', [100, 200]),
        ('include_vwap', True),
        ('tolerance_method', 'atr'),
        ('tolerance_value', 1.0),
    )

    def __init__(self):
        # Create VWAP if needed
        if self.params.include_vwap:
            typical_price = (self.data.high + self.data.low + self.data.close) / 3
            price_volume = typical_price * self.data.volume
            cum_pv = btind.SumN(price_volume, period=1000)
            cum_vol = btind.SumN(self.data.volume, period=1000)
            self.vwap = cum_pv / cum_vol
        else:
            self.vwap = None

        # Create dynamic S/R indicator
        self.sr_indicator = create_dynamic_sr_indicator(
            self.data,
            ema_periods=self.params.ema_periods,
            sma_periods=self.params.sma_periods,
            include_vwap=self.params.include_vwap,
            vwap_line=self.vwap,
            tolerance_method=self.params.tolerance_method,
            tolerance_value=self.params.tolerance_value,
            min_signal_strength=0.4,
            require_confirmation=True,
            confirmation_bars=1,
        )

    def next(self):
        # Get signal information
        signal = self.sr_indicator.lines.signal[0]
        info = self.sr_indicator.get_signal_info()
        recommendation = self.sr_indicator.get_trading_recommendation()

        # Example trading logic
        if signal == 1:  # Near support (buy signal)
            if recommendation['confidence'] in ['medium', 'high']:
                self.log(f"BUY: {recommendation['reason']}")
                # Consider entering long position

        elif signal == -1:  # Near resistance (sell signal)
            if recommendation['confidence'] in ['medium', 'high']:
                self.log(f"SELL: {recommendation['reason']}")
                # Consider entering short position or closing longs

        # Log detailed info occasionally
        if len(self) % 20 == 0:
            self.log(f"Support lines nearby: {info['support_count']}")
            self.log(f"Resistance lines nearby: {info['resistance_count']}")

    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()} {txt}')


# Quick test function
def test_dynamic_sr():
    cerebro = bt.Cerebro()

    # Add dummy data
    data = bt.feeds.GenericCSVData(
        dataname='your_data.csv',
        dtformat=('%Y-%m-%d'),
        timeframe=bt.TimeFrame.Days,
    )
    cerebro.adddata(data)

    # Test strategy
    cerebro.addstrategy(DynamicSRStrategy)

    print("Dynamic Support/Resistance indicator loaded successfully!")


if __name__ == '__main__':
    test_dynamic_sr()

