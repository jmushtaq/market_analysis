import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class SqueezeVolumeAnalyzer(bt.Indicator):
    """
    Volume analyzer specifically for TTM Squeeze patterns.

    Monitors volume behavior during squeeze periods:
    - Low volume during squeeze consolidation
    - Volume spike on potential breakout
    - Volume confirmation for momentum direction
    """

    lines = (
        'volume_ratio',           # Current volume / average volume
        'squeeze_volume_signal',  # Volume signal during squeeze
        'breakout_volume',        # Breakout volume confirmation
        'volume_trend',           # Volume trend direction
        'volume_spike',           # Volume spike detection
    )

    params = (
        ('volume_period', 20),           # Period for average volume
        ('squeeze_threshold', 0.7),      # Volume ratio threshold for squeeze (low volume)
        ('breakout_threshold', 1.5),     # Volume ratio threshold for breakout (high volume)
        ('spike_multiplier', 2.0),       # Multiplier for spike detection
        ('trend_period', 5),             # Period for volume trend calculation
        ('smooth_period', 3),            # Smoothing period for signals
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Squeeze Volume',
        plotymargin=0.05,  # Reduced from 0.15 to reduce empty space
        plothlines=[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],  # More reference lines
        plotyticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],  # Specific tick marks
        plotyhlines=[2.0],  # Highlight the breakout threshold
        plotyhlinelabels=True,  # Show labels on horizontal lines
    )

    plotlines = dict(
        volume_ratio=dict(
            color='blue',
            linewidth=1.5,  # Slightly thicker for better visibility
            alpha=0.8,
            _name='Volume Ratio',
            _plotvalue=True,  # Ensure values are plotted
        ),
        squeeze_volume_signal=dict(
            color='red',
            linewidth=2,
            _method='bar',
            width=0.8,
            alpha=0.5,
            _name='Squeeze Signal',
        ),
        breakout_volume=dict(
            color='lime',
            linewidth=2,
            marker='^',
            markersize=8,
            fillstyle='full',
            _name='Breakout Vol',
        ),
        volume_trend=dict(
            color='orange',
            linewidth=1,
            linestyle='--',
            alpha=0.6,
            _plotskip=True,  # Hidden by default
        ),
        volume_spike=dict(
            color='purple',
            linewidth=0,
            marker='o',
            markersize=8,
            fillstyle='full',
            _name='Volume Spike',
        ),
    )

    def __init__(self, squeeze_indicator=None):
        """
        Initialize with optional TTM Squeeze indicator.

        Args:
            squeeze_indicator: TTM Squeeze indicator instance
        """
        super(SqueezeVolumeAnalyzer, self).__init__()

        # Store squeeze indicator reference
        self.squeeze = squeeze_indicator

        # Calculate average volume
        self.avg_volume = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.volume_period
        )

        # Volume ratio (current volume / average volume)
        self.volume_ratio_raw = self.data.volume / self.avg_volume

        # Volume trend indicator
        self.volume_sma = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.trend_period
        )

        # Volume momentum
        self.volume_momentum = btind.RateOfChange(
            self.data.volume,
            period=self.p.trend_period
        )

        # Smooth signals
        self.signal_smoother = btind.ExponentialMovingAverage(
            period=self.p.smooth_period
        )

        # Track squeeze state history
        self.squeeze_history = []
        self.volume_spike_history = []

        # Add minimum period
        self.addminperiod(max(self.p.volume_period, self.p.trend_period))

    def _get_squeeze_status(self):
        """Get current squeeze status from TTM Squeeze indicator"""
        if self.squeeze is None:
            return False, 0

        try:
            # Try to get squeeze info from indicator
            if hasattr(self.squeeze, 'get_squeeze_info'):
                squeeze_info = self.squeeze.get_squeeze_info()
                in_squeeze = squeeze_info.get('in_squeeze', False)
                momentum = squeeze_info.get('momentum', 0)
            elif hasattr(self.squeeze, 'squeeze_active'):
                in_squeeze = self.squeeze.squeeze_active
                momentum = self.squeeze.lines.histogram[0] if hasattr(self.squeeze.lines, 'histogram') else 0
            else:
                # Check squeeze dots line
                squeeze_line = self.squeeze.lines.squeeze[0] if hasattr(self.squeeze.lines, 'squeeze') else 0
                in_squeeze = not np.isnan(squeeze_line) and abs(squeeze_line) > 0
                momentum = self.squeeze.lines.histogram[0] if hasattr(self.squeeze.lines, 'histogram') else 0

            return in_squeeze, momentum
        except:
            return False, 0

    def _calculate_volume_signals(self):
        """Calculate various volume signals"""
        current_volume = self.data.volume[0]
        avg_volume = self.avg_volume[0]

        if avg_volume > 0:
            # Volume ratio
            volume_ratio = current_volume / avg_volume

            # Volume spike detection
            is_spike = volume_ratio > self.p.spike_multiplier

            # Volume trend (up/down)
            volume_trend = 1 if self.volume_momentum[0] > 0 else -1 if self.volume_momentum[0] < 0 else 0

            return volume_ratio, is_spike, volume_trend
        else:
            return 1.0, False, 0

    def next(self):
        # Wait for enough data
        if len(self) < self.p.volume_period:
            self.lines.volume_ratio[0] = float('nan')
            self.lines.squeeze_volume_signal[0] = float('nan')
            self.lines.breakout_volume[0] = float('nan')
            self.lines.volume_trend[0] = float('nan')
            self.lines.volume_spike[0] = float('nan')
            return

        # Get current squeeze status
        in_squeeze, squeeze_momentum = self._get_squeeze_status()

        # Calculate volume signals
        volume_ratio, is_spike, volume_trend = self._calculate_volume_signals()

        # Set volume ratio line - cap extreme values for better visualization
        capped_ratio = min(volume_ratio, 5.0)  # Cap at 5 for display purposes
        self.lines.volume_ratio[0] = capped_ratio

        # Set volume trend line
        self.lines.volume_trend[0] = volume_trend

        # Squeeze volume signal (negative during squeeze, positive on breakout)
        if in_squeeze:
            # During squeeze: show low volume as negative signal
            if volume_ratio < self.p.squeeze_threshold:
                # Good consolidation: very low volume
                self.lines.squeeze_volume_signal[0] = -volume_ratio
            else:
                # Higher volume during squeeze - watch for false breakout
                self.lines.squeeze_volume_signal[0] = -0.5
        else:
            # Not in squeeze
            self.lines.squeeze_volume_signal[0] = 0

        # Breakout volume signal
        if in_squeeze and volume_ratio > self.p.breakout_threshold:
            # Volume spike during squeeze - potential breakout
            if squeeze_momentum > 0:
                # Bullish breakout with volume confirmation
                self.lines.breakout_volume[0] = 2.5  # Position above the threshold line
                self.plotlines.breakout_volume.color = 'lime'
            elif squeeze_momentum < 0:
                # Bearish breakout with volume confirmation
                self.lines.breakout_volume[0] = 2.5
                self.plotlines.breakout_volume.color = 'red'
            else:
                # Neutral breakout
                self.lines.breakout_volume[0] = 2.5
                self.plotlines.breakout_volume.color = 'yellow'
        else:
            self.lines.breakout_volume[0] = float('nan')

        # Volume spike marker
        if is_spike:
            # Show spike at actual ratio, but capped for display
            spike_display = min(volume_ratio, 5.0)
            self.lines.volume_spike[0] = spike_display
            # Color code spikes based on squeeze context
            if in_squeeze:
                self.plotlines.volume_spike.color = 'orange'  # Squeeze spike
            else:
                self.plotlines.volume_spike.color = 'purple'  # Normal spike
        else:
            self.lines.volume_spike[0] = float('nan')

        # Store history for analysis
        self.squeeze_history.append(in_squeeze)
        self.volume_spike_history.append(is_spike)

        # Keep reasonable buffer size
        if len(self.squeeze_history) > 100:
            self.squeeze_history.pop(0)
            self.volume_spike_history.pop(0)

    def get_volume_analysis(self):
        """Get comprehensive volume analysis"""
        in_squeeze, squeeze_momentum = self._get_squeeze_status()
        volume_ratio, is_spike, volume_trend = self._calculate_volume_signals()

        # Calculate average volume ratio during squeeze
        squeeze_volume_ratios = []
        if self.squeeze_history:
            for i, was_squeeze in enumerate(self.squeeze_history[-20:]):  # Last 20 periods
                if was_squeeze:
                    squeeze_volume_ratios.append(self.lines.volume_ratio[-i] if i < len(self) else 1.0)

        avg_squeeze_volume = np.mean(squeeze_volume_ratios) if squeeze_volume_ratios else 1.0

        return {
            'in_squeeze': in_squeeze,
            'squeeze_momentum': squeeze_momentum,
            'volume_ratio': volume_ratio,
            'volume_trend': 'increasing' if volume_trend > 0 else 'decreasing' if volume_trend < 0 else 'neutral',
            'is_volume_spike': is_spike,
            'avg_squeeze_volume': avg_squeeze_volume,
            'volume_condition': 'low' if volume_ratio < self.p.squeeze_threshold else 'normal' if volume_ratio < 1.5 else 'high',
            'breakout_signal': in_squeeze and volume_ratio > self.p.breakout_threshold,
            'breakout_direction': 'bullish' if squeeze_momentum > 0 else 'bearish' if squeeze_momentum < 0 else 'neutral',
        }


class AdvancedSqueezeVolume(bt.Indicator):
    """
    Advanced volume analysis for TTM Squeeze with multiple timeframes and confirmation.

    Features:
    - Multi-timeframe volume analysis
    - Volume divergence detection
    - Volume profile during squeeze
    - Breakout confirmation with volume
    """

    lines = (
        'volume_pressure',        # Volume pressure indicator (0-100)
        'volume_divergence',      # Price-volume divergence
        'squeeze_volume_profile', # Volume profile during squeeze
        'breakout_confirmation',  # Breakout confirmation signal
        'volume_momentum',        # Volume momentum oscillator
    )

    params = (
        ('short_period', 10),     # Short period for volume
        ('long_period', 30),      # Long period for volume
        ('squeeze_period', 20),   # Period to analyze squeeze volume
        ('divergence_period', 14),# Period for divergence detection
        ('confirmation_period', 5), # Breakout confirmation period
        ('pressure_scaling', 1.5), # Scaling factor for volume pressure
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Adv Squeeze Vol',
        plotymargin=0.05,  # Reduced from 0.2 to reduce empty space
        #plothlines=[0, 20, 40, 60, 80, 100],  # More reference lines
        #plotyticks=[0, 20, 40, 60, 80, 100],  # Specific tick marks
        plotyhlines=[30, 50, 70],  # Highlight key levels
        plotyhlinelabels=True,  # Show labels on horizontal lines
    )

    plotlines = dict(
        volume_pressure=dict(
            color='blue',
            linewidth=2.0,  # Thicker line for better visibility
            alpha=0.9,
            _name='Vol Pressure',
            _plotvalue=True,  # Ensure values are plotted
        ),
        volume_divergence=dict(
            color='red',
            linewidth=1,
            linestyle='--',
            alpha=0.7,
            _plotskip=True,  # Hidden by default
        ),
        squeeze_volume_profile=dict(
            _method='bar',
            color='gray',
            alpha=0.3,
            width=0.6,
            _name='Squeeze Profile',
            _plotskip=True,  # Hidden by default
        ),
        breakout_confirmation=dict(
            color='lime',
            linewidth=0,
            marker='o',
            markersize=10,  # Slightly larger
            fillstyle='full',
            _name='Breakout Confirm',
            _plotskip=True,  # Hidden by default
        ),
        volume_momentum=dict(
            color='orange',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,  # Hidden by default
        ),
    )

    def __init__(self, squeeze_indicator=None, higher_timeframe_data=None):
        """
        Initialize with data and optional squeeze indicator.

        Args:
            data: Primary data feed
            squeeze_indicator: TTM Squeeze indicator instance
            higher_timeframe_data: Higher timeframe data for volume analysis
        """
        super(AdvancedSqueezeVolume, self).__init__()
        self.squeeze = squeeze_indicator
        self.higher_timeframe = higher_timeframe_data

        # Volume indicators
        self.short_vol_avg = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.short_period
        )

        self.long_vol_avg = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.long_period
        )

        # Volume pressure (short vs long term volume ratio)
        self.volume_pressure_raw = self.short_vol_avg / self.long_vol_avg

        # Volume momentum
        self.volume_roc = btind.RateOfChange(
            self.data.volume,
            period=self.p.short_period
        )

        # Price momentum for divergence detection
        self.price_roc = btind.RateOfChange(
            self.data.close,
            period=self.p.divergence_period
        )

        # Track squeeze volume profile
        self.squeeze_volume_buffer = []
        self.squeeze_price_buffer = []

        # Track min/max for dynamic scaling
        self.pressure_min = 100  # Initialize high
        self.pressure_max = 0    # Initialize low
        self.lookback_window = 100  # Window for tracking min/max

        # Add minimum period
        self.addminperiod(max(self.p.long_period, self.p.divergence_period))

    def _get_squeeze_status(self):
        """Get squeeze status"""
        if self.squeeze is None:
            return False, 0, 0

        try:
            if hasattr(self.squeeze, 'get_squeeze_info'):
                info = self.squeeze.get_squeeze_info()
                in_squeeze = info.get('in_squeeze', False)
                momentum = info.get('momentum', 0)
                strength = info.get('squeeze_strength', 0)
            else:
                in_squeeze = getattr(self.squeeze, 'squeeze_active', False)
                momentum = self.squeeze.lines.histogram[0] if hasattr(self.squeeze.lines, 'histogram') else 0
                strength = 0

            return in_squeeze, momentum, strength
        except:
            return False, 0, 0

    def _calculate_divergence(self):
        """Calculate price-volume divergence"""
        if len(self) < self.p.divergence_period:
            return 0

        # Get recent price and volume changes
        price_change = self.price_roc[0]
        volume_change = self.volume_roc[0]

        # Divergence: price going up but volume going down (bearish) or vice versa
        if price_change > 0 and volume_change < -10:  # Price up, volume down significantly
            return -1  # Bearish divergence
        elif price_change < 0 and volume_change > 10:  # Price down, volume up significantly
            return 1   # Bullish divergence

        return 0

    def _calculate_volume_profile(self):
        """Calculate volume profile during squeeze"""
        in_squeeze, momentum, strength = self._get_squeeze_status()

        if in_squeeze:
            # Store current volume and price during squeeze
            current_volume = self.data.volume[0]
            current_price = self.data.close[0]

            self.squeeze_volume_buffer.append(current_volume)
            self.squeeze_price_buffer.append(current_price)

            # Keep only recent squeeze data
            if len(self.squeeze_volume_buffer) > self.p.squeeze_period:
                self.squeeze_volume_buffer.pop(0)
                self.squeeze_price_buffer.pop(0)

            # Calculate average volume during squeeze
            if self.squeeze_volume_buffer:
                avg_squeeze_volume = np.mean(self.squeeze_volume_buffer)
                current_vs_avg = current_volume / avg_squeeze_volume if avg_squeeze_volume > 0 else 1.0
                return current_vs_avg

        return 1.0

    def _calculate_scaled_pressure(self, raw_pressure):
        """Calculate scaled volume pressure that uses more of the vertical range"""
        if raw_pressure <= 0:
            return 0

        # Apply nonlinear scaling to spread out the typical range
        # Typical volume ratio is around 0.8-1.2, we want to map that to ~30-70

        # Method 1: Power scaling
        scaled = (raw_pressure ** 0.5) * 70  # Square root scaling

        # Alternative: Logarithmic scaling for more extreme values
        # scaled = np.log1p(raw_pressure - 0.5) * 40 + 50

        # Ensure we stay within 0-100 range
        scaled = max(0, min(100, scaled))

        # Track min/max for dynamic adjustment
        if len(self) > self.lookback_window:
            self.pressure_min = min(self.pressure_min, scaled)
            self.pressure_max = max(self.pressure_max, scaled)

            # Reset tracking periodically
            if len(self) % 200 == 0:
                self.pressure_min = 100
                self.pressure_max = 0

        return scaled

    def next(self):
        # Wait for enough data
        if len(self) < self.p.long_period:
            self.lines.volume_pressure[0] = float('nan')
            self.lines.volume_divergence[0] = float('nan')
            self.lines.squeeze_volume_profile[0] = float('nan')
            self.lines.breakout_confirmation[0] = float('nan')
            self.lines.volume_momentum[0] = float('nan')
            return

        # Get squeeze status
        in_squeeze, momentum, strength = self._get_squeeze_status()

        # Calculate volume pressure with better scaling
        raw_pressure = self.volume_pressure_raw[0] if not np.isnan(self.volume_pressure_raw[0]) else 1.0
        volume_pressure = self._calculate_scaled_pressure(raw_pressure)
        self.lines.volume_pressure[0] = volume_pressure

        # Calculate volume divergence
        divergence = self._calculate_divergence()
        self.lines.volume_divergence[0] = divergence * 25  # Scale for visibility

        # Calculate squeeze volume profile
        volume_profile = self._calculate_volume_profile()
        self.lines.squeeze_volume_profile[0] = volume_profile * 50  # Scale for display

        # Volume momentum
        self.lines.volume_momentum[0] = self.volume_roc[0] if not np.isnan(self.volume_roc[0]) else 0

        # Breakout confirmation signal
        if in_squeeze:
            # Check for volume confirmation of breakout
            volume_ratio = self.data.volume[0] / self.long_vol_avg[0] if self.long_vol_avg[0] > 0 else 1.0

            if volume_ratio > 2.0:  # Very high volume
                if momentum > 0:  # Bullish momentum
                    self.lines.breakout_confirmation[0] = 90  # Position on chart
                    self.plotlines.breakout_confirmation.color = 'lime'
                elif momentum < 0:  # Bearish momentum
                    self.lines.breakout_confirmation[0] = 90
                    self.plotlines.breakout_confirmation.color = 'red'
                else:
                    self.lines.breakout_confirmation[0] = 90
                    self.plotlines.breakout_confirmation.color = 'yellow'
            else:
                self.lines.breakout_confirmation[0] = float('nan')
        else:
            self.lines.breakout_confirmation[0] = float('nan')

    def get_volume_breakout_signals(self):
        """Get detailed volume breakout signals"""
        in_squeeze, momentum, strength = self._get_squeeze_status()

        volume_pressure = self.lines.volume_pressure[0]
        volume_divergence = self.lines.volume_divergence[0]
        volume_momentum = self.lines.volume_momentum[0]

        # Calculate volume conditions
        current_volume = self.data.volume[0]
        avg_volume = self.long_vol_avg[0] if self.long_vol_avg[0] > 0 else current_volume
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0

        # Determine breakout probability - adjust thresholds based on new scaling
        breakout_probability = 0
        if in_squeeze:
            # Adjusted thresholds for the new pressure scale
            if volume_pressure > 60 and volume_ratio > 1.5 and momentum != 0:
                breakout_probability = 80
            elif volume_pressure > 40 and volume_ratio > 2.0:
                breakout_probability = 90
            elif volume_divergence != 0 and volume_ratio > 1.0:
                breakout_probability = 60

        return {
            'in_squeeze': in_squeeze,
            'squeeze_strength': strength,
            'momentum': momentum,
            'volume_pressure': volume_pressure,
            'volume_divergence': 'bearish' if volume_divergence < 0 else 'bullish' if volume_divergence > 0 else 'none',
            'volume_ratio': volume_ratio,
            'volume_momentum': volume_momentum,
            'breakout_probability': breakout_probability,
            'breakout_ready': breakout_probability > 70,
            'volume_confirmation': volume_ratio > 1.5 and volume_pressure > 50,  # Adjusted threshold
        }

# Simple Volume Spike Detector for TTM Squeeze
class SqueezeVolumeSpike(bt.Indicator):
    """
    Simple volume spike detector specifically for TTM Squeeze.
    Shows volume spikes relative to average during squeeze periods.
    """

    lines = ('volume_spike', 'squeeze_volume', 'normalized_volume')

    params = (
        ('period', 20),
        ('spike_multiplier', 2.0),
        ('squeeze_threshold', 0.7),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Squeeze Volume Spike',
        plotymargin=0.05,  # Reduced margin
        plothlines=[0, 1.0, 2.0, 3.0, 4.0],  # More reference lines
        plotyticks=[0, 1.0, 2.0, 3.0, 4.0],  # Specific tick marks
        plotyhlines=[2.0],  # Highlight spike threshold
        plotyhlinelabels=True,  # Show labels on horizontal lines
    )

    plotlines = dict(
        volume_spike=dict(
            _method='bar',
            color='orange',
            alpha=0.7,
            width=0.8,
            _name='Volume Spike',
        ),
        squeeze_volume=dict(
            color='gray',
            linewidth=1.5,  # Thicker for better visibility
            alpha=0.6,
            _name='Squeeze Volume',
        ),
        normalized_volume=dict(
            color='blue',
            linewidth=1,
            _plotskip=True,
        ),
    )

    def __init__(self, squeeze_indicator=None):
        super(SqueezeVolumeSpike, self).__init__()
        self.squeeze = squeeze_indicator

        # Average volume
        self.avg_volume = btind.SimpleMovingAverage(
            self.data.volume,
            period=self.p.period
        )

        self.addminperiod(self.p.period)

    def _in_squeeze(self):
        """Check if currently in squeeze"""
        if self.squeeze is None:
            return False

        try:
            if hasattr(self.squeeze, 'get_squeeze_info'):
                return self.squeeze.get_squeeze_info().get('in_squeeze', False)
            elif hasattr(self.squeeze, 'squeeze_active'):
                return self.squeeze.squeeze_active
            else:
                squeeze_line = self.squeeze.lines.squeeze[0] if hasattr(self.squeeze.lines, 'squeeze') else 0
                return not np.isnan(squeeze_line)
        except:
            return False

    def next(self):
        if len(self) < self.p.period:
            self.lines.volume_spike[0] = float('nan')
            self.lines.squeeze_volume[0] = float('nan')
            self.lines.normalized_volume[0] = float('nan')
            return

        in_squeeze = self._in_squeeze()
        current_volume = self.data.volume[0]
        avg_volume = self.avg_volume[0]

        if avg_volume > 0:
            volume_ratio = current_volume / avg_volume
            # Cap extreme values for display
            display_ratio = min(volume_ratio, 5.0)
            self.lines.normalized_volume[0] = display_ratio

            # Volume spike detection
            if volume_ratio > self.p.spike_multiplier:
                self.lines.volume_spike[0] = display_ratio
                # Color code: red during squeeze, green otherwise
                if in_squeeze:
                    self.plotlines.volume_spike.color = 'red'
                else:
                    self.plotlines.volume_spike.color = 'green'
            else:
                self.lines.volume_spike[0] = float('nan')

            # Squeeze volume line (shows volume during squeeze)
            if in_squeeze:
                self.lines.squeeze_volume[0] = display_ratio
                # Color based on volume level
                if volume_ratio < self.p.squeeze_threshold:
                    self.plotlines.squeeze_volume.color = 'blue'  # Low volume consolidation
                elif volume_ratio > 1.5:
                    self.plotlines.squeeze_volume.color = 'orange'  # High volume
                else:
                    self.plotlines.squeeze_volume.color = 'gray'  # Normal
            else:
                self.lines.squeeze_volume[0] = float('nan')
        else:
            self.lines.volume_spike[0] = float('nan')
            self.lines.squeeze_volume[0] = float('nan')
            self.lines.normalized_volume[0] = 1.0

