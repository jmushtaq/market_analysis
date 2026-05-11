import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VolatilityContractionPattern(bt.Indicator):
    """
    Volatility Contraction Pattern (VCP) Indicator

    Identifies VCP patterns characterized by:
    1. Decreasing price range (volatility contraction)
    2. Decreasing volume (quiet period)
    3. Volume confirmation on breakout
    4. Pattern of 2-4 contractions

    Based on Mark Minervini's VCP principles
    """
    lines = (
        'vcp_signal',           # VCP signal strength (0-100)
        'contraction_count',    # Number of contractions detected (scaled 0-100)
        'volatility_ratio',     # Current vs average volatility (scaled 0-100)
        'volume_ratio',         # Current vs average volume (scaled 0-100)
        'breakout_signal',      # Breakout signal (0-100)
        'pattern_complete',     # Pattern completion flag (0-100)
    )

    params = (
        ('lookback', 20),               # Lookback period for volatility calculation
        ('min_contractions', 2),        # Minimum contractions for valid VCP
        ('max_contractions', 4),        # Maximum contractions for valid VCP
        ('volatility_threshold', 0.7),  # Volatility contraction threshold
        ('volume_threshold', 0.6),      # Volume contraction threshold
        ('breakout_multiplier', 1.1),   # Breakout multiplier above recent high
        ('volume_spike_multiplier', 1.5),  # Volume spike multiplier
        ('trend_filter', True),         # Require uptrend before contraction
        ('trend_period', 50),           # Period for trend analysis
        ('volatility_cap', 2.0),        # Cap for volatility ratio before scaling
        ('volume_cap', 3.0),            # Cap for volume ratio before scaling
    )

    plotinfo = dict(
        subplot=True,
        plotname='VCP Pattern',
        plotlinelabels=True,
        plotymargin=0.05,
        plothlines=[0, 25, 50, 75, 100],  # Reference lines
        plotyticks=[0, 25, 50, 75, 100],  # Force y-axis ticks
    )

    plotlines = dict(
        vcp_signal=dict(
            _name='VCP Signal',
            color='blue',
            linewidth=2,
            _plotskip=False,
        ),
        contraction_count=dict(
            _name='Contractions',
            color='green',
            linewidth=1,
            linestyle='--',
            alpha=0.7,
            _plotskip=False,
        ),
        volatility_ratio=dict(
            _name='Volatility Ratio',
            color='cyan',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        volume_ratio=dict(
            _name='Volume Ratio',
            color='red',
            linewidth=1,
            alpha=0.8,
            _plotskip=False,
        ),
        breakout_signal=dict(
            _name='Breakout',
            color='purple',
            linewidth=0,
            marker='^',
            markersize=8,
            fillstyle='full',
            _plotskip=True,
        ),
        pattern_complete=dict(
            _name='Pattern Complete',
            color='darkgreen',
            linewidth=0,
            marker='o',
            markersize=10,
            fillstyle='full',
            _plotskip=True,
        ),
    )

    def __init__(self):
        # Calculate True Range for volatility
        self.tr = btind.TrueRange(self.data)

        # Moving averages for volatility and volume
        self.atr = btind.AverageTrueRange(self.data, period=self.p.lookback)
        self.avg_volume = btind.SimpleMovingAverage(self.data.volume, period=self.p.lookback)

        # Price-based indicators
        self.highest = btind.Highest(self.data.high, period=self.p.lookback)
        self.lowest = btind.Lowest(self.data.low, period=self.p.lookback)

        # For trend analysis
        if self.p.trend_filter:
            self.sma50 = btind.SimpleMovingAverage(self.data.close, period=self.p.trend_period)
            self.sma20 = btind.SimpleMovingAverage(self.data.close, period=20)

        # For contraction counting
        self.contraction_start = None
        self.contraction_highs = []
        self.contraction_lows = []
        self.current_contraction = 0
        self.pattern_high = None
        self.pattern_low = None

        # For breakout tracking
        self.breakout_level = None
        self.in_pattern = False

        # Buffers for pattern recognition
        self.range_buffer = []
        self.volume_buffer = []
        self.volatility_buffer = []

    def _calculate_volatility_ratio(self):
        """Calculate current volatility relative to average"""
        if len(self) < self.p.lookback:
            return 1.0

        current_range = self.data.high[0] - self.data.low[0]
        avg_range = self.atr[0]

        if avg_range > 0:
            return current_range / avg_range
        return 1.0

    def _calculate_volume_ratio(self):
        """Calculate current volume relative to average"""
        if len(self) < self.p.lookback:
            return 1.0

        current_volume = self.data.volume[0]
        avg_volume = self.avg_volume[0]

        if avg_volume > 0:
            return current_volume / avg_volume
        return 1.0

    def _scale_to_100(self, value, cap_value):
        """Scale a value to 0-100 range with capping"""
        # Cap the value
        capped_value = min(value, cap_value)
        # Scale to 0-100
        scaled_value = (capped_value / cap_value) * 100
        return scaled_value

    def _scale_contraction_count(self, count):
        """Scale contraction count to 0-100 range"""
        if self.p.max_contractions > 0:
            return min(100, (count / self.p.max_contractions) * 100)
        return 0

    def _is_uptrend(self):
        """Check if price is in uptrend"""
        if not self.p.trend_filter:
            return True

        if len(self) < self.p.trend_period:
            return False

        # Price above 50-period SMA and 20-period SMA
        price_above_sma50 = self.data.close[0] > self.sma50[0]
        price_above_sma20 = self.data.close[0] > self.sma20[0]
        sma20_above_sma50 = self.sma20[0] > self.sma50[0]

        # Check slope of SMA50
        if len(self) > self.p.trend_period * 2:
            sma50_slope = self.sma50[0] - self.sma50[-self.p.trend_period//4]
            sma50_up = sma50_slope > 0
            return price_above_sma50 and price_above_sma20 and sma20_above_sma50 and sma50_up
        else:
            return price_above_sma50 and price_above_sma20 and sma20_above_sma50

    def _detect_contraction(self, volatility_ratio, volume_ratio):
        """Detect volatility contraction - using raw ratios"""
        # Check for contraction conditions
        vol_contraction = volatility_ratio < self.p.volatility_threshold
        vol_declining = len(self.volatility_buffer) > 1 and volatility_ratio < np.mean(self.volatility_buffer[-5:])

        volume_contraction = volume_ratio < self.p.volume_threshold
        volume_declining = len(self.volume_buffer) > 1 and volume_ratio < np.mean(self.volume_buffer[-5:])

        # Range contraction
        current_range = self.data.high[0] - self.data.low[0]
        range_contraction = False
        if len(self.range_buffer) > 0:
            avg_range = np.mean(self.range_buffer[-5:]) if len(self.range_buffer) >= 5 else self.range_buffer[-1]
            range_contraction = current_range < avg_range * self.p.volatility_threshold

        return (vol_contraction or range_contraction) and volume_contraction

    def _count_contractions(self):
        """Count consecutive contractions"""
        if len(self.volatility_buffer) < 10:
            return 0

        # Look for pattern of contractions
        contractions = 0
        in_contraction = False
        contraction_length = 0

        # Analyze recent volatility pattern
        for i in range(min(50, len(self.volatility_buffer))):
            idx = -i - 1
            vol_ratio = self.volatility_buffer[idx]
            vol_contraction = vol_ratio < self.p.volatility_threshold

            if vol_contraction and not in_contraction:
                in_contraction = True
                contraction_length = 1
            elif vol_contraction and in_contraction:
                contraction_length += 1
            elif not vol_contraction and in_contraction:
                if contraction_length >= 3:  # Minimum contraction duration
                    contractions += 1
                in_contraction = False
                contraction_length = 0

        return min(contractions, self.p.max_contractions)

    def _calculate_vcp_score(self):
        """Calculate VCP pattern score"""
        score = 0

        # Get raw ratios from buffers (not scaled values)
        if self.volatility_buffer and self.volume_buffer:
            raw_vol_ratio = self.volatility_buffer[-1]
            raw_vol_ratio = self.volume_buffer[-1]

            # Volatility contraction score (using raw ratio)
            if raw_vol_ratio < self.p.volatility_threshold:
                score += 30
            elif raw_vol_ratio < self.p.volatility_threshold * 1.2:
                score += 15

            # Volume contraction score (using raw ratio)
            if raw_vol_ratio < self.p.volume_threshold:
                score += 30
            elif raw_vol_ratio < self.p.volume_threshold * 1.2:
                score += 15

        # Contraction count score
        contractions = self._count_contractions()
        if self.p.min_contractions <= contractions <= self.p.max_contractions:
            score += min(30, contractions * 10)

        # Trend score
        if self._is_uptrend():
            score += 10

        return min(100, score)

    def _detect_breakout(self):
        """Detect breakout from contraction pattern"""
        if not self.in_pattern or self.pattern_high is None:
            return False, None

        # Calculate breakout level
        breakout_level = self.pattern_high * self.p.breakout_multiplier

        # Check for breakout
        breakout = self.data.close[0] > breakout_level

        # Check for volume confirmation
        volume_confirmation = self.data.volume[0] > self.avg_volume[0] * self.p.volume_spike_multiplier

        return breakout and volume_confirmation, breakout_level

    def next(self):
        # Calculate raw ratios
        raw_volatility_ratio = self._calculate_volatility_ratio()
        raw_volume_ratio = self._calculate_volume_ratio()

        # Update buffers with raw values
        self.volatility_buffer.append(raw_volatility_ratio)
        self.volume_buffer.append(raw_volume_ratio)
        self.range_buffer.append(self.data.high[0] - self.data.low[0])

        # Keep buffers at reasonable size
        if len(self.volatility_buffer) > 100:
            self.volatility_buffer.pop(0)
        if len(self.volume_buffer) > 100:
            self.volume_buffer.pop(0)
        if len(self.range_buffer) > 100:
            self.range_buffer.pop(0)

        # Scale ratios to 0-100 for display
        scaled_volatility_ratio = self._scale_to_100(raw_volatility_ratio, self.p.volatility_cap)
        scaled_volume_ratio = self._scale_to_100(raw_volume_ratio, self.p.volume_cap)

        # Set scaled line values
        self.lines.volatility_ratio[0] = scaled_volatility_ratio
        self.lines.volume_ratio[0] = scaled_volume_ratio

        # Detect contraction using raw ratios
        contraction_detected = self._detect_contraction(raw_volatility_ratio, raw_volume_ratio)

        # Update contraction tracking
        if contraction_detected:
            if not self.in_pattern:
                self.in_pattern = True
                self.pattern_high = self.data.high[0]
                self.pattern_low = self.data.low[0]
                self.current_contraction = 1
            else:
                # Update pattern boundaries
                self.pattern_high = max(self.pattern_high, self.data.high[0])
                self.pattern_low = min(self.pattern_low, self.data.low[0])
                self.current_contraction += 1
        else:
            if self.in_pattern and self.current_contraction >= 5:  # Pattern broken
                self.in_pattern = False
                self.current_contraction = 0

        # Count contractions
        contraction_count = self._count_contractions()
        scaled_contraction_count = self._scale_contraction_count(contraction_count)
        self.lines.contraction_count[0] = scaled_contraction_count

        # Calculate VCP signal
        vcp_score = self._calculate_vcp_score()
        self.lines.vcp_signal[0] = vcp_score

        # Detect breakout
        breakout_detected, breakout_level = self._detect_breakout()
        self.lines.breakout_signal[0] = 100 if breakout_detected else 0

        # Pattern completion
        pattern_complete = (contraction_count >= self.p.min_contractions and
                           vcp_score >= 70 and
                           self._is_uptrend())
        self.lines.pattern_complete[0] = 100 if pattern_complete else 0

    def get_vcp_status(self):
        """Get current VCP pattern status"""
        # Get raw ratios from buffers
        raw_vol_ratio = self.volatility_buffer[-1] if self.volatility_buffer else 1.0
        raw_vol_ratio = self.volume_buffer[-1] if self.volume_buffer else 1.0

        return {
            'signal_strength': self.lines.vcp_signal[0],
            'contractions': int(self._count_contractions()),  # Raw count
            'volatility_ratio': raw_vol_ratio,  # Raw ratio
            'volume_ratio': raw_vol_ratio,  # Raw ratio
            'pattern_complete': bool(self.lines.pattern_complete[0] > 50),
            'breakout_signal': bool(self.lines.breakout_signal[0] > 50),
            'in_uptrend': self._is_uptrend(),
            'in_contraction': raw_vol_ratio < self.p.volatility_threshold,
        }

    def get_pattern_details(self):
        """Get detailed pattern information"""
        if self.pattern_high is None or self.pattern_low is None:
            return None

        pattern_range = self.pattern_high - self.pattern_low
        current_position = (self.data.close[0] - self.pattern_low) / pattern_range if pattern_range > 0 else 0.5

        return {
            'pattern_high': self.pattern_high,
            'pattern_low': self.pattern_low,
            'pattern_range': pattern_range,
            'current_position': current_position,
            'contraction_count': self.current_contraction,
            'breakout_level': self.pattern_high * self.p.breakout_multiplier if self.pattern_high else None,
        }

    def _plotlabel(self):
        """Return labels for the legend"""
        labels = ['VCP Pattern']
        if self.p.trend_filter:
            labels.append(f'Trend Filter ON')
        return labels


# Optional: Enhanced VCP with pattern recognition
class EnhancedVCP(VolatilityContractionPattern):
    """
    Enhanced VCP with specific pattern recognition:
    - TIGHTENING price action
    - PIVOT POINTS identification
    - SUPPORT/RESISTANCE levels
    """

    lines = ('tightening', 'pivot_strength')

    params = (
        ('pivot_lookback', 10),
        ('tightening_threshold', 0.3),
    )

    plotlines = dict(
        tightening=dict(
            _name='Tightening Score',
            color='cyan',
            linewidth=1,
            alpha=0.7,
            _plotskip=False,
        ),
        pivot_strength=dict(
            _name='Pivot Strength',
            color='magenta',
            linewidth=0,
            marker='s',
            markersize=4,
            _plotskip=True,
        ),
    )

    def __init__(self):
        super().__init__()

        # For pivot point detection
        self.pivot_highs = []
        self.pivot_lows = []

        # For tightening detection
        self.range_tightening = []

    def _detect_pivot_points(self):
        """Detect pivot highs and lows"""
        if len(self.data.close) < self.params.pivot_lookback * 2:
            return 0

        # Check for pivot high
        pivot_window = self.params.pivot_lookback
        current_idx = len(self.data.close) - 1

        # Look for local maximum
        is_pivot_high = True
        for i in range(1, pivot_window + 1):
            if (current_idx - i >= 0 and
                self.data.high[current_idx] < self.data.high[current_idx - i]):
                is_pivot_high = False
                break
            if (current_idx + i < len(self.data.close) and
                self.data.high[current_idx] < self.data.high[current_idx + i]):
                is_pivot_high = False
                break

        # Look for local minimum
        is_pivot_low = True
        for i in range(1, pivot_window + 1):
            if (current_idx - i >= 0 and
                self.data.low[current_idx] > self.data.low[current_idx - i]):
                is_pivot_low = False
                break
            if (current_idx + i < len(self.data.close) and
                self.data.low[current_idx] > self.data.low[current_idx + i]):
                is_pivot_low = False
                break

        pivot_strength = 0
        if is_pivot_high:
            pivot_strength = 100  # Scaled to 100
            self.pivot_highs.append(self.data.high[current_idx])
        elif is_pivot_low:
            pivot_strength = -100  # Scaled to -100
            self.pivot_lows.append(self.data.low[current_idx])

        # Keep buffers reasonable
        if len(self.pivot_highs) > 20:
            self.pivot_highs.pop(0)
        if len(self.pivot_lows) > 20:
            self.pivot_lows.pop(0)

        return pivot_strength

    def _detect_tightening(self):
        """Detect tightening price action (decreasing ranges)"""
        if len(self.range_buffer) < 10:
            return 0

        recent_ranges = self.range_buffer[-10:]
        if len(recent_ranges) < 5:
            return 0

        # Calculate range reduction
        range_reduction = []
        for i in range(1, len(recent_ranges)):
            if recent_ranges[i-1] > 0:
                reduction = (recent_ranges[i-1] - recent_ranges[i]) / recent_ranges[i-1]
                range_reduction.append(reduction)

        if not range_reduction:
            return 0

        avg_reduction = np.mean(range_reduction)
        tightening_score = min(1.0, max(0.0, avg_reduction / self.params.tightening_threshold))

        return tightening_score * 100  # Already scaled to 0-100

    def next(self):
        super().next()

        # Detect pivot points (already scaled)
        pivot_strength = self._detect_pivot_points()
        self.lines.pivot_strength[0] = pivot_strength

        # Detect tightening (already scaled to 0-100)
        tightening_score = self._detect_tightening()
        self.lines.tightening[0] = tightening_score

        # Enhance VCP signal with tightening
        if tightening_score > 50:
            self.lines.vcp_signal[0] = min(100, self.lines.vcp_signal[0] + 10)

