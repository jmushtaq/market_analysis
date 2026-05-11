import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class EnhancedVWAPDeviation(bt.Indicator):
    """
    Enhanced VWAP Deviation Indicator with optional advanced features.

    Core: Measures how far price is above/below VWAP (-100 to +100 scale)

    Optional Features:
    1. ATR-normalized deviation (adjusts for volatility)
    2. Statistical bands (standard deviation-based overbought/oversold zones)
    3. Momentum indicator (rate of change of deviation)
    4. Volume confirmation filter

    Positive values: Price above VWAP
    Negative values: Price below VWAP
    """

    lines = (
        'signal', 'zero_line',
        'raw_deviation',  # Raw percentage deviation
        'atr_normalized',  # ATR-normalized deviation
        'upper_band1', 'upper_band2',  # Statistical bands +1σ, +2σ
        'lower_band1', 'lower_band2',  # Statistical bands -1σ, -2σ
        'momentum',  # Rate of change of deviation
        'volume_ratio',  # Current volume / average volume
    )

    params = (
        # Core parameters
        ('vwap_line', None),
        ('price_source', 'close'),
        ('smooth_period', 3),
        ('cap_at_100', True),
        ('show_zero_line', True),

        # Feature toggles
        ('use_atr_normalization', False),
        ('use_statistical_bands', False),
        ('use_momentum', False),
        ('use_volume_confirmation', False),

        # ATR normalization parameters
        ('atr_period', 14),
        ('atr_multiplier', 1.0),

        # Statistical bands parameters
        ('band_lookback', 100),
        ('band_std_dev', 2),  # How many standard deviations for bands

        # Momentum parameters
        ('momentum_period', 5),  # Period for rate of change

        # Volume confirmation parameters
        ('volume_ma_period', 20),
        ('volume_threshold', 1.2),  # Minimum volume ratio for confirmation

        # Plot customization
        ('show_all_lines', False),  # Show all intermediate lines
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Enhanced VWAP Deviation',
        plotymargin=0.1,
    )

    plotlines = dict(
        signal=dict(
            color='green',
            linewidth=1,
            alpha=0.8,
        ),
        zero_line=dict(
            color='black',
            linewidth=1,
            alpha=0.3,
            linestyle='--',
            _plotskip=lambda self: not self.params.show_zero_line,
        ),
        raw_deviation=dict(
            color='gray',
            linewidth=1,
            alpha=0.3,
            _plotskip=True,  # Hidden by default
        ),
        atr_normalized=dict(
            color='purple',
            linewidth=1,
            alpha=0.5,
            _plotskip=lambda self: not (self.params.use_atr_normalization and self.params.show_all_lines),
        ),
        upper_band1=dict(
            color='orange',
            linewidth=1,
            alpha=0.5,
            linestyle='--',
            _plotskip=lambda self: not self.params.use_statistical_bands,
        ),
        upper_band2=dict(
            color='red',
            linewidth=1,
            alpha=0.3,
            linestyle='--',
            _plotskip=lambda self: not self.params.use_statistical_bands,
        ),
        lower_band1=dict(
            color='lightgreen',
            linewidth=1,
            alpha=0.5,
            linestyle='--',
            _plotskip=lambda self: not self.params.use_statistical_bands,
        ),
        lower_band2=dict(
            color='green',
            linewidth=1,
            alpha=0.3,
            linestyle='--',
            _plotskip=lambda self: not self.params.use_statistical_bands,
        ),
        momentum=dict(
            color='cyan',
            linewidth=1,
            alpha=0.6,
            _plotskip=lambda self: not (self.params.use_momentum and self.params.show_all_lines),
        ),
        volume_ratio=dict(
            color='brown',
            linewidth=1,
            alpha=0.4,
            _plotskip=lambda self: not (self.params.use_volume_confirmation and self.params.show_all_lines),
        ),
    )

    def __init__(self):
        # Validate VWAP line
        if self.p.vwap_line is None:
            raise ValueError("vwap_line parameter must be provided")

        # Store VWAP line
        self.vwap = self.p.vwap_line

        # Set price source
        self._set_price_source()

        # Initialize feature-specific components
        self._init_features()

        # Setup smoothing buffer
        self.smooth_buffer = []

        # Setup history buffer for statistical bands
        if self.p.use_statistical_bands:
            self.deviation_history = []

        # For horizontal reference lines in plot
        self.plotinfo.plothlines = self._get_horizontal_lines()

    def _set_price_source(self):
        """Set the price source based on parameter."""
        if self.p.price_source == 'close':
            self.price = self.data.close
        elif self.p.price_source == 'open':
            self.price = self.data.open
        elif self.p.price_source == 'high':
            self.price = self.data.high
        elif self.p.price_source == 'low':
            self.price = self.data.low
        elif self.p.price_source == 'mid':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hl2':
            self.price = (self.data.high + self.data.low) / 2
        elif self.p.price_source == 'hlc3':
            self.price = (self.data.high + self.data.low + self.data.close) / 3
        elif self.p.price_source == 'ohlc4':
            self.price = (self.data.open + self.data.high + self.data.low + self.data.close) / 4
        else:
            raise ValueError(f"Invalid price_source: {self.p.price_source}")

    def _init_features(self):
        """Initialize optional feature components."""
        # ATR normalization
        if self.p.use_atr_normalization:
            self.atr = btind.ATR(self.data, period=self.p.atr_period)

        # Volume confirmation
        if self.p.use_volume_confirmation:
            self.volume_sma = btind.SimpleMovingAverage(
                self.data.volume, period=self.p.volume_ma_period
            )

    def _get_horizontal_lines(self):
        """Get horizontal lines for plotting based on active features."""
        lines = [-100, -50, 0, 50, 100]

        if self.p.use_statistical_bands:
            # Add statistical band levels (will be dynamically updated)
            lines.extend([-self.p.band_std_dev, self.p.band_std_dev])

        return lines

    def _calculate_raw_deviation(self):
        """Calculate raw percentage deviation from VWAP."""
        vwap_val = self.vwap[0]
        price_val = self.price[0]

        if np.isnan(vwap_val) or np.isnan(price_val) or vwap_val == 0:
            return float('nan')

        deviation = ((price_val - vwap_val) / vwap_val) * 100

        if self.p.cap_at_100:
            deviation = max(-100, min(100, deviation))

        return deviation

    def _calculate_atr_normalized(self, raw_deviation):
        """Calculate ATR-normalized deviation."""
        if not self.p.use_atr_normalization or np.isnan(raw_deviation):
            return raw_deviation

        atr_val = self.atr[0]
        price_val = self.price[0]

        if np.isnan(atr_val) or atr_val == 0 or price_val == 0:
            return raw_deviation

        # Normalize by ATR as percentage of price
        atr_pct = (atr_val / price_val) * 100
        if atr_pct == 0:
            return raw_deviation

        # Normalize deviation by volatility (ATR)
        normalized = raw_deviation / (atr_pct * self.p.atr_multiplier)

        # Cap at reasonable levels
        normalized = max(-3, min(3, normalized)) * 100

        return normalized

    def _update_statistical_bands(self, deviation):
        """Update statistical bands based on deviation history."""
        if not self.p.use_statistical_bands or np.isnan(deviation):
            return 0, 0, 0, 0  # Return zeros for bands

        # Add to history
        self.deviation_history.append(deviation)

        # Keep history size limited
        if len(self.deviation_history) > self.p.band_lookback:
            self.deviation_history.pop(0)

        if len(self.deviation_history) < 2:
            return 0, 0, 0, 0

        # Calculate mean and standard deviation
        mean = np.mean(self.deviation_history)
        std = np.std(self.deviation_history)

        # Calculate bands
        upper_band1 = mean + std
        upper_band2 = mean + (std * self.p.band_std_dev)
        lower_band1 = mean - std
        lower_band2 = mean - (std * self.p.band_std_dev)

        return upper_band1, upper_band2, lower_band1, lower_band2

    def _calculate_momentum(self, current_deviation):
        """Calculate momentum (rate of change) of deviation."""
        if not self.p.use_momentum:
            return 0

        # Store recent deviations for momentum calculation
        if not hasattr(self, 'momentum_buffer'):
            self.momentum_buffer = []

        if not np.isnan(current_deviation):
            self.momentum_buffer.append(current_deviation)

            # Keep buffer size limited to momentum period
            if len(self.momentum_buffer) > self.p.momentum_period:
                self.momentum_buffer.pop(0)

        if len(self.momentum_buffer) < 2:
            return 0

        # Calculate rate of change
        oldest = self.momentum_buffer[0]
        newest = self.momentum_buffer[-1]

        if oldest == 0:
            return 0

        momentum = ((newest - oldest) / abs(oldest)) * 100
        return momentum

    def _calculate_volume_ratio(self):
        """Calculate current volume relative to average."""
        if not self.p.use_volume_confirmation:
            return 1.0  # Neutral ratio

        volume = self.data.volume[0]
        volume_sma = self.volume_sma[0]

        if np.isnan(volume) or np.isnan(volume_sma) or volume_sma == 0:
            return 1.0

        return volume / volume_sma

    def _calculate_composite_signal(self, raw_deviation, atr_normalized, volume_ratio):
        """Calculate composite signal combining all active features."""
        # Start with base deviation (choose ATR normalized if enabled)
        if self.p.use_atr_normalization and not np.isnan(atr_normalized):
            base_signal = atr_normalized
        else:
            base_signal = raw_deviation

        # Apply volume confirmation if enabled
        if self.p.use_volume_confirmation:
            if volume_ratio < self.p.volume_threshold:
                # Low volume - reduce signal strength
                base_signal = base_signal * 0.5

        return base_signal

    def _update_plot_colors(self, signal_value, volume_ratio):
        """Update plot colors based on signal value and volume confirmation."""
        if np.isnan(signal_value):
            return

        # Base color on signal value
        if signal_value > 5:
            self.plotlines.signal.color = 'green'
        elif signal_value < -5:
            self.plotlines.signal.color = 'red'
        else:
            self.plotlines.signal.color = 'blue'

        # Add intensity based on volume confirmation
        if self.p.use_volume_confirmation:
            if volume_ratio > self.p.volume_threshold:
                # High volume confirmation - make line bolder
                self.plotlines.signal.linewidth = 3
                self.plotlines.signal.alpha = 1.0
            else:
                # Low volume - make line fainter
                self.plotlines.signal.linewidth = 1.5
                self.plotlines.signal.alpha = 0.5

    def next(self):
        """Calculate all indicator values for current bar."""
        # 1. Calculate raw deviation
        raw_deviation = self._calculate_raw_deviation()
        self.lines.raw_deviation[0] = raw_deviation

        # 2. Calculate ATR-normalized deviation (if enabled)
        atr_normalized = self._calculate_atr_normalized(raw_deviation)
        self.lines.atr_normalized[0] = atr_normalized

        # 3. Update statistical bands (if enabled)
        if self.p.use_statistical_bands:
            ub1, ub2, lb1, lb2 = self._update_statistical_bands(raw_deviation)
            self.lines.upper_band1[0] = ub1
            self.lines.upper_band2[0] = ub2
            self.lines.lower_band1[0] = lb1
            self.lines.lower_band2[0] = lb2

        # 4. Calculate momentum (if enabled)
        momentum = self._calculate_momentum(raw_deviation)
        self.lines.momentum[0] = momentum

        # 5. Calculate volume ratio (if enabled)
        volume_ratio = self._calculate_volume_ratio()
        self.lines.volume_ratio[0] = volume_ratio

        # 6. Calculate composite signal
        composite_signal = self._calculate_composite_signal(
            raw_deviation, atr_normalized, volume_ratio
        )

        # 7. Apply smoothing to composite signal
        if self.p.smooth_period > 1:
            if not np.isnan(composite_signal):
                self.smooth_buffer.append(composite_signal)

            # Keep buffer size limited
            if len(self.smooth_buffer) > self.p.smooth_period:
                self.smooth_buffer.pop(0)

            # Calculate smoothed signal
            if len(self.smooth_buffer) > 0:
                final_signal = np.mean(self.smooth_buffer)
            else:
                final_signal = composite_signal
        else:
            final_signal = composite_signal

        # 8. Set output lines
        self.lines.signal[0] = final_signal
        self.lines.zero_line[0] = 0

        # 9. Update plot colors
        self._update_plot_colors(final_signal, volume_ratio)

    def get_deviation_info(self):
        """Get comprehensive deviation information with all active features."""
        info = {
            # Core values
            'signal': self.lines.signal[0],
            'raw_deviation': self.lines.raw_deviation[0],
            'atr_normalized': self.lines.atr_normalized[0] if self.p.use_atr_normalization else None,

            # Statistical bands info
            'statistical_bands': {
                'enabled': self.p.use_statistical_bands,
                'upper_band1': self.lines.upper_band1[0] if self.p.use_statistical_bands else None,
                'upper_band2': self.lines.upper_band2[0] if self.p.use_statistical_bands else None,
                'lower_band1': self.lines.lower_band1[0] if self.p.use_statistical_bands else None,
                'lower_band2': self.lines.lower_band2[0] if self.p.use_statistical_bands else None,
                'in_upper_band': self.lines.signal[0] > self.lines.upper_band1[0] if self.p.use_statistical_bands else False,
                'in_lower_band': self.lines.signal[0] < self.lines.lower_band1[0] if self.p.use_statistical_bands else False,
            } if self.p.use_statistical_bands else None,

            # Momentum info
            'momentum': {
                'enabled': self.p.use_momentum,
                'value': self.lines.momentum[0] if self.p.use_momentum else None,
                'rising': self.lines.momentum[0] > 0 if self.p.use_momentum and not np.isnan(self.lines.momentum[0]) else False,
                'falling': self.lines.momentum[0] < 0 if self.p.use_momentum and not np.isnan(self.lines.momentum[0]) else False,
            } if self.p.use_momentum else None,

            # Volume confirmation info
            'volume': {
                'enabled': self.p.use_volume_confirmation,
                'ratio': self.lines.volume_ratio[0] if self.p.use_volume_confirmation else None,
                'confirmed': self.lines.volume_ratio[0] > self.p.volume_threshold if self.p.use_volume_confirmation else True,
            } if self.p.use_volume_confirmation else None,

            # Summary flags
            'above_vwap': self.lines.signal[0] > 0 if not np.isnan(self.lines.signal[0]) else False,
            'below_vwap': self.lines.signal[0] < 0 if not np.isnan(self.lines.signal[0]) else False,
            'strength': self._get_strength_level(self.lines.signal[0]),
            'features_active': {
                'atr_normalization': self.p.use_atr_normalization,
                'statistical_bands': self.p.use_statistical_bands,
                'momentum': self.p.use_momentum,
                'volume_confirmation': self.p.use_volume_confirmation,
            }
        }

        return info

    def _get_strength_level(self, deviation):
        """Classify deviation strength."""
        if np.isnan(deviation):
            return 'unknown'

        abs_dev = abs(deviation)

        if abs_dev < 1:
            return 'weak'
        elif abs_dev < 3:
            return 'moderate'
        elif abs_dev < 10:
            return 'strong'
        else:
            return 'extreme'

    def get_signal_recommendation(self):
        """Get trading recommendation based on all active features."""
        info = self.get_deviation_info()
        signal = info['signal']

        if np.isnan(signal):
            return 'neutral', 'insufficient_data'

        recommendation = 'neutral'
        confidence = 'low'
        reasons = []

        # Check statistical bands (if enabled)
        if self.p.use_statistical_bands:
            if signal > info['statistical_bands']['upper_band2']:
                recommendation = 'oversold_reversal'
                confidence = 'high'
                reasons.append('Extreme overbought (above 2σ band)')
            elif signal > info['statistical_bands']['upper_band1']:
                recommendation = 'overbought'
                confidence = 'medium'
                reasons.append('Overbought (above 1σ band)')
            elif signal < info['statistical_bands']['lower_band2']:
                recommendation = 'oversold_reversal'
                confidence = 'high'
                reasons.append('Extreme oversold (below 2σ band)')
            elif signal < info['statistical_bands']['lower_band1']:
                recommendation = 'oversold'
                confidence = 'medium'
                reasons.append('Oversold (below 1σ band)')

        # Check momentum (if enabled)
        if self.p.use_momentum and info['momentum']:
            momentum = info['momentum']['value']
            if momentum > 10:
                reasons.append(f'Strong upward momentum ({momentum:.1f})')
                if recommendation == 'neutral':
                    recommendation = 'bullish'
            elif momentum < -10:
                reasons.append(f'Strong downward momentum ({momentum:.1f})')
                if recommendation == 'neutral':
                    recommendation = 'bearish'

        # Check volume confirmation (if enabled)
        if self.p.use_volume_confirmation and info['volume']:
            if info['volume']['confirmed']:
                confidence = 'high' if confidence != 'high' else confidence
                reasons.append('Volume confirmation present')
            else:
                confidence = 'low'
                reasons.append('Low volume - weak signal')

        # Base recommendation on deviation
        if recommendation == 'neutral':
            if signal > 10:
                recommendation = 'bullish'
                reasons.append('Strongly above VWAP')
            elif signal < -10:
                recommendation = 'bearish'
                reasons.append('Strongly below VWAP')
            elif signal > 5:
                recommendation = 'mildly_bullish'
                reasons.append('Moderately above VWAP')
            elif signal < -5:
                recommendation = 'mildly_bearish'
                reasons.append('Moderately below VWAP')

        return {
            'recommendation': recommendation,
            'confidence': confidence,
            'signal_strength': abs(signal),
            'reasons': reasons,
            'raw_signal': signal,
        }


# Factory function for easy creation
def create_enhanced_vwap_deviation(
    data,
    vwap_line,
    price_source='close',
    smooth_period=3,
    use_atr_normalization=False,
    use_statistical_bands=False,
    use_momentum=False,
    use_volume_confirmation=False,
    **kwargs
):
    """
    Create an EnhancedVWAPDeviation indicator with specified features.

    Args:
        data: Backtrader data feed
        vwap_line: VWAP line from another indicator
        price_source: Which price to use ('close', 'mid', etc.)
        smooth_period: Smoothing period for signal
        use_atr_normalization: Enable ATR normalization
        use_statistical_bands: Enable statistical bands
        use_momentum: Enable momentum indicator
        use_volume_confirmation: Enable volume confirmation
        **kwargs: Additional parameters for EnhancedVWAPDeviation

    Returns:
        EnhancedVWAPDeviation indicator instance
    """
    return EnhancedVWAPDeviation(
        data,
        vwap_line=vwap_line,
        price_source=price_source,
        smooth_period=smooth_period,
        use_atr_normalization=use_atr_normalization,
        use_statistical_bands=use_statistical_bands,
        use_momentum=use_momentum,
        use_volume_confirmation=use_volume_confirmation,
        **kwargs
    )


# Example usage in a strategy
class EnhancedVWAPDeviationStrategy(bt.Strategy):
    """
    Example strategy using the enhanced VWAP deviation indicator.
    """

    params = (
        # Feature toggles
        ('use_atr', True),
        ('use_bands', True),
        ('use_momentum', True),
        ('use_volume', True),
    )

    def __init__(self):
        # Create your VWAP indicator
        self.vwap = AnchoredVWAP(self.data0, anchor='session')

        # Create enhanced VWAP deviation with selected features
        self.vwap_dev = EnhancedVWAPDeviation(
            self.data0,
            vwap_line=self.vwap.lines.vwap,
            price_source='close',
            smooth_period=3,

            # Feature toggles
            use_atr_normalization=self.params.use_atr,
            use_statistical_bands=self.params.use_bands,
            use_momentum=self.params.use_momentum,
            use_volume_confirmation=self.params.use_volume,

            # Feature parameters
            atr_period=14,
            band_lookback=100,
            band_std_dev=2,
            momentum_period=5,
            volume_ma_period=20,
            volume_threshold=1.2,
        )

        # Cross signals
        self.cross_above_zero = btind.CrossOver(self.vwap_dev.lines.signal, 0)
        self.cross_below_zero = btind.CrossOver(0, self.vwap_dev.lines.signal)

    def next(self):
        # Get comprehensive info
        info = self.vwap_dev.get_deviation_info()
        recommendation = self.vwap_dev.get_signal_recommendation()

        # Example trading logic using enhanced features
        if recommendation['recommendation'] in ['bullish', 'oversold_reversal']:
            if recommendation['confidence'] == 'high':
                self.log(f"STRONG BUY: {', '.join(recommendation['reasons'])}")
                # Consider entering long position
            elif recommendation['confidence'] == 'medium':
                self.log(f"BUY: {', '.join(recommendation['reasons'])}")
                # Consider smaller long position

        elif recommendation['recommendation'] in ['bearish', 'overbought']:
            if recommendation['confidence'] == 'high':
                self.log(f"STRONG SELL: {', '.join(recommendation['reasons'])}")
                # Consider entering short position

        # Volume-based filtering
        if self.params.use_volume and info['volume']:
            if not info['volume']['confirmed']:
                self.log("Warning: Low volume - signal may be weak")

    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()} {txt}')


# Placeholder for your AnchoredVWAP
class AnchoredVWAP(bt.Indicator):
    """Your existing AnchoredVWAP implementation"""
    lines = ('vwap',)
    params = (('anchor', 'session'),)

    def __init__(self):
        # Replace with your actual implementation
        self.lines.vwap = btind.SimpleMovingAverage(self.data.close, period=20)


if __name__ == '__main__':
    # Quick test
    cerebro = bt.Cerebro()

    # Add some dummy data for testing
    data = bt.feeds.GenericCSVData(
        dataname='your_data.csv',
        dtformat=('%Y-%m-%d'),
        timeframe=bt.TimeFrame.Days,
    )
    cerebro.adddata(data)

    # Test with all features enabled
    cerebro.addstrategy(
        EnhancedVWAPDeviationStrategy,
        use_atr=True,
        use_bands=True,
        use_momentum=True,
        use_volume=True,
    )

    print("Enhanced VWAP Deviation indicator loaded successfully!")

