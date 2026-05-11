import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


# BAND INDICATORS FOR MAIN CHART PLOTTING
class BollingerBands(bt.Indicator):
    """
    Bollinger Bands indicator that can be plotted on the main chart
    Returns: top, middle, bottom bands
    """
    lines = ('top', 'middle', 'bot')
    params = (
        ('period', 20),
        ('devfactor', 2.0),
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Bollinger Bands',
    )

    plotlines = dict(
        top=dict(color='gray', alpha=0.7, linestyle='--'),
        middle=dict(color='blue', alpha=0.5),
        bot=dict(color='gray', alpha=0.7, linestyle='--'),
    )

    def __init__(self):
        self.lines.middle = btind.SimpleMovingAverage(
            self.data.close,
            period=self.p.period
        )

        std = btind.StandardDeviation(
            self.data.close,
            period=self.p.period
        )

        self.lines.top = self.lines.middle + (std * self.p.devfactor)
        self.lines.bot = self.lines.middle - (std * self.p.devfactor)


class KeltnerChannels(bt.Indicator):
    """
    Keltner Channels indicator that can be plotted on the main chart
    Returns: upper, middle, lower channels
    """
    lines = ('upper', 'middle', 'lower')
    params = (
        ('period', 20),
        ('atr_period', 10),
        ('mult', 1.5),
        ('use_ema', True),  # Use EMA for middle line (True) or SMA (False)
    )

    plotinfo = dict(
        plot=True,
        subplot=False,  # Plot on main chart
        plotname='Keltner Channels',
    )

    plotlines = dict(
        upper=dict(color='orange', alpha=0.7, linestyle='--'),
        middle=dict(color='green', alpha=0.5),
        lower=dict(color='orange', alpha=0.7, linestyle='--'),
    )

    def __init__(self):
        # Middle line (EMA or SMA)
        if self.p.use_ema:
            self.lines.middle = btind.ExponentialMovingAverage(
                self.data.close,
                period=self.p.period
            )
        else:
            self.lines.middle = btind.SimpleMovingAverage(
                self.data.close,
                period=self.p.period
            )

        # ATR for bands
        self.atr = btind.AverageTrueRange(
            self.data,
            period=self.p.atr_period
        )

        # Upper and lower bands
        self.lines.upper = self.lines.middle + (self.atr * self.p.mult)
        self.lines.lower = self.lines.middle - (self.atr * self.p.mult)


class TTMSqueeze(bt.Indicator):
    """
    TTM Squeeze Indicator
    Identifies periods of low volatility (squeeze) followed by potential breakouts

    Based on John Carter's TTM Squeeze concept:
    - When Bollinger Bands are inside Keltner Channels = Squeeze
    - Histogram shows momentum
    - Dots indicate potential breakout direction

    Plots as a subplot with histogram and squeeze dots
    """
    lines = ('squeeze', 'histogram', 'momentum', 'squeeze_dots')

    params = (
        ('bb_period', 20),        # Bollinger Bands period
        ('bb_dev', 2.0),          # Bollinger Bands standard deviation
        ('kc_period', 20),        # Keltner Channel period
        ('kc_atr_period', 10),    # ATR period for Keltner Channel
        ('kc_mult', 1.5),         # Keltner Channel multiplier
        ('momentum_period', 12),  # Momentum period
        ('smooth_period', 6),     # Smoothing period for histogram
        ('squeeze_color', 'red'), # Color for squeeze dots
        ('hist_up_color', 'lime'),# Color for positive histogram
        ('hist_down_color', 'red'),# Color for negative histogram
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='TTM Squeeze',
        plotlinelabels=True,
        plotymargin=0.1,
        plothlines=[-10, 0, 10],  # Reference lines
    )

    plotlines = dict(
        squeeze=dict(
            _name='Squeeze',
            color='gray',
            linewidth=0,
            marker='o',
            markersize=4,
            fillstyle='full',
            _plotskip=False,
        ),
        histogram=dict(
            _name='Momentum',
            #color='auto',  # Will be colored dynamically
            color='blue',  # Will be colored dynamically
            alpha=0.7,
            _method='bar',  # Plot as histogram bars
            width=0.8,
        ),
        momentum=dict(
            _name='Momentum Line',
            color='blue',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,
        ),
        squeeze_dots=dict(
            _name='Squeeze Dots',
            color='red',
            linewidth=0,
            marker='o',
            markersize=6,
            fillstyle='full',
            _plotskip=False,
        ),
    )

    def __init__(self):
        # Calculate Bollinger Bands
        self.bb = btind.BollingerBands(
            self.data.close,
            period=self.p.bb_period,
            devfactor=self.p.bb_dev
        )

        # Calculate Average True Range for Keltner Channel
        self.atr = btind.AverageTrueRange(
            self.data,
            period=self.p.kc_atr_period
        )

        # Calculate Keltner Channel (EMA with ATR bands)
        self.ema = btind.ExponentialMovingAverage(
            self.data.close,
            period=self.p.kc_period
        )

        # Keltner Channel upper and lower bands
        self.kc_upper = self.ema + (self.atr * self.p.kc_mult)
        self.kc_lower = self.ema - (self.atr * self.p.kc_mult)

        # Calculate momentum (12-period ROC)
        self.roc = btind.RateOfChange(self.data.close, period=self.p.momentum_period)

        # Smooth the momentum (TTM uses 6-period EMA of ROC)
        self.momentum_smoothed = btind.ExponentialMovingAverage(
            self.roc,
            period=self.p.smooth_period
        )

        # Previous momentum for color determination
        self.prev_momentum = None

        # Track squeeze state
        self.in_squeeze = False
        self.squeeze_start = None

        # For histogram coloring
        self.hist_colors = []

        # Add minimum period
        max_period = max(self.p.bb_period, self.p.kc_period, self.p.momentum_period)
        self.addminperiod(max_period + 10)

    def _calculate_squeeze(self):
        """Check if Bollinger Bands are inside Keltner Channels"""
        if len(self) < max(self.p.bb_period, self.p.kc_period):
            return False, 0

        # Get current values
        bb_upper = self.bb.top[0]
        bb_lower = self.bb.bot[0]
        kc_upper = self.kc_upper[0]
        kc_lower = self.kc_lower[0]

        # Check if BB is inside KC
        bb_inside_kc = (bb_upper <= kc_upper and bb_lower >= kc_lower)

        # Calculate squeeze strength (how far inside)
        if bb_inside_kc:
            # Calculate percentage inside
            bb_width = bb_upper - bb_lower
            kc_width = kc_upper - kc_lower

            if kc_width > 0:
                squeeze_strength = 100 * (1 - (bb_width / kc_width))
                squeeze_strength = max(0, min(100, squeeze_strength))
            else:
                squeeze_strength = 100
        else:
            squeeze_strength = 0

        return bb_inside_kc, squeeze_strength

    def _calculate_histogram(self):
        """Calculate histogram value (momentum)"""
        if len(self) < self.p.momentum_period + self.p.smooth_period:
            return 0

        momentum = self.momentum_smoothed[0]

        if np.isnan(momentum):
            return 0

        return momentum

    def next(self):
        # Wait for enough data
        if len(self) < max(self.p.bb_period, self.p.kc_period, self.p.momentum_period):
            self.lines.squeeze[0] = float('nan')
            self.lines.histogram[0] = float('nan')
            self.lines.momentum[0] = float('nan')
            self.lines.squeeze_dots[0] = float('nan')
            return

        # Calculate squeeze
        in_squeeze, squeeze_strength = self._calculate_squeeze()

        # Update squeeze state
        if in_squeeze != self.in_squeeze:
            self.in_squeeze = in_squeeze
            if in_squeeze:
                self.squeeze_start = len(self)

        # Calculate histogram (momentum)
        hist_value = self._calculate_histogram()

        # Set line values
        if in_squeeze:
            # Show squeeze dots (scaled to -10 to make them visible below histogram)
            self.lines.squeeze_dots[0] = -10
            self.lines.squeeze[0] = float('nan')
        else:
            self.lines.squeeze_dots[0] = float('nan')
            # Show squeeze strength when not in squeeze
            self.lines.squeeze[0] = -squeeze_strength / 10 if squeeze_strength > 0 else float('nan')

        # Set histogram value
        self.lines.histogram[0] = hist_value

        # Set momentum line
        self.lines.momentum[0] = hist_value

        # Store current momentum for next bar's color determination
        self.prev_momentum = hist_value

        # Update histogram colors
        if not np.isnan(hist_value):
            if hist_value >= 0:
                self.hist_colors.append(self.p.hist_up_color)
            else:
                self.hist_colors.append(self.p.hist_down_color)

            # Keep reasonable buffer size
            if len(self.hist_colors) > 100:
                self.hist_colors.pop(0)

    def get_squeeze_status(self):
        """Get current squeeze status"""
        in_squeeze, squeeze_strength = self._calculate_squeeze()

        return {
            'in_squeeze': in_squeeze,
            'squeeze_strength': squeeze_strength,
            'momentum': self.lines.histogram[0],
            'bb_width': self.bb.top[0] - self.bb.bot[0] if len(self.bb.top) > 0 else 0,
            'kc_width': self.kc_upper[0] - self.kc_lower[0] if len(self.kc_upper) > 0 else 0,
            'squeeze_duration': len(self) - self.squeeze_start if self.in_squeeze and self.squeeze_start else 0,
        }


# SIMPLIFIED TTM SQUEEZE - EASIER TO USE
class SimpleTTMSqueeze(bt.Indicator):
    """
    Simplified TTM Squeeze indicator
    Shows squeeze dots and momentum histogram
    """
    lines = ('histogram', 'squeeze_dots')

    params = (
        ('bb_period', 20),
        ('bb_dev', 2.0),
        ('kc_period', 20),
        ('kc_mult', 1.5),
        ('momentum_period', 12),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Simple TTM Squeeze',
    )

    plotlines = dict(
        histogram=dict(
            _method='bar',
            color='blue',
            alpha=0.7,
            width=0.8,
        ),
        squeeze_dots=dict(
            _method='bar',
            color='red',
            alpha=0.8,
            width=1.0,
        ),
    )

    def __init__(self):
        # Bollinger Bands
        self.bb = btind.BollingerBands(
            self.data.close,
            period=self.p.bb_period,
            devfactor=self.p.bb_dev
        )

        # Keltner Channel (simplified - using SMA instead of EMA)
        self.sma = btind.SimpleMovingAverage(
            self.data.close,
            period=self.p.kc_period
        )

        # True Range for Keltner Channel
        self.tr = btind.TrueRange(self.data)
        self.atr = btind.SimpleMovingAverage(
            self.tr,
            period=self.p.kc_period
        )

        # Keltner Channel bands
        self.kc_upper = self.sma + (self.atr * self.p.kc_mult)
        self.kc_lower = self.sma - (self.atr * self.p.kc_mult)

        # Momentum
        self.roc = btind.RateOfChange(
            self.data.close,
            period=self.p.momentum_period
        )

        # Track squeeze state
        self.in_squeeze = False

        # Add minimum period
        self.addminperiod(max(self.p.bb_period, self.p.kc_period, self.p.momentum_period))

    def _check_squeeze(self):
        """Check if in squeeze"""
        if len(self) < max(self.p.bb_period, self.p.kc_period):
            return False

        bb_upper = self.bb.top[0]
        bb_lower = self.bb.bot[0]
        kc_upper = self.kc_upper[0]
        kc_lower = self.kc_lower[0]

        return bb_upper <= kc_upper and bb_lower >= kc_lower

    def next(self):
        # Wait for enough data
        if len(self) < max(self.p.bb_period, self.p.kc_period):
            self.lines.histogram[0] = float('nan')
            self.lines.squeeze_dots[0] = float('nan')
            return

        # Check squeeze
        in_squeeze = self._check_squeeze()

        # Update squeeze state
        if in_squeeze != self.in_squeeze:
            self.in_squeeze = in_squeeze

        # Set histogram (momentum)
        momentum = self.roc[0]
        if np.isnan(momentum):
            self.lines.histogram[0] = 0
        else:
            self.lines.histogram[0] = momentum

        # Set squeeze dots
        if in_squeeze:
            # Show squeeze dots at fixed position
            self.lines.squeeze_dots[0] = 0  # At zero line
        else:
            self.lines.squeeze_dots[0] = float('nan')


# REFACTORED: TTM SQUEEZE WITH COLORED HISTOGRAM USING EXTERNAL BAND INDICATORS
class ColoredTTMSqueeze(bt.Indicator):
    """
    TTM Squeeze with colored histogram based on momentum direction
    Now accepts external Bollinger Bands and Keltner Channels indicators as input
    """
    lines = ('histogram', 'squeeze')

    params = (
        ('momentum_period', 12),
        ('smooth_period', 6),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Col TTM Squeeze',
    )

    plotlines = dict(
        histogram=dict(
            color='blue',
            _method='bar',
            alpha=0.7,
            width=0.8,
        ),
        squeeze=dict(
            color='red',
            linewidth=0,
            marker='o',
            markersize=6,
            fillstyle='full',
        ),
    )

    def __init__(self, *args, **kwargs):
        """
        Initialize with data and optional external indicators

        Args:
            data: Price data (positional or keyword)
            bb_indicator: External BollingerBands instance (optional)
            kc_indicator: External KeltnerChannels instance (optional)
            momentum_period: Period for momentum calculation (optional)
            smooth_period: Smoothing period for momentum (optional)
        """
        # Extract band indicators from kwargs before passing to super
        self.bb_indicator = kwargs.pop('bb_indicator', None)
        self.kc_indicator = kwargs.pop('kc_indicator', None)

        # Call parent constructor
        super(ColoredTTMSqueeze, self).__init__(*args, **kwargs)

    def __initialize_indicators(self):
        """Initialize indicators after parent __init__ is called"""
        # Use external indicators if provided, otherwise create internal ones
        if self.bb_indicator is not None:
            self.bb = self.bb_indicator
        else:
            # Fallback to internal calculation with default params
            self.bb = btind.BollingerBands(
                self.data.close,
                period=20,
                devfactor=2.0
            )

        if self.kc_indicator is not None:
            self.kc = self.kc_indicator
        else:
            # Fallback to internal calculation with default params
            self.sma = btind.SimpleMovingAverage(
                self.data.close,
                period=20
            )
            self.atr = btind.AverageTrueRange(
                self.data,
                period=20
            )
            self.kc_upper = self.sma + (self.atr * 1.5)
            self.kc_lower = self.sma - (self.atr * 1.5)
            self.kc = type('KeltnerWrapper', (), {
                'upper': self.kc_upper,
                'lower': self.kc_lower,
                'middle': self.sma
            })()

        # Momentum with smoothing
        self.roc = btind.RateOfChange(
            self.data.close,
            period=self.p.momentum_period
        )
        self.momentum = btind.ExponentialMovingAverage(
            self.roc,
            period=self.p.smooth_period
        )

        # Previous momentum for color tracking
        self.prev_momentum = 0

        # Squeeze state
        self.squeeze_active = False

        # Add minimum period
        self.addminperiod(self.p.momentum_period + self.p.smooth_period)

    def _in_squeeze(self):
        """Check if currently in squeeze using the band indicators"""
        # Check if we have enough data
        if hasattr(self.bb, 'top'):
            bb_top = self.bb.top[0]
            bb_bot = self.bb.bot[0]
        else:
            # Using external BollingerBands
            bb_top = self.bb.lines.top[0]
            bb_bot = self.bb.lines.bot[0]

        if hasattr(self.kc, 'upper'):
            kc_top = self.kc.upper[0]
            kc_bot = self.kc.lower[0]
        else:
            # Using external KeltnerChannels
            kc_top = self.kc.lines.upper[0]
            kc_bot = self.kc.lines.lower[0]

        # Check for NaN values
        if (np.isnan(bb_top) or np.isnan(bb_bot) or
            np.isnan(kc_top) or np.isnan(kc_bot)):
            return False

        return bb_top <= kc_top and bb_bot >= kc_bot

    def nextstart(self):
        """Called only once when indicator starts"""
        self.__initialize_indicators()
        self.next()

    def next(self):
        # Wait for enough data for momentum calculation
        if len(self) < self.p.momentum_period + self.p.smooth_period:
            self.lines.histogram[0] = float('nan')
            self.lines.squeeze[0] = float('nan')
            return

        # Check squeeze
        in_squeeze = self._in_squeeze()

        # Update squeeze state
        self.squeeze_active = in_squeeze

        # Get momentum
        current_momentum = self.momentum[0]
        if np.isnan(current_momentum):
            current_momentum = 0

        # Set histogram value
        self.lines.histogram[0] = current_momentum

        # Set squeeze dots (show at fixed level when in squeeze)
        if in_squeeze:
            # Position squeeze dots at a fixed level
            self.lines.squeeze[0] = 0
        else:
            self.lines.squeeze[0] = float('nan')

        # Store current momentum for next bar
        self.prev_momentum = current_momentum

        # Color histogram based on momentum direction
        if current_momentum > 0:
            self.plotlines.histogram.color = 'lime'
        elif current_momentum < 0:
            self.plotlines.histogram.color = 'red'
        else:
            self.plotlines.histogram.color = 'blue'

    def get_squeeze_info(self):
        """Get current squeeze information"""
        in_squeeze = self._in_squeeze()

        if hasattr(self.bb, 'top'):
            bb_width = self.bb.top[0] - self.bb.bot[0]
        else:
            bb_width = self.bb.lines.top[0] - self.bb.lines.bot[0]

        if hasattr(self.kc, 'upper'):
            kc_width = self.kc.upper[0] - self.kc.lower[0]
        else:
            kc_width = self.kc.lines.upper[0] - self.kc.lines.lower[0]

        return {
            'in_squeeze': in_squeeze,
            'momentum': self.lines.histogram[0],
            'bb_width': bb_width,
            'kc_width': kc_width,
        }


# TTM SQUEEZE PRO - WITH MULTIPLE TIME FRAMES
class TTMSqueezePro(bt.Indicator):
    """
    Advanced TTM Squeeze with multiple time frame analysis
    """
    lines = ('histogram', 'squeeze', 'momentum_trend', 'squeeze_strength')

    params = (
        ('bb_period', 20),
        ('bb_dev', 2.0),
        ('kc_period', 20),
        ('kc_mult', 1.5),
        ('fast_period', 12),
        ('slow_period', 26),
        ('signal_period', 9),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='TTM Squeeze Pro',
        plotlinelabels=True,
    )

    plotlines = dict(
        histogram=dict(
            _method='bar',
            alpha=0.6,
            width=0.8,
        ),
        squeeze=dict(
            color='red',
            linewidth=0,
            marker='o',
            markersize=8,
            fillstyle='full',
        ),
        momentum_trend=dict(
            color='blue',
            linewidth=1,
            alpha=0.5,
        ),
        squeeze_strength=dict(
            color='orange',
            linewidth=1,
            linestyle='--',
            alpha=0.7,
        ),
    )

    def __init__(self):
        # Bollinger Bands
        self.bb = btind.BollingerBands(
            self.data.close,
            period=self.p.bb_period,
            devfactor=self.p.bb_dev
        )

        # Keltner Channel
        self.ema = btind.ExponentialMovingAverage(
            self.data.close,
            period=self.p.kc_period
        )
        self.atr = btind.AverageTrueRange(
            self.data,
            period=self.p.kc_period
        )

        self.kc_upper = self.ema + (self.atr * self.p.kc_mult)
        self.kc_lower = self.ema - (self.atr * self.p.kc_mult)

        # MACD for momentum
        self.macd = btind.MACD(
            self.data.close,
            period_me1=self.p.fast_period,
            period_me2=self.p.slow_period,
            period_signal=self.p.signal_period
        )

        # Track squeeze history
        self.squeeze_history = []

        self.addminperiod(max(self.p.bb_period, self.p.kc_period, self.p.slow_period))

    def _calculate_squeeze_metrics(self):
        """Calculate squeeze metrics"""
        if len(self) < max(self.p.bb_period, self.p.kc_period):
            return False, 0

        bb_top = self.bb.top[0]
        bb_bot = self.bb.bot[0]
        kc_top = self.kc_upper[0]
        kc_bot = self.kc_lower[0]

        in_squeeze = bb_top <= kc_top and bb_bot >= kc_bot

        # Calculate squeeze strength
        if in_squeeze:
            bb_width = bb_top - bb_bot
            kc_width = kc_top - kc_bot
            if kc_width > 0:
                strength = 100 * (1 - (bb_width / kc_width))
            else:
                strength = 100
        else:
            strength = 0

        return in_squeeze, strength

    def next(self):
        # Wait for enough data
        if len(self) < max(self.p.bb_period, self.p.kc_period):
            self.lines.histogram[0] = float('nan')
            self.lines.squeeze[0] = float('nan')
            self.lines.momentum_trend[0] = float('nan')
            self.lines.squeeze_strength[0] = float('nan')
            return

        # Calculate squeeze
        in_squeeze, squeeze_strength = self._calculate_squeeze_metrics()

        # Store squeeze history
        self.squeeze_history.append(in_squeeze)
        if len(self.squeeze_history) > 100:
            self.squeeze_history.pop(0)

        # Set histogram (MACD histogram)
        self.lines.histogram[0] = self.macd.macd[0] - self.macd.signal[0]

        # Set squeeze dots
        if in_squeeze:
            self.lines.squeeze[0] = 0
        else:
            self.lines.squeeze[0] = float('nan')

        # Set momentum trend line (MACD line)
        self.lines.momentum_trend[0] = self.macd.macd[0]

        # Set squeeze strength (scaled)
        self.lines.squeeze_strength[0] = squeeze_strength / 10  # Scale down for display


class TTMSqueezeProBeardy(bt.Indicator):
    """
    TTM Squeeze Pro indicator matching TradingView's TTM_Squeeze_Pro by Beardy_Fred
    Features:
    - Squeeze detection (BB inside KC)
    - Momentum histogram (12-ROC smoothed with 6-EMA)
    - Squeeze dots colored based on momentum direction
    - Advanced squeeze state tracking

    TradingView Parameters (from Beardy_Fred):
    - BB Length: 20, BB StdDev: 2.0
    - KC Length: 20, KC Multiplier: 1.5
    - ROC Length: 12, ROC Smooth: 6
    - Signal Period: 9
    """

    lines = ('histogram', 'squeeze_dots', 'momentum_line', 'signal_line', 'squeeze_hist')

    params = (
        ('bb_length', 20),          # Bollinger Bands length
        ('bb_stddev', 2.0),         # Bollinger Bands standard deviation
        ('kc_length', 20),          # Keltner Channel length
        ('kc_mult', 1.5),           # Keltner Channel multiplier
        ('roc_length', 12),         # Rate of Change length
        ('roc_smooth', 6),          # ROC smoothing period
        ('signal_period', 9),       # Signal line period
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='TTM Squeeze Pro',
        plotymargin=0.15,
        plothlines=[0],
    )

    plotlines = dict(
        histogram=dict(
            _method='bar',
            width=0.8,
            alpha=0.7,
        ),
        squeeze_dots=dict(
            linewidth=0,
            marker='o',
            markersize=6,
            fillstyle='full',
        ),
        momentum_line=dict(
            color='blue',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,  # Hidden by default
        ),
        signal_line=dict(
            color='orange',
            linewidth=1,
            alpha=0.5,
            _plotskip=True,  # Hidden by default
        ),
        squeeze_hist=dict(
            _method='bar',
            width=0.4,
            alpha=0.3,
            color='gray',
            _plotskip=True,  # Hidden by default
        ),
    )

    def _plotinit(self):
        """Initialize plot with proper colors"""
        # Color the histogram based on momentum direction
        self.plotlines.histogram.color = 'auto'  # Will be set dynamically
        self.plotlines.squeeze_dots.color = 'auto'  # Will be set dynamically

    def __init__(self):
        # Bollinger Bands
        self.bb = btind.BollingerBands(
            self.data.close,
            period=self.p.bb_length,
            devfactor=self.p.bb_stddev
        )

        # Keltner Channel (using EMA for middle line)
        self.kc_ema = btind.ExponentialMovingAverage(
            self.data.close,
            period=self.p.kc_length
        )

        # True Range and ATR for Keltner Channel
        self.tr = btind.TrueRange(self.data)
        self.atr = btind.SimpleMovingAverage(
            self.tr,
            period=self.p.kc_length
        )

        # Keltner Channel bands
        self.kc_upper = self.kc_ema + (self.atr * self.p.kc_mult)
        self.kc_lower = self.kc_ema - (self.atr * self.p.kc_mult)

        # Momentum (12-period ROC)
        self.roc = btind.RateOfChange(
            self.data.close,
            period=self.p.roc_length
        )

        # Smoothed momentum (6-period EMA of ROC)
        self.momentum = btind.ExponentialMovingAverage(
            self.roc,
            period=self.p.roc_smooth
        )

        # Signal line (9-period EMA of momentum)
        self.signal = btind.ExponentialMovingAverage(
            self.momentum,
            period=self.p.signal_period
        )

        # Calculate histogram (difference between momentum and signal)
        # This creates the MACD-like histogram
        self.hist_raw = self.momentum - self.signal

        # Squeeze state tracking
        self.squeeze_active = False
        self.squeeze_count = 0
        self.prev_momentum = 0
        self.prev_squeeze = False

        # For color tracking
        self.prev_hist = 0

        # Add minimum period
        max_period = max(self.p.bb_length, self.p.kc_length, self.p.roc_length)
        self.addminperiod(max_period + self.p.roc_smooth)

    def _in_squeeze(self):
        """Check if Bollinger Bands are inside Keltner Channels"""
        if len(self) < max(self.p.bb_length, self.p.kc_length):
            return False, 0

        bb_top = self.bb.top[0]
        bb_bot = self.bb.bot[0]
        kc_top = self.kc_upper[0]
        kc_bot = self.kc_lower[0]

        # Check if BB is inside KC
        in_squeeze = bb_top <= kc_top and bb_bot >= kc_bot

        # Calculate squeeze strength
        if in_squeeze and bb_top > bb_bot and kc_top > kc_bot:
            bb_width = bb_top - bb_bot
            kc_width = kc_top - kc_bot
            squeeze_strength = 100 * (1 - (bb_width / kc_width))
            squeeze_strength = max(0, min(100, squeeze_strength))
        else:
            squeeze_strength = 0

        return in_squeeze, squeeze_strength

    def next(self):
        # Wait for enough data
        if len(self) < max(self.p.bb_length, self.p.kc_length, self.p.roc_length):
            self.lines.histogram[0] = float('nan')
            self.lines.squeeze_dots[0] = float('nan')
            self.lines.momentum_line[0] = float('nan')
            self.lines.signal_line[0] = float('nan')
            self.lines.squeeze_hist[0] = float('nan')
            return

        # Calculate squeeze
        in_squeeze, squeeze_strength = self._in_squeeze()

        # Update squeeze state and count
        if in_squeeze and not self.prev_squeeze:
            self.squeeze_count = 1
        elif in_squeeze and self.prev_squeeze:
            self.squeeze_count += 1
        elif not in_squeeze:
            self.squeeze_count = 0

        self.prev_squeeze = in_squeeze

        # Get momentum values
        hist_value = self.hist_raw[0]
        momentum_value = self.momentum[0] if len(self.momentum) > 0 else 0
        signal_value = self.signal[0] if len(self.signal) > 0 else 0

        # Handle NaN values
        if np.isnan(hist_value):
            hist_value = 0
        if np.isnan(momentum_value):
            momentum_value = 0
        if np.isnan(signal_value):
            signal_value = 0

        # Set histogram value (MACD-like histogram)
        self.lines.histogram[0] = hist_value

        # Set momentum and signal lines
        self.lines.momentum_line[0] = momentum_value
        self.lines.signal_line[0] = signal_value

        # Set squeeze histogram (shows squeeze strength)
        if in_squeeze:
            self.lines.squeeze_hist[0] = -squeeze_strength / 20  # Scale for display
        else:
            self.lines.squeeze_hist[0] = float('nan')

        # Set squeeze dots (colored based on momentum)
        if in_squeeze:
            # Color coding for squeeze dots (matching TradingView):
            # Lime/Green: Momentum turning up (histogram > 0 and increasing)
            # Red: Momentum turning down (histogram < 0 and decreasing)
            # Yellow/White: Neutral/transition

            current_hist = hist_value
            hist_increasing = current_hist > self.prev_hist

            if current_hist > 0 and hist_increasing:
                # Green dot - bullish momentum
                self.lines.squeeze_dots[0] = 0
                self.plotlines.squeeze_dots.color = 'lime'
            elif current_hist < 0 and not hist_increasing:
                # Red dot - bearish momentum
                self.lines.squeeze_dots[0] = 0
                self.plotlines.squeeze_dots.color = 'red'
            else:
                # Yellow/white dot - neutral
                self.lines.squeeze_dots[0] = 0
                self.plotlines.squeeze_dots.color = 'yellow'
        else:
            self.lines.squeeze_dots[0] = float('nan')

        # Color the histogram based on momentum
        if hist_value > 0:
            self.plotlines.histogram.color = 'lime'
        else:
            self.plotlines.histogram.color = 'red'

        # Store previous values
        self.prev_hist = hist_value
        self.prev_momentum = momentum_value

    def get_squeeze_info(self):
        """Get current squeeze information"""
        in_squeeze, squeeze_strength = self._in_squeeze()

        hist_value = self.lines.histogram[0]
        momentum_value = self.lines.momentum_line[0]

        return {
            'in_squeeze': in_squeeze,
            'squeeze_strength': squeeze_strength,
            'squeeze_count': self.squeeze_count,
            'histogram': hist_value,
            'momentum': momentum_value,
            'signal': self.lines.signal_line[0],
            'bb_width': self.bb.top[0] - self.bb.bot[0] if len(self.bb.top) > 0 else 0,
            'kc_width': self.kc_upper[0] - self.kc_lower[0] if len(self.kc_upper) > 0 else 0,
            'momentum_trend': 'bullish' if hist_value > 0 else 'bearish' if hist_value < 0 else 'neutral',
        }


# USAGE EXAMPLES
"""
# In your strategy __init__ method:

# Option 1: Create band indicators for main chart
self.bb = BollingerBands(
    self.data0,
    period=20,
    devfactor=2.0,
)

self.kc = KeltnerChannels(
    self.data0,
    period=20,
    atr_period=10,
    mult=1.5,
    use_ema=True,
)

# Option 2: Use ColoredTTMSqueeze with external band indicators
self.squeeze = ColoredTTMSqueeze(
    self.data0,
    bb_indicator=self.bb,  # Pass the Bollinger Bands indicator
    kc_indicator=self.kc,  # Pass the Keltner Channels indicator
    momentum_period=12,
    smooth_period=6,
)

# Option 3: Full TTM Squeeze (original version)
self.ttm_squeeze = TTMSqueeze(
    self.data0,
    bb_period=20,
    bb_dev=2.0,
    kc_period=20,
    kc_atr_period=10,
    kc_mult=1.5,
    momentum_period=12,
    smooth_period=6,
)

# Option 4: Simple version (recommended)
self.squeeze = SimpleTTMSqueeze(
    self.data0,
    bb_period=20,
    bb_dev=2.0,
    kc_period=20,
    kc_mult=1.5,
    momentum_period=12,
)

# Option 5: TTM Squeeze Pro
self.squeeze_pro = TTMSqueezeProBeardy(
    self.data0,
    bb_length=20,
    bb_stddev=2.0,
    kc_length=20,
    kc_mult=1.5,
    roc_length=12,
    roc_smooth=6,
    signal_period=9,
)

# Access squeeze information:
squeeze_status = self.ttm_squeeze.get_squeeze_status()

# Trading logic based on squeeze:
if squeeze_status['in_squeeze']:
    print(f"In squeeze for {squeeze_status['squeeze_duration']} bars")

    # Watch for momentum turning positive for long breakout
    if squeeze_status['momentum'] > 0 and squeeze_status['momentum'] > squeeze_status['prev_momentum']:
        # Potential long breakout
        if not self.position:
            self.buy()

    # Watch for momentum turning negative for short breakout
    elif squeeze_status['momentum'] < 0 and squeeze_status['momentum'] < squeeze_status['prev_momentum']:
        # Potential short breakout
        if self.position:
            self.sell()

# The indicators will plot:
# - Bollinger Bands and Keltner Channels on main chart
# - TTM Squeeze histogram and dots on subplot
"""
