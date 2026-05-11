# ==================== PRICE DISTANCE FROM LINE INDICATOR ====================
import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class DistanceFromLine(bt.Indicator):
    """
    Calculates the distance of current price from a reference line (e.g., AnchoredVWAP)
    in various metrics: ATR units, percentage, and standard deviations.
    """
    lines = (
        'distance_atr',      # Distance in ATR units
        'distance_pct',      # Distance as percentage of reference line
        'distance_raw',      # Raw price difference
        'z_score',          # Distance in standard deviations from mean
        'percentile',       # Percentile rank of current distance
    )

    params = (
        ('reference_line', None),    # Reference line to compare against (e.g., AVWAP)
        ('price_line', 'close'),     # Which price line to use ('close', 'open', 'high', 'low', or custom)
        ('atr_period', 14),          # Period for ATR calculation
        ('stats_period', 20),        # Period for statistical calculations (mean, std, percentile)
        ('use_typical_price', False), # Use typical price (H+L+C)/3 instead of single price
    )

    plotinfo = dict(
        subplot=True,
        plotname="Distance Metrics"
    )

    plotlines = dict(
        distance_atr=dict(color='blue', _method='line'),
        distance_pct=dict(color='green', _method='line', _plotskip=False),
        z_score=dict(color='orange', _method='line', _plotskip=True),
        percentile=dict(color='purple', _method='line', _plotskip=True),
    )

    def __init__(self):
        # Validate that reference line is provided
        if self.p.reference_line is None:
            raise ValueError("reference_line parameter must be provided")

        # Determine which price line to use
        if isinstance(self.p.price_line, str):
            if self.p.price_line == 'close':
                self.price_data = self.data.close
            elif self.p.price_line == 'open':
                self.price_data = self.data.open
            elif self.p.price_line == 'high':
                self.price_data = self.data.high
            elif self.p.price_line == 'low':
                self.price_data = self.data.low
            else:
                raise ValueError(f"Unsupported price_line: {self.p.price_line}")
        else:
            # Assume it's a line object
            self.price_data = self.p.price_line

        # Calculate ATR for normalization
        self.atr = bt.indicators.AverageTrueRange(
            self.data,
            period=self.p.atr_period
        )

        # For statistical calculations
        self.distance_buffer = []  # Buffer for distance values

        # Add minperiod if needed
        self.addminperiod(max(self.p.atr_period, self.p.stats_period))

    def next(self):
        # Get current values
        current_price = self.price_data[0]
        reference_value = self.p.reference_line[0]
        current_atr = self.atr[0]

        # Calculate raw distance
        raw_distance = current_price - reference_value
        self.lines.distance_raw[0] = raw_distance

        # Calculate distance in ATR units (only if ATR > 0)
        if current_atr > 0:
            self.lines.distance_atr[0] = raw_distance / current_atr
        else:
            self.lines.distance_atr[0] = float('nan')

        # Calculate percentage distance (only if reference > 0)
        if reference_value > 0:
            self.lines.distance_pct[0] = (raw_distance / reference_value) * 100
        else:
            self.lines.distance_pct[0] = float('nan')

        # Update distance buffer for statistical calculations
        if not np.isnan(raw_distance):
            self.distance_buffer.append(raw_distance)
            if len(self.distance_buffer) > self.p.stats_period:
                self.distance_buffer.pop(0)

        # Calculate z-score and percentile if we have enough data
        if len(self.distance_buffer) >= 10:  # Minimum for meaningful stats
            distances_array = np.array(self.distance_buffer)

            # Z-score (how many standard deviations from mean)
            mean_dist = np.mean(distances_array)
            std_dist = np.std(distances_array)

            if std_dist > 0:
                self.lines.z_score[0] = (raw_distance - mean_dist) / std_dist
            else:
                self.lines.z_score[0] = 0

            # Percentile rank (0-100)
            if len(distances_array) > 1:
                percentile = (np.sum(distances_array <= raw_distance) /
                            len(distances_array)) * 100
                self.lines.percentile[0] = percentile
            else:
                self.lines.percentile[0] = 50  # Neutral if only one value
        else:
            self.lines.z_score[0] = 0
            self.lines.percentile[0] = 50

    def get_distance_summary(self):
        """
        Returns a dictionary with current distance metrics.
        Useful for logging or strategy logic.
        """
        return {
            'distance_atr': self.lines.distance_atr[0],
            'distance_pct': self.lines.distance_pct[0],
            'distance_raw': self.lines.distance_raw[0],
            'z_score': self.lines.z_score[0],
            'percentile': self.lines.percentile[0],
            'atr': self.atr[0],
            'price': self.price_data[0],
            'reference': self.p.reference_line[0],
        }


class DistanceFromLineWithBands(bt.Indicator):
    """
    Enhanced version with dynamic bands based on distance statistics.
    Creates bands at ±1, ±2 ATR (or other multiples) from the reference line.
    """
    lines = (
        'distance_atr',      # Distance in ATR units
        'upper_band_1atr',   # Reference + 1 ATR
        'lower_band_1atr',   # Reference - 1 ATR
        'upper_band_2atr',   # Reference + 2 ATR
        'lower_band_2atr',   # Reference - 2 ATR
        'band_width',        # Current band width in ATR units
    )

    params = (
        ('reference_line', None),
        ('price_line', 'close'),
        ('atr_period', 14),
        ('band_multipliers', (1.0, 2.0)),  # Multipliers for bands
        ('show_bands_on_main', True),      # Plot bands on main chart
    )

    plotinfo = dict(
        subplot=True,
        plotname="Distance Bands"
    )

    plotlines = dict(
        distance_atr=dict(_plotskip=True),
        band_width=dict(_plotskip=True),
        upper_band_1atr=dict(color='lightgray', linestyle='--'),
        lower_band_1atr=dict(color='lightgray', linestyle='--'),
        upper_band_2atr=dict(color='gray', linestyle='--'),
        lower_band_2atr=dict(color='gray', linestyle='--'),
    )

    def __init__(self):
        if self.p.reference_line is None:
            raise ValueError("reference_line parameter must be provided")

        # Set price data
        if self.p.price_line == 'close':
            self.price_data = self.data.close
        else:
            self.price_data = getattr(self.data, self.p.price_line, self.data.close)

        # Calculate ATR
        self.atr = bt.indicators.AverageTrueRange(
            self.data,
            period=self.p.atr_period
        )

        # Configure plot based on show_bands_on_main
        if self.p.show_bands_on_main:
            self.plotinfo.plot = False  # Don't create separate subplot
            self.plotinfo.subplot = False

            # For main chart plotting, we need to set plotmaster to the main data
            self.plotinfo.plotmaster = self.data

            # Make sure band lines are plotted
            self.plotlines.upper_band_1atr._plotskip = False
            self.plotlines.lower_band_1atr._plotskip = False
            self.plotlines.upper_band_2atr._plotskip = False
            self.plotlines.lower_band_2atr._plotskip = False
        else:
            # Show in separate subplot
            self.plotinfo.subplot = True
            self.plotinfo.plot = True

        # Add minperiod for ATR
        self.addminperiod(self.p.atr_period)

    def next(self):
        # Get current values
        reference_value = self.p.reference_line[0]
        current_atr = self.atr[0]

        # Calculate distance in ATR units
        current_price = self.price_data[0]
        if current_atr > 0:
            self.lines.distance_atr[0] = (current_price - reference_value) / current_atr
        else:
            self.lines.distance_atr[0] = float('nan')

        # Calculate bands
        if current_atr > 0:
            # Band 1
            self.lines.upper_band_1atr[0] = (
                reference_value + (self.p.band_multipliers[0] * current_atr)
            )
            self.lines.lower_band_1atr[0] = (
                reference_value - (self.p.band_multipliers[0] * current_atr)
            )

            # Band 2 (if specified)
            if len(self.p.band_multipliers) > 1:
                self.lines.upper_band_2atr[0] = (
                    reference_value + (self.p.band_multipliers[1] * current_atr)
                )
                self.lines.lower_band_2atr[0] = (
                    reference_value - (self.p.band_multipliers[1] * current_atr)
                )

            # Band width (total width of ±1 ATR bands in price units)
            self.lines.band_width[0] = 2 * self.p.band_multipliers[0] * current_atr


class DistanceFromLineWithBandsSimple(bt.Indicator):
    """
    Simple version that only calculates bands and plots them on the main chart.
    """
    lines = (
        'upper_band_1atr',   # Reference + 1 ATR
        'lower_band_1atr',   # Reference - 1 ATR
        'upper_band_2atr',   # Reference + 2 ATR
        'lower_band_2atr',   # Reference - 2 ATR
        'upper_band_3atr',   # Reference + 3 ATR
        'lower_band_3atr',   # Reference - 3 ATR
    )

    params = (
        ('reference_line', None),
        ('atr_period', 14),
        ('band_multipliers', (1.0, 2.0, 3.0)),
        #('plot_line', (1, 2, 3)),
    )

    plotinfo = dict(
        plot=True,  # Plot on main chart
        subplot=False,
    )

    plotlines = dict(
        upper_band_1atr=dict(
            color='cyan',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
        lower_band_1atr=dict(
            color='cyan',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
        upper_band_2atr=dict(
            color='yellow',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
        lower_band_2atr=dict(
            color='yellow',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
        upper_band_3atr=dict(
            color='darkgray',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
        lower_band_3atr=dict(
            color='darkgray',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _plotskip=False,
            _skipnan=True,
        ),
    )


    def __init__(self):
        if self.p.reference_line is None:
            raise ValueError("reference_line parameter must be provided")

        # Calculate ATR
        self.atr = bt.indicators.AverageTrueRange(
            self.data,
            period=self.p.atr_period
        )

        #import ipdb; ipdb.set_trace()
        # Configure line styles
#        for line_name in self.lines:
#            getattr(self.plotlines, line_name).color = 'lightgray'
#            getattr(self.plotlines, line_name).linestyle = '--'

#        self.plotlines.upper_band_1atr.color = 'lightgray'
#        self.plotlines.upper_band_1atr.linestyle = '--'
#        self.plotlines.lower_band_1atr.color = 'lightgray'
#        self.plotlines.lower_band_1atr.linestyle = '--'
#        self.plotlines.upper_band_2atr.color = 'gray'
#        self.plotlines.upper_band_2atr.linestyle = '--'
#        self.plotlines.lower_band_2atr.color = 'gray'
#        self.plotlines.lower_band_2atr.linestyle = '--'
#        self.plotlines.upper_band_3atr.color = 'yellow'
#        self.plotlines.upper_band_3atr.linestyle = '--'
#        self.plotlines.lower_band_3atr.color = 'yellow'
#        self.plotlines.lower_band_3atr.linestyle = '--'

        self.addminperiod(self.p.atr_period)

    def next(self):
        reference_value = self.p.reference_line[0]
        current_atr = self.atr[0]

        if current_atr > 0:
            # Band 1
            #import ipdb; ipdb.set_trace()
            band_multipliers = self.p.band_multipliers[0] if isinstance(self.p.band_multipliers, tuple) else self.p.band_multipliers
            self.lines.upper_band_1atr[0] = (
                reference_value + (band_multipliers * current_atr)
            )
            self.lines.lower_band_1atr[0] = (
                reference_value - (band_multipliers * current_atr)
            )

            # Band 2
            if isinstance(self.p.band_multipliers, tuple) and len(self.p.band_multipliers) > 1:
                self.lines.upper_band_2atr[0] = (
                    reference_value + (self.p.band_multipliers[1] * current_atr)
                )
                self.lines.lower_band_2atr[0] = (
                    reference_value - (self.p.band_multipliers[1] * current_atr)
                )

            # Band 3
            if isinstance(self.p.band_multipliers, tuple) and len(self.p.band_multipliers) > 2:
                self.lines.upper_band_3atr[0] = (
                    reference_value + (self.p.band_multipliers[2] * current_atr)
                )
                self.lines.lower_band_3atr[0] = (
                    reference_value - (self.p.band_multipliers[2] * current_atr)
                )

