import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VolumeProfile(bt.Indicator):
    """
    Volume Profile Indicator with configurable reset frequency.
    Calculates volume-weighted price distribution for specified periods.
    """
    lines = ('poc', 'value_area_high', 'value_area_low')
    params = (
        ('value_area_percent', 0.70),  # Percentage of volume to include in value area
        ('num_bins', 20),  # Number of price bins for volume distribution
        ('reset_freq', 'weekly'),  # 'daily', 'weekly', 'monthly', 'hourly', or '4hourly'
    )

    plotinfo = dict(
        subplot=False,  # Plot on main chart
    )

    plotlines = dict(
        poc=dict(
            color='blue',
            linestyle='--',
            linewidth=1.5,
            _name='Point of Control',
        ),
        value_area_high=dict(
            color='green',
            linestyle='--',
            linewidth=1,
            _name='Value Area High',
        ),
        value_area_low=dict(
            color='red',
            linestyle='--',
            linewidth=1,
            _name='Value Area Low',
        ),
    )

    def __init__(self):
        # Initialize variables to track period data
        self.last_period = None
        self.current_period_prices = []  # List of (price, volume) tuples
        self._validate_reset_freq()

    def _validate_reset_freq(self):
        """Validate the reset frequency parameter"""
        valid_freqs = ['daily', 'weekly', 'monthly', 'hourly', '4hourly']
        if self.p.reset_freq not in valid_freqs:
            raise ValueError(f"reset_freq must be one of {valid_freqs}, got {self.p.reset_freq}")

    def _get_period_key(self, dt):
        """Get period identifier based on reset frequency"""
        if self.p.reset_freq == 'daily':
            return (dt.year, dt.month, dt.day)
        elif self.p.reset_freq == 'weekly':
            year, week, _ = dt.isocalendar()
            return (year, week)
        elif self.p.reset_freq == 'monthly':
            return (dt.year, dt.month)
        elif self.p.reset_freq == 'hourly':
            # Reset every hour
            return (dt.year, dt.month, dt.day, dt.hour)
        elif self.p.reset_freq == '4hourly':
            # Reset every 4 hours (0-3, 4-7, 8-11, 12-15, 16-19, 20-23)
            hour_block = dt.hour // 4
            return (dt.year, dt.month, dt.day, hour_block)
        else:
            # Default to weekly
            year, week, _ = dt.isocalendar()
            return (year, week)

    def _calculate_price_bin(self, price, min_price, max_price):
        """Calculate which bin a price falls into"""
        if max_price == min_price:
            return 0

        price_range = max_price - min_price
        bin_size = price_range / self.p.num_bins
        if bin_size == 0:
            return 0

        bin_index = int((price - min_price) / bin_size)
        # Ensure within bounds
        bin_index = max(0, min(bin_index, self.p.num_bins - 1))
        return bin_index

    def _calculate_profile(self):
        """Calculate volume profile from accumulated data"""
        if not self.current_period_prices:
            return None, None, None

        # Get min and max prices for the period
        prices_only = [p for p, _ in self.current_period_prices]
        if not prices_only:
            return None, None, None

        min_price = min(prices_only)
        max_price = max(prices_only)

        # Initialize bins
        bins = [0] * self.p.num_bins
        bin_prices = []

        # Calculate bin prices (center of each bin)
        price_range = max_price - min_price
        bin_size = price_range / self.p.num_bins if price_range > 0 else 0

        for i in range(self.p.num_bins):
            bin_price = min_price + (i + 0.5) * bin_size
            bin_prices.append(bin_price)

        # Accumulate volume into bins
        for price, volume in self.current_period_prices:
            bin_index = self._calculate_price_bin(price, min_price, max_price)
            bins[bin_index] += volume

        # Find Point of Control (POC) - bin with highest volume
        max_volume = max(bins)
        if max_volume == 0:
            return None, None, None

        poc_index = bins.index(max_volume)
        poc_price = bin_prices[poc_index]

        # Calculate Value Area (price range containing x% of volume)
        total_volume = sum(bins)
        target_volume = total_volume * self.p.value_area_percent

        # Sort bins by volume (descending)
        sorted_bins = sorted(enumerate(bins), key=lambda x: x[1], reverse=True)

        accumulated_volume = 0
        value_area_indices = []

        for idx, volume in sorted_bins:
            accumulated_volume += volume
            value_area_indices.append(idx)
            if accumulated_volume >= target_volume:
                break

        if value_area_indices:
            value_area_high_idx = max(value_area_indices)
            value_area_low_idx = min(value_area_indices)

            value_area_high = bin_prices[value_area_high_idx]
            value_area_low = bin_prices[value_area_low_idx]

            # Add some buffer
            value_area_high += bin_size * 0.5
            value_area_low -= bin_size * 0.5

            return poc_price, value_area_high, value_area_low

        return poc_price, None, None

    def next(self):
        # Get current datetime
        current_dt = self.data.datetime.datetime(0)
        current_period = self._get_period_key(current_dt)

        # Check if we've moved to a new period
        if self.last_period != current_period:
            # Calculate profile for previous period
            if self.last_period is not None:
                poc, vah, val = self._calculate_profile()

                # Store the calculated values for the entire period
                self.poc[0] = poc if poc is not None else float('nan')
                self.value_area_high[0] = vah if vah is not None else float('nan')
                self.value_area_low[0] = val if val is not None else float('nan')

            # Reset for new period
            self.current_period_prices = []
            self.last_period = current_period

            # For the first bar of the period, we don't have data yet
            # Set to NaN initially
            if self.lines.poc[0] == 0:  # First initialization
                self.poc[0] = float('nan')
                self.value_area_high[0] = float('nan')
                self.value_area_low[0] = float('nan')

        # Accumulate current bar data
        # Use typical price (HLC/3) for volume profile
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        current_volume = self.data.volume[0] if self.data.volume[0] > 0 else 0.000001

        # Store price and volume
        self.current_period_prices.append((typical_price, current_volume))

        # If we're not in the first bar of the period, maintain the previous values
        if len(self.current_period_prices) > 1:
            self.poc[0] = self.poc[-1]
            self.value_area_high[0] = self.value_area_high[-1]
            self.value_area_low[0] = self.value_area_low[-1]

    def get_reset_frequency_description(self):
        """Get a human-readable description of the reset frequency"""
        descriptions = {
            'hourly': 'Resets every hour',
            '4hourly': 'Resets every 4 hours (0-3, 4-7, 8-11, 12-15, 16-19, 20-23)',
            'daily': 'Resets at the start of each trading day',
            'weekly': 'Resets on Monday (or the first trading day of the week)',
            'monthly': 'Resets at the beginning of each month'
        }
        return descriptions.get(self.p.reset_freq, 'Unknown frequency')


class VolumeProfileCategorizer(bt.Indicator):
    """
    Indicator that categorizes VolumeProfile into different profile types.
    Uses a VolumeProfile indicator instance to analyze and categorize profiles.
    """
    lines = ('profile_type',)

    # Profile type constants - using single letters for display
    PROFILE_TYPES = {
        0: 'U',  # Unknown
        1: 'P',  # P-Profile: Normal profile with single high volume node
        2: 'B',  # B-Profile: Balanced/Neutral profile
        3: 'D',  # D-Profile: Double distribution profile
        4: 'T',  # Flat/Thin Profile
    }

    # Full names for legend/tooltips
    PROFILE_FULL_NAMES = {
        0: 'Unknown',
        1: 'P-Profile',
        2: 'B-Profile',
        3: 'D-Profile',
        4: 'Flat/Thin Profile'
    }

    params = (
        ('volume_profile', None),  # Reference to VolumeProfile indicator
        ('volume_ratio_threshold', 0.4),  # Threshold for P vs B profile classification
        ('thin_profile_threshold', 0.3),  # Threshold for thin/flat profile (value area width relative to range)
        ('d_profile_threshold', 0.25),    # Threshold for D-profile detection
    )

    plotinfo = dict(
        subplot=True,  # Plot in separate subplot
        plotname='Profile Type',
        plotyticks=[0, 1, 2, 3, 4],  # Force y-axis ticks at integer values
    )

    plotlines = dict(
        profile_type=dict(
            _name='Profile Type',
            color='purple',
            linewidth=2,
            marker='o',
            markersize=4,
            fillstyle='full',
        ),
    )

    def __init__(self):
        # Store reference to volume profile indicator
        self.vp = self.p.volume_profile

        if self.vp is None:
            raise ValueError("VolumeProfileCategorizer requires a volume_profile parameter")

        # Initialize variables
        self.last_period = None
        self.current_profile_data = []

        # For D-profile detection
        self.volume_bins = []
        self.price_bins = []

        # Track profile type names for legend
        self.profile_legend = {
            0: 'U: Unknown',
            1: 'P: P-Profile (Normal)',
            2: 'B: B-Profile (Balanced)',
            3: 'D: D-Profile (Double)',
            4: 'T: Flat/Thin Profile'
        }

    def _get_period_key(self, dt):
        """Get period identifier from the volume profile"""
        return self.vp._get_period_key(dt)

    def _calculate_profile_stats(self):
        """Calculate statistics for profile categorization"""
        if not self.current_profile_data:
            return None

        # Extract price and volume data
        prices = [p for p, _ in self.current_profile_data]
        volumes = [v for _, v in self.current_profile_data]

        if not prices or not volumes:
            return None

        # Calculate basic statistics
        price_range = max(prices) - min(prices)
        total_volume = sum(volumes)
        avg_volume = np.mean(volumes) if volumes else 0
        std_volume = np.std(volumes) if len(volumes) > 1 else 0

        # Get current profile values
        poc = self.vp.poc[0]
        vah = self.vp.value_area_high[0]
        val = self.vp.value_area_low[0]

        if np.isnan(poc) or np.isnan(vah) or np.isnan(val):
            return None

        # Calculate profile characteristics
        value_area_width = vah - val
        value_area_width_ratio = value_area_width / price_range if price_range > 0 else 0

        # Calculate POC position within value area
        poc_position = (poc - val) / value_area_width if value_area_width > 0 else 0.5

        # Calculate volume concentration
        volume_above_poc = sum(v for p, v in self.current_profile_data if p > poc)
        volume_below_poc = sum(v for p, v in self.current_profile_data if p < poc)

        volume_concentration = abs(volume_above_poc - volume_below_poc) / total_volume if total_volume > 0 else 0

        # Calculate volume distribution skewness
        mean_price = np.average(prices, weights=volumes)
        weighted_var = np.average((np.array(prices) - mean_price)**2, weights=volumes)
        weighted_std = np.sqrt(weighted_var) if weighted_var > 0 else 0

        # Calculate skewness
        if weighted_std > 0:
            weighted_skew = np.average(((np.array(prices) - mean_price) / weighted_std)**3, weights=volumes)
        else:
            weighted_skew = 0

        return {
            'price_range': price_range,
            'total_volume': total_volume,
            'avg_volume': avg_volume,
            'volume_std': std_volume,
            'poc': poc,
            'vah': vah,
            'val': val,
            'value_area_width': value_area_width,
            'value_area_width_ratio': value_area_width_ratio,
            'poc_position': poc_position,
            'volume_concentration': volume_concentration,
            'volume_skewness': weighted_skew,
            'mean_price': mean_price,
            'weighted_std': weighted_std,
        }

    def _detect_d_profile(self, stats):
        """Detect if profile is a D-profile (double distribution)"""
        if not self.current_profile_data:
            return False

        # Create histogram of volume distribution
        num_bins = min(10, len(self.current_profile_data))
        prices = [p for p, _ in self.current_profile_data]

        if not prices:
            return False

        hist, bin_edges = np.histogram(prices, bins=num_bins,
                                      weights=[v for _, v in self.current_profile_data])

        # Find peaks in the histogram
        peaks = []
        for i in range(1, len(hist) - 1):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1]:
                peaks.append((i, hist[i]))

        # Sort peaks by volume
        peaks.sort(key=lambda x: x[1], reverse=True)

        # Check for significant secondary peak
        if len(peaks) >= 2:
            primary_peak = peaks[0][1]
            secondary_peak = peaks[1][1]

            # Check if secondary peak is significant (at least threshold of primary)
            if secondary_peak > primary_peak * self.p.d_profile_threshold:
                # Check if peaks are well separated
                peak_distance = abs(peaks[0][0] - peaks[1][0])
                min_peak_distance = num_bins // 3

                if peak_distance >= min_peak_distance:
                    return True

        # Alternative detection: Check for bimodal distribution using skewness/kurtosis
        if abs(stats['volume_skewness']) < 0.5 and stats['weighted_std'] > stats['price_range'] * 0.15:
            # Low skewness with decent standard deviation might indicate double distribution
            return True

        return False

    def _categorize_profile(self, stats):
        """Categorize the profile based on statistics"""
        if stats is None:
            return 0  # Unknown

        # 1. Check for flat/thin profile
        if (stats['value_area_width_ratio'] < self.p.thin_profile_threshold or
            stats['total_volume'] < stats['avg_volume'] * 0.5):
            return 4  # Flat/Thin Profile

        # 2. Check for D-profile
        if self._detect_d_profile(stats):
            return 3  # D-Profile

        # 3. Check for P-profile vs B-profile
        # P-profile has volume concentrated on one side
        if stats['volume_concentration'] > self.p.volume_ratio_threshold:
            return 1  # P-Profile

        # 4. Default to B-profile (balanced)
        return 2  # B-Profile

    def next(self):
        # Get current datetime
        current_dt = self.data.datetime.datetime(0)
        current_period = self._get_period_key(current_dt)

        # Check if we've moved to a new period
        if self.last_period != current_period:
            # Categorize previous period's profile
            if self.last_period is not None and self.current_profile_data:
                stats = self._calculate_profile_stats()
                profile_type = self._categorize_profile(stats)
                self.lines.profile_type[0] = profile_type

            # Reset for new period
            self.current_profile_data = []
            self.last_period = current_period

            # For the first bar of the period
            if self.lines.profile_type[0] == 0:
                self.lines.profile_type[0] = 0  # Unknown

        # Accumulate current bar data (same as volume profile)
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        current_volume = self.data.volume[0] if self.data.volume[0] > 0 else 0.000001

        # Store price and volume for categorization
        self.current_profile_data.append((typical_price, current_volume))

        # If we're not in the first bar of the period, maintain the previous value
        if len(self.current_profile_data) > 1:
            self.lines.profile_type[0] = self.lines.profile_type[-1]

    def _plotlabel(self):
        """Return labels for the legend in the main chart - SIMPLIFIED FIX"""
        # Return a simple list of one label instead of trying to format complex strings
        return ['Profile Categorizer']

    def get_profile_type_name(self, profile_type=None):
        """Get the name of the profile type"""
        if profile_type is None:
            profile_type = self.lines.profile_type[0]

        return self.PROFILE_TYPES.get(int(profile_type), 'U')

    def get_profile_full_name(self, profile_type=None):
        """Get the full name of the profile type"""
        if profile_type is None:
            profile_type = self.lines.profile_type[0]

        return self.PROFILE_FULL_NAMES.get(int(profile_type), 'Unknown')

    def get_profile_description(self):
        """Get a description of the current profile type"""
        profile_type = self.lines.profile_type[0]

        descriptions = {
            0: "Profile type not yet determined",
            1: "P-Profile: Normal profile with volume concentrated on one side, suggesting directional movement",
            2: "B-Profile: Balanced/Neutral profile with volume evenly distributed, suggesting consolidation",
            3: "D-Profile: Double distribution with two volume nodes, suggesting potential reversal or range expansion",
            4: "Flat/Thin Profile: Low volume or narrow range, suggesting indecision or low interest"
        }

        return descriptions.get(int(profile_type), "Unknown profile type")

    def get_profile_legend(self):
        """Get the profile legend mapping"""
        return self.profile_legend.copy()


class VolumeProfileMultiTimeframe(bt.Indicator):
    """
    Multi-timeframe Volume Profile Indicator that combines analysis from two different timeframes.
    Creates aligned profiles for stronger signals and convergence/divergence analysis.
    """
    lines = ('profile_type', 'mtf_alignment', 'convergence_score')

    # Multi-timeframe alignment states
    ALIGNMENT_TYPES = {
        0: 'No Data',
        1: 'Perfect Align',   # Both timeframes show same profile type
        2: 'Good Align',      # Profile types are compatible (e.g., P+P, B+B, D+D)
        3: 'Neutral',         # Mixed signals
        4: 'Conflict',        # Opposite signals (e.g., P vs D)
        5: 'Strong Conflict', # Strongly opposing signals
    }

    params = (
        ('data_fast', None),     # Faster timeframe data (e.g., 15-min)
        ('data_slow', None),     # Slower timeframe data (e.g., 1-hour)
        ('reset_freq_fast', 'hourly'),  # Reset frequency for fast timeframe
        ('reset_freq_slow', 'daily'),   # Reset frequency for slow timeframe
        ('value_area_percent', 0.70),
        ('num_bins', 20),
        ('volume_ratio_threshold', 0.4),
        ('thin_profile_threshold', 0.3),
        ('d_profile_threshold', 0.25),
        ('alignment_threshold', 0.7),  # Threshold for strong alignment
    )

    plotinfo = dict(
        subplot=True,
        plotname='Multi-Timeframe Profile',
        plotyticks=[0, 1, 2, 3, 4, 5],  # 0-4 for profile type, 5 for alignment score
    )

    plotlines = dict(
        profile_type=dict(
            _name='Primary Profile Type',
            color='blue',
            linewidth=2,
            _plotskip=False,
        ),
        mtf_alignment=dict(
            _name='MTF Alignment',
            color='orange',
            linewidth=1.5,
            linestyle='--',
            _plotskip=False,
        ),
        convergence_score=dict(
            _name='Convergence Score',
            color='green',
            linewidth=1,
            linestyle=':',
            _plotskip=True,  # Hidden by default, can be enabled if needed
        ),
    )

    def __init__(self):
        # Validate inputs
        if self.p.data_fast is None or self.p.data_slow is None:
            raise ValueError("VolumeProfileMultiTimeframe requires both data_fast and data_slow parameters")

        # We need to track the current values from categorizers
        self.current_fast_profile = 0
        self.current_slow_profile = 0

        # Create volume profile indicators for both timeframes
        self.vp_fast = VolumeProfile(
            self.p.data_fast,
            value_area_percent=self.p.value_area_percent,
            num_bins=self.p.num_bins,
            reset_freq=self.p.reset_freq_fast
        )

        self.vp_slow = VolumeProfile(
            self.p.data_slow,
            value_area_percent=self.p.value_area_percent,
            num_bins=self.p.num_bins,
            reset_freq=self.p.reset_freq_slow
        )

        # Create categorizers for both timeframes
        self.categorizer_fast = VolumeProfileCategorizer(
            self.p.data_fast,
            volume_profile=self.vp_fast,
            volume_ratio_threshold=self.p.volume_ratio_threshold,
            thin_profile_threshold=self.p.thin_profile_threshold,
            d_profile_threshold=self.p.d_profile_threshold
        )

        self.categorizer_slow = VolumeProfileCategorizer(
            self.p.data_slow,
            volume_profile=self.vp_slow,
            volume_ratio_threshold=self.p.volume_ratio_threshold,
            thin_profile_threshold=self.p.thin_profile_threshold,
            d_profile_threshold=self.p.d_profile_threshold
        )

        # Initialize tracking variables
        self.last_fast_profile = 0
        self.last_slow_profile = 0
        self.last_alignment = 0

        # Alignment score history
        self.alignment_history = []
        self.max_history_length = 20

        # For tracking convergence
        self.convergence_trend = 0  # -1: diverging, 0: neutral, 1: converging

    def _calculate_alignment(self, fast_profile, slow_profile):
        """Calculate alignment between fast and slow timeframe profiles"""

        # Handle NaN or unknown profiles
        if np.isnan(fast_profile) or np.isnan(slow_profile) or fast_profile == 0 or slow_profile == 0:
            return 0, 0.0  # No data alignment

        # Calculate basic alignment
        if fast_profile == slow_profile:
            return 1, 1.0  # Perfect alignment

        # Profile compatibility matrix
        # 1: P-Profile, 2: B-Profile, 3: D-Profile, 4: Thin Profile
        compatibility = {
            (1, 1): (1, 1.0),    # P-P: Perfect
            (2, 2): (1, 1.0),    # B-B: Perfect
            (3, 3): (1, 1.0),    # D-D: Perfect
            (4, 4): (1, 1.0),    # T-T: Perfect

            (1, 2): (2, 0.7),    # P-B: Good (trend + consolidation)
            (2, 1): (2, 0.7),    # B-P: Good

            (1, 3): (4, 0.3),    # P-D: Conflict (trend vs reversal)
            (3, 1): (4, 0.3),    # D-P: Conflict

            (2, 3): (3, 0.5),    # B-D: Neutral
            (3, 2): (3, 0.5),    # D-B: Neutral

            (1, 4): (3, 0.4),    # P-T: Neutral
            (4, 1): (3, 0.4),    # T-P: Neutral

            (2, 4): (2, 0.6),    # B-T: Good
            (4, 2): (2, 0.6),    # T-B: Good

            (3, 4): (4, 0.3),    # D-T: Conflict
            (4, 3): (4, 0.3),    # T-D: Conflict
        }

        # Get alignment from compatibility matrix
        key = (int(fast_profile), int(slow_profile))
        if key in compatibility:
            alignment_type, score = compatibility[key]

            # Check for strong alignment based on threshold
            if score >= self.p.alignment_threshold:
                return alignment_type, score

            # Check for strong conflict
            if score <= 0.3:
                return 5, score  # Strong conflict

            return alignment_type, score

        return 3, 0.5  # Default neutral

    def _calculate_convergence(self, current_alignment, current_score):
        """Calculate convergence trend between timeframes"""

        # Add to history
        self.alignment_history.append(current_score)
        if len(self.alignment_history) > self.max_history_length:
            self.alignment_history.pop(0)

        # Calculate convergence if we have enough history
        if len(self.alignment_history) >= 3:
            # Simple moving average of alignment scores
            recent_avg = np.mean(self.alignment_history[-3:])
            older_avg = np.mean(self.alignment_history[-6:-3]) if len(self.alignment_history) >= 6 else recent_avg

            # Calculate convergence direction
            if recent_avg > older_avg + 0.1:
                self.convergence_trend = 1  # Converging
            elif recent_avg < older_avg - 0.1:
                self.convergence_trend = -1  # Diverging
            else:
                self.convergence_trend = 0  # Neutral
        else:
            self.convergence_trend = 0

        return self.convergence_trend

    def _get_combined_signal(self, fast_profile, slow_profile, alignment_type):
        """Generate combined trading signal based on multi-timeframe analysis"""

        # Primary profile type (weighted toward slower timeframe for stability)
        if alignment_type in [1, 2]:  # Good or perfect alignment
            # When aligned, use slower timeframe for stability
            primary_profile = slow_profile
        elif alignment_type in [4, 5]:  # Conflict or strong conflict
            # During conflict, use faster timeframe for responsiveness
            primary_profile = fast_profile
        else:  # Neutral
            # Default to slower timeframe
            primary_profile = slow_profile

        return primary_profile

    def next(self):
        # Get current profile types from both timeframes
        # Use try-except to handle cases where data might not be available yet
        try:
            fast_profile = self.categorizer_fast.profile_type[0]
            self.current_fast_profile = fast_profile
        except (IndexError, ValueError):
            fast_profile = self.current_fast_profile if hasattr(self, 'current_fast_profile') else 0

        try:
            slow_profile = self.categorizer_slow.profile_type[0]
            self.current_slow_profile = slow_profile
        except (IndexError, ValueError):
            slow_profile = self.current_slow_profile if hasattr(self, 'current_slow_profile') else 0

        # Store for next iteration
        self.last_fast_profile = fast_profile
        self.last_slow_profile = slow_profile

        # Calculate alignment between timeframes
        alignment_type, alignment_score = self._calculate_alignment(fast_profile, slow_profile)
        self.last_alignment = alignment_type

        # Calculate convergence trend
        convergence_trend = self._calculate_convergence(alignment_type, alignment_score)

        # Generate combined signal
        primary_profile = self._get_combined_signal(fast_profile, slow_profile, alignment_type)

        # Set output lines
        self.lines.profile_type[0] = primary_profile
        self.lines.mtf_alignment[0] = alignment_type
        self.lines.convergence_score[0] = alignment_score

        # If we're not in the first bar, maintain previous values
        if len(self.data) > 1:
            if np.isnan(primary_profile) or primary_profile == 0:
                self.lines.profile_type[0] = self.lines.profile_type[-1]
            if np.isnan(alignment_type) or alignment_type == 0:
                self.lines.mtf_alignment[0] = self.lines.mtf_alignment[-1]
            if np.isnan(alignment_score) or alignment_score == 0:
                self.lines.convergence_score[0] = self.lines.convergence_score[-1]

    def _plotlabel(self):
        """Return labels for the legend in the main chart - SIMPLIFIED FIX"""
        # Return a simple list of one label
        return ['MTF Volume Profile']

    def get_mtf_analysis(self):
        """Get comprehensive multi-timeframe analysis"""

        fast_profile = self.last_fast_profile
        slow_profile = self.last_slow_profile
        alignment_type = self.last_alignment

        # Get profile names
        fast_name = self.categorizer_fast.get_profile_type_name(fast_profile)
        slow_name = self.categorizer_slow.get_profile_type_name(slow_profile)
        alignment_name = self.ALIGNMENT_TYPES.get(alignment_type, 'Unknown')

        # Generate signal interpretation
        signal_interpretation = self._generate_signal_interpretation(
            fast_profile, slow_profile, alignment_type
        )

        return {
            'fast_timeframe': {
                'profile': fast_profile,
                'name': fast_name,
                'description': self.categorizer_fast.get_profile_description()
            },
            'slow_timeframe': {
                'profile': slow_profile,
                'name': slow_name,
                'description': self.categorizer_slow.get_profile_description()
            },
            'alignment': {
                'type': alignment_type,
                'name': alignment_name,
                'score': self.lines.convergence_score[0] if len(self.lines.convergence_score) > 0 else 0.0
            },
            'primary_signal': {
                'profile': self.lines.profile_type[0] if len(self.lines.profile_type) > 0 else 0,
                'name': self.categorizer_fast.get_profile_type_name(self.lines.profile_type[0] if len(self.lines.profile_type) > 0 else 0)
            },
            'convergence_trend': self.convergence_trend,
            'interpretation': signal_interpretation
        }

    def _generate_signal_interpretation(self, fast_profile, slow_profile, alignment_type):
        """Generate human-readable interpretation of the multi-timeframe signal"""

        interpretations = {
            0: "NO DATA: Insufficient data for analysis. Wait for profile formation.",
            1: "PERFECT ALIGNMENT: Strong signal - both timeframes confirm the same market structure. High probability setup.",
            2: "GOOD ALIGNMENT: Compatible signals - timeframes support each other. Good trading opportunity.",
            3: "NEUTRAL ALIGNMENT: Mixed signals - exercise caution. Wait for clearer confirmation.",
            4: "CONFLICT ALIGNMENT: Opposing signals - market indecision. Consider staying on sidelines.",
            5: "STRONG CONFLICT: Strongly opposing signals - high uncertainty. Avoid trading until resolution.",
        }

        base_interpretation = interpretations.get(alignment_type, "Unknown alignment state.")

        # Add convergence context
        if self.convergence_trend == 1:
            base_interpretation += " Convergence increasing - signals becoming more aligned."
        elif self.convergence_trend == -1:
            base_interpretation += " Divergence increasing - signals becoming less aligned."

        # Add specific profile combination insights
        profile_combinations = {
            (1, 1): " Bullish trend confirmed across timeframes. Look for long opportunities.",
            (2, 2): " Consolidation confirmed. Range-bound trading strategy recommended.",
            (3, 3): " Potential reversal pattern across timeframes. Prepare for breakout.",
            (4, 4): " Low volatility across timeframes. Await catalyst for direction.",
            (1, 2): " Fast trend within slow consolidation. Could be continuation or breakout.",
            (2, 1): " Fast consolidation within slow trend. Watch for trend continuation."
        }

        key = (int(fast_profile), int(slow_profile))
        if key in profile_combinations:
            base_interpretation += profile_combinations[key]

        return base_interpretation

    def get_trading_recommendation(self):
        """Get specific trading recommendation based on multi-timeframe analysis"""

        analysis = self.get_mtf_analysis()
        alignment_type = analysis['alignment']['type']
        primary_profile = analysis['primary_signal']['profile']
        convergence = analysis['convergence_trend']

        recommendations = {
            # Perfect alignment with various profiles
            (1, 1): "STRONG BUY - Perfect alignment with P-Profile across timeframes",
            (1, 2): "RANGE TRADE - Perfect alignment with B-Profile across timeframes",
            (1, 3): "WATCH FOR REVERSAL - Perfect alignment with D-Profile across timeframes",
            (1, 4): "STAY OUT - Perfect alignment with Thin Profile, low volatility",

            # Good alignment
            (2, 1): "CONSIDER BUY - Good alignment with primary P-Profile",
            (2, 2): "RANGE BOUND - Good alignment with primary B-Profile",
            (2, 3): "CAUTION - Good alignment but mixed signals",

            # Neutral
            (3, 1): "WAIT FOR CONFIRMATION - Neutral alignment with P-Profile",
            (3, 2): "WAIT FOR CONFIRMATION - Neutral alignment with B-Profile",

            # Conflict
            (4, 1): "AVOID TRADING - Conflict alignment, market indecisive",
            (5, 1): "DEFINITELY AVOID - Strong conflict, high risk",
        }

        key = (alignment_type, int(primary_profile))
        if key in recommendations:
            recommendation = recommendations[key]

            # Add convergence context
            if convergence == 1:
                recommendation += " (Signals converging)"
            elif convergence == -1:
                recommendation += " (Signals diverging)"

            return recommendation

        return "No specific recommendation - monitor for clearer signals"


class VolumeProfileBands(bt.Indicator):
    """
    Alternative implementation that creates visual bands for the value area
    """
    lines = ('poc', 'value_area_high', 'value_area_low')
    params = (
        ('value_area_percent', 0.70),
        ('num_bins', 20),
        ('reset_freq', 'weekly'),
    )

    plotinfo = dict(
        subplot=False,
        plotname='Volume Profile Bands',
    )

    plotlines = dict(
        poc=dict(
            color='blue',
            linestyle='--',
            linewidth=1.5,
        ),
        value_area_high=dict(
            color='green',
            linestyle='--',
            linewidth=1,
        ),
        value_area_low=dict(
            color='red',
            linestyle='--',
            linewidth=1,
        ),
    )

    def __init__(self):
        # Create the volume profile indicator
        self.vp = VolumeProfile(
            self.data,
            value_area_percent=self.p.value_area_percent,
            num_bins=self.p.num_bins,
            reset_freq=self.p.reset_freq
        )

        # Copy the lines from volume profile
        self.lines.poc = self.vp.lines.poc
        self.lines.value_area_high = self.vp.lines.value_area_high
        self.lines.value_area_low = self.vp.lines.value_area_low

