import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VolumeProfileCategorizer(bt.Indicator):
    """
    Indicator that categorizes VolumeProfile into different profile types.
    Uses a VolumeProfile indicator instance to analyze and categorize profiles.
    """
    lines = ('profile_type', 'secondary_cluster')

    # Profile type constants - using single letters for display
    PROFILE_TYPES = {
        0: 'U',  # Unknown
        1: 'P',  # P-Profile: Normal profile with single high volume node
        2: 'B',  # B-Profile: Balanced/Neutral profile
        3: 'D',  # D-Profile: D-shaped distribution profile (POC near middle)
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
        ('d_profile_threshold', 0.15),    # NEW: Lower threshold for D-profile (closer to middle)
        ('poc_position_tolerance', 0.15),  # NEW: Tolerance for POC position in D-shaped distribution
        ('price_close_percentile', 0.5),   # NEW: 50% threshold for price close position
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
        secondary_cluster=dict(
            _name='Secondary Cluster',
            color='orange',
            linewidth=1,
            linestyle='--',
            marker='^',
            markersize=6,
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

        # NEW: Track period high, low, and close for P/B profile rules
        self.period_high = -float('inf')
        self.period_low = float('inf')
        self.period_close = None

        # For D-profile detection
        self.volume_bins = []
        self.price_bins = []

        # NEW: For secondary cluster detection
        self.secondary_cluster_detected = False
        self.secondary_cluster_price = None

        # Track profile type names for legend
        self.profile_legend = {
            0: 'U: Unknown',
            1: 'P: P-Profile (Normal)',
            2: 'B: B-Profile (Balanced)',
            3: 'D: D-Profile (D-shaped)',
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

        # NEW: Calculate price close position relative to period range
        if self.period_high != self.period_low and self.period_close is not None:
            price_close_position = (self.period_close - self.period_low) / (self.period_high - self.period_low)
        else:
            price_close_position = 0.5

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
            'price_close_position': price_close_position,  # NEW
            'period_high': self.period_high,  # NEW
            'period_low': self.period_low,    # NEW
        }

    def _detect_d_profile(self, stats):
        """Detect if profile is a D-profile (D-shaped distribution with POC near middle)"""
        if not self.current_profile_data:
            return False

        # NEW D-profile logic: D-shaped distribution with POC near middle
        # D-shaped means volume distribution is relatively symmetrical but with POC in middle

        # Check if POC is near middle of value area (within tolerance)
        poc_position = stats['poc_position']
        is_poc_near_middle = (
            abs(poc_position - 0.5) <= self.p.poc_position_tolerance
        )

        # Check for relatively balanced volume distribution (low concentration)
        is_volume_balanced = stats['volume_concentration'] <= self.p.volume_ratio_threshold

        # Check for moderate to high volume (not thin profile)
        is_not_thin = stats['value_area_width_ratio'] >= self.p.thin_profile_threshold

        # Additional check: Look for a single prominent volume node
        # Create histogram of volume distribution
        num_bins = min(10, len(self.current_profile_data))
        prices = [p for p, _ in self.current_profile_data]

        if not prices:
            return False

        hist, bin_edges = np.histogram(prices, bins=num_bins,
                                      weights=[v for _, v in self.current_profile_data])

        # Find the primary peak
        primary_peak_idx = np.argmax(hist)
        primary_peak_volume = hist[primary_peak_idx]

        # Calculate ratio of primary peak to total volume
        primary_peak_ratio = primary_peak_volume / stats['total_volume'] if stats['total_volume'] > 0 else 0

        # Check if primary peak is significant (at least threshold of total volume)
        if primary_peak_ratio >= self.p.d_profile_threshold:
            # Check if POC is in the same bin as the primary peak or adjacent
            poc_bin = np.digitize([stats['poc']], bin_edges)[0] - 1
            poc_bin = max(0, min(poc_bin, num_bins - 1))

            # POC should be near the primary peak (within 1 bin)
            if abs(poc_bin - primary_peak_idx) <= 1:
                return is_poc_near_middle and is_volume_balanced and is_not_thin

        return False

    def _detect_secondary_cluster(self, stats, profile_type):
        """Detect secondary volume cluster in opposite half of range"""
        if not self.current_profile_data or profile_type not in [1, 2]:  # Only for P and B profiles
            return False, None

        # Create histogram of volume distribution
        num_bins = min(10, len(self.current_profile_data))
        prices = [p for p, _ in self.current_profile_data]

        if not prices:
            return False, None

        hist, bin_edges = np.histogram(prices, bins=num_bins,
                                      weights=[v for _, v in self.current_profile_data])

        # Find all peaks in the histogram
        peaks = []
        for i in range(1, len(hist) - 1):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1]:
                peaks.append((i, hist[i]))

        # Sort peaks by volume
        peaks.sort(key=lambda x: x[1], reverse=True)

        if len(peaks) < 2:
            return False, None

        # Get primary and secondary peaks
        primary_idx, primary_volume = peaks[0]
        secondary_idx, secondary_volume = peaks[1]

        # Calculate bin center prices
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        # Determine range halves
        mid_price = (stats['period_high'] + stats['period_low']) / 2

        if profile_type == 1:  # P-profile: look for secondary cluster in lower 50%
            target_half = 'lower'
            is_in_target_half = bin_centers[secondary_idx] < mid_price
        else:  # B-profile: look for secondary cluster in upper 50%
            target_half = 'upper'
            is_in_target_half = bin_centers[secondary_idx] > mid_price

        # Check if secondary peak is significant
        secondary_ratio = secondary_volume / stats['total_volume'] if stats['total_volume'] > 0 else 0
        is_significant = secondary_ratio >= 0.1  # At least 10% of total volume

        # Check if secondary peak is in the correct half and significant
        if is_in_target_half and is_significant:
            secondary_price = bin_centers[secondary_idx]
            return True, secondary_price

        return False, None

    def _categorize_profile(self, stats):
        """Categorize the profile based on statistics"""
        if stats is None:
            return 0  # Unknown

        # 1. Check for flat/thin profile
        if (stats['value_area_width_ratio'] < self.p.thin_profile_threshold or
            stats['total_volume'] < stats['avg_volume'] * 0.5):
            return 4  # Flat/Thin Profile

        # 2. Check for D-profile (NEW: D-shaped with POC near middle)
        if self._detect_d_profile(stats):
            return 3  # D-Profile

        # 3. Check for P-profile vs B-profile with new rules
        # P-profile: volume concentrated on one side AND price close in top 50%
        if (stats['volume_concentration'] > self.p.volume_ratio_threshold and
            stats['price_close_position'] >= self.p.price_close_percentile):
            return 1  # P-Profile

        # B-profile: volume balanced AND price close in bottom 50%
        if (stats['volume_concentration'] <= self.p.volume_ratio_threshold and
            stats['price_close_position'] < self.p.price_close_percentile):
            return 2  # B-Profile

        # 4. Default to unknown if conditions not met
        return 0  # Unknown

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

                # NEW: Detect secondary cluster for P and B profiles
                self.secondary_cluster_detected = False
                self.secondary_cluster_price = None

                if profile_type in [1, 2]:  # P or B profile
                    secondary_detected, secondary_price = self._detect_secondary_cluster(stats, profile_type)
                    self.secondary_cluster_detected = secondary_detected
                    self.secondary_cluster_price = secondary_price

                    # Set secondary cluster line (scaled to 90% of y-axis = 3.6)
                    if secondary_detected:
                        self.lines.secondary_cluster[0] = 3.6
                    else:
                        self.lines.secondary_cluster[0] = 0
                else:
                    self.lines.secondary_cluster[0] = 0

            # Reset for new period
            self.current_profile_data = []
            self.last_period = current_period

            # NEW: Reset period high, low, and close tracking
            self.period_high = -float('inf')
            self.period_low = float('inf')
            self.period_close = None

            # For the first bar of the period
            if self.lines.profile_type[0] == 0:
                self.lines.profile_type[0] = 0  # Unknown
                self.lines.secondary_cluster[0] = 0

        # Accumulate current bar data (same as volume profile)
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        current_volume = self.data.volume[0] if self.data.volume[0] > 0 else 0.000001

        # NEW: Track period high, low, and close
        current_high = self.data.high[0]
        current_low = self.data.low[0]
        current_close = self.data.close[0]

        self.period_high = max(self.period_high, current_high)
        self.period_low = min(self.period_low, current_low)
        self.period_close = current_close  # Will be last bar's close at period end

        # Store price and volume for categorization
        self.current_profile_data.append((typical_price, current_volume))

        # If we're not in the first bar of the period, maintain the previous values
        if len(self.current_profile_data) > 1:
            self.lines.profile_type[0] = self.lines.profile_type[-1]
            self.lines.secondary_cluster[0] = self.lines.secondary_cluster[-1]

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
            1: "P-Profile: Volume concentrated on one side with price close in top 50% of range",
            2: "B-Profile: Balanced volume distribution with price close in bottom 50% of range",
            3: "D-Profile: D-shaped distribution with POC near middle of value area",
            4: "Flat/Thin Profile: Low volume or narrow range, suggesting indecision or low interest"
        }

        return descriptions.get(int(profile_type), "Unknown profile type")

    def get_secondary_cluster_info(self):
        """Get information about secondary cluster if detected"""
        if self.secondary_cluster_detected and self.secondary_cluster_price is not None:
            profile_type = self.lines.profile_type[0]
            if profile_type == 1:  # P-profile
                location = "lower 50% of range"
            elif profile_type == 2:  # B-profile
                location = "upper 50% of range"
            else:
                location = "N/A"

            return {
                'detected': True,
                'price': self.secondary_cluster_price,
                'location': location,
                'significance': "Potential support/resistance level"
            }
        else:
            return {
                'detected': False,
                'price': None,
                'location': None,
                'significance': None
            }

    def get_profile_legend(self):
        """Get the profile legend mapping"""
        return self.profile_legend.copy()

