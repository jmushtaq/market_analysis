import backtrader as bt
import numpy as np
from collections import deque

class VolumeProfileCategorizerDale(bt.Indicator):
    """
    Indicator that categorizes VolumeProfile into Trader Dale's profile types.
    Uses a rolling window approach to categorize profiles dynamically.
    """
    lines = ('profile_type', 'confidence', 'poc_position', 'value_area_width_ratio')

    # Profile type constants
    PROFILE_TYPES = {
        0: 'U',  # Unknown
        1: 'D',  # D-Profile: Balanced, sideways market
        2: 'P',  # P-Profile: Bullish, aggressive buyers
        3: 'b',  # b-Profile: Bearish, aggressive sellers
        4: 'T',  # Thin Profile: Strong trend
    }

    params = (
        ('lookback_period', 20),  # Number of bars to analyze for profile
        ('volume_profile', None),  # Optional: reference to VolumeProfile indicator
        ('price_decimals', 4),  # Price precision for volume buckets
        ('min_bars', 10),  # Minimum bars required for categorization
        ('value_area_percent', 70),  # Value area percentage (70% is standard)
    )

    plotinfo = dict(
        subplot=True,  # Changed to True to plot in separate subplot
        plotname='Trader Dale Profile',
        plotlinelabels=True,
    )

    plotlines = dict(
        profile_type=dict(
            _name='Profile Type',
            color='purple',
            linewidth=2,
            marker='o',
            markersize=4,
            markerskip=5,  # Show marker every 5 bars
            _method='bar',  # Use bar plot for discrete values
        ),
        confidence=dict(
            _name='Confidence',
            color='gray',
            linewidth=1,
            _plotskip=True,  # Skip plotting this line
        ),
        poc_position=dict(
            _name='POC Position',
            color='blue',
            linewidth=1,
            _plotskip=True,  # Skip plotting this line
        ),
        value_area_width_ratio=dict(
            _name='VA Width Ratio',
            color='green',
            linewidth=1,
            _plotskip=True,  # Skip plotting this line
        ),
    )

    def __init__(self):
        super().__init__()

        # Data storage for rolling window
        self.price_volume_data = deque(maxlen=self.p.lookback_period)
        self.price_buckets = {}

        # Track current profile
        self.current_profile = 0
        self.profile_confidence = 0.0

        # For visualization
        self.profile_labels = {
            0: 'Unknown',
            1: 'D-Profile',
            2: 'P-Profile',
            3: 'b-Profile',
            4: 'Thin Profile'
        }

        # Initialize lines to avoid NaN
        self.lines.profile_type[0] = 0
        self.lines.confidence[0] = 0.0
        self.lines.poc_position[0] = 0.5
        self.lines.value_area_width_ratio[0] = 0.0

    def prenext(self):
        """Handle data before minimum bars are available"""
        # Fill with zeros/unknown until we have enough data
        self.lines.profile_type[0] = 0
        self.lines.confidence[0] = 0.0
        self.lines.poc_position[0] = 0.5
        self.lines.value_area_width_ratio[0] = 0.0

    def _update_price_volume_data(self):
        """Update price-volume data with current bar"""
        # Use typical price as representative price
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        volume = self.data.volume[0] if self.data.volume[0] > 0 else 1

        # Round price for bucketing
        rounded_price = round(typical_price, self.p.price_decimals)

        self.price_volume_data.append((rounded_price, volume))

        # Update buckets
        self.price_buckets.clear()
        for price, vol in self.price_volume_data:
            self.price_buckets[price] = self.price_buckets.get(price, 0) + vol

    def _calculate_profile_stats(self):
        """Calculate profile statistics from price-volume data"""
        if len(self.price_volume_data) < self.p.min_bars:
            return None

        if not self.price_buckets:
            return None

        # Extract prices and volumes
        prices = np.array(list(self.price_buckets.keys()))
        volumes = np.array(list(self.price_buckets.values()))

        # Sort by price
        sort_idx = np.argsort(prices)
        prices = prices[sort_idx]
        volumes = volumes[sort_idx]

        total_volume = np.sum(volumes)
        if total_volume == 0:
            return None

        # Find POC (price with highest volume)
        poc_idx = np.argmax(volumes)
        poc = prices[poc_idx]
        poc_volume = volumes[poc_idx]

        # Calculate price range
        price_min = np.min(prices)
        price_max = np.max(prices)
        price_range = price_max - price_min

        if price_range == 0:
            return None

        # Calculate Value Area (70% of volume)
        # Sort prices by volume descending for value area calculation
        volume_sort_idx = np.argsort(volumes)[::-1]
        sorted_prices = prices[volume_sort_idx]
        sorted_volumes = volumes[volume_sort_idx]

        cumulative_volume = 0
        value_area_prices = []

        for i in range(len(sorted_volumes)):
            cumulative_volume += sorted_volumes[i]
            value_area_prices.append(sorted_prices[i])
            if cumulative_volume >= total_volume * (self.p.value_area_percent / 100.0):
                break

        val = min(value_area_prices) if value_area_prices else price_min
        vah = max(value_area_prices) if value_area_prices else price_max
        value_area_width = vah - val

        # Calculate statistics
        value_area_width_ratio = value_area_width / price_range if price_range > 0 else 0

        # POC position within price range (0-1)
        poc_position_range = (poc - price_min) / price_range if price_range > 0 else 0.5

        # POC position within value area (0-1)
        if value_area_width > 0:
            poc_position_va = (poc - val) / value_area_width
        else:
            poc_position_va = 0.5

        # Volume distribution
        volume_above_poc = np.sum(volumes[prices > poc])
        volume_below_poc = np.sum(volumes[prices < poc])
        volume_at_poc = poc_volume

        total_excluding_poc = volume_above_poc + volume_below_poc
        volume_concentration = abs(volume_above_poc - volume_below_poc) / total_excluding_poc if total_excluding_poc > 0 else 0

        # Volume skew (positive = more volume above POC)
        volume_skew = 1 if volume_above_poc > volume_below_poc else -1

        # Profile symmetry (for D-profile detection)
        left_volume = volume_below_poc + (volume_at_poc / 2)
        right_volume = volume_above_poc + (volume_at_poc / 2)

        symmetry_ratio = min(left_volume, right_volume) / max(left_volume, right_volume) if max(left_volume, right_volume) > 0 else 0

        return {
            'poc': poc,
            'poc_volume': poc_volume,
            'price_min': price_min,
            'price_max': price_max,
            'price_range': price_range,
            'val': val,
            'vah': vah,
            'value_area_width': value_area_width,
            'value_area_width_ratio': value_area_width_ratio,
            'poc_position_range': poc_position_range,
            'poc_position_va': poc_position_va,
            'volume_above_poc': volume_above_poc,
            'volume_below_poc': volume_below_poc,
            'volume_at_poc': volume_at_poc,
            'volume_concentration': volume_concentration,
            'volume_skew': volume_skew,
            'symmetry_ratio': symmetry_ratio,
            'total_volume': total_volume,
        }

    def _categorize_profile(self, stats):
        """Categorize profile based on Trader Dale's rules"""
        if stats is None:
            return 0, 0.0

        confidence = 0.0

        # Rule 1: Thin Profile (strong trend)
        # Thin profiles have narrow value area relative to price range
        if stats['value_area_width_ratio'] < 0.3:
            # Additional check: high volume concentration
            if stats['volume_concentration'] > 0.6:
                confidence = 0.8
                return 4, confidence  # Thin Profile

        # Rule 2: D-Profile (balanced, sideways)
        # D-profile has good symmetry and POC near middle
        if (stats['symmetry_ratio'] > 0.7 and
            0.4 <= stats['poc_position_range'] <= 0.6):
            confidence = stats['symmetry_ratio']
            return 1, confidence  # D-Profile

        # Rule 3: P-Profile (bullish)
        # P-profile has POC in lower part, more volume below
        if (stats['poc_position_range'] < 0.4 and
            stats['volume_below_poc'] > stats['volume_above_poc'] * 1.5):
            confidence = min(0.9, stats['volume_concentration'] * 1.5)
            return 2, confidence  # P-Profile

        # Rule 4: b-Profile (bearish)
        # b-profile has POC in upper part, more volume above
        if (stats['poc_position_range'] > 0.6 and
            stats['volume_above_poc'] > stats['volume_below_poc'] * 1.5):
            confidence = min(0.9, stats['volume_concentration'] * 1.5)
            return 3, confidence  # b-Profile

        # Default to D-profile if somewhat balanced
        if stats['symmetry_ratio'] > 0.5:
            confidence = stats['symmetry_ratio'] * 0.7
            return 1, confidence  # D-Profile as default

        return 0, 0.0  # Unknown

    def next(self):
        # Update data
        self._update_price_volume_data()

        # Calculate statistics
        stats = self._calculate_profile_stats()

        # Categorize profile
        profile_type, confidence = self._categorize_profile(stats)

        # Update lines
        self.lines.profile_type[0] = profile_type
        self.lines.confidence[0] = confidence

        # Store additional metrics for reference
        if stats:
            self.lines.poc_position[0] = stats.get('poc_position_range', 0.5)
            self.lines.value_area_width_ratio[0] = stats.get('value_area_width_ratio', 0.0)
        else:
            self.lines.poc_position[0] = 0.5
            self.lines.value_area_width_ratio[0] = 0.0

    def get_profile_info(self):
        """Get detailed profile information"""
        profile_type = int(self.lines.profile_type[0])
        confidence = float(self.lines.confidence[0])

        info = {
            'type': profile_type,
            'type_name': self.PROFILE_TYPES.get(profile_type, 'Unknown'),
            'type_full_name': self.profile_labels.get(profile_type, 'Unknown'),
            'confidence': confidence,
            'poc_position': float(self.lines.poc_position[0]),
            'value_area_width_ratio': float(self.lines.value_area_width_ratio[0]),
        }

        # Add implications based on Trader Dale's rules
        implications = {
            0: "Wait for clear profile formation",
            1: "D-Profile: Sideways market. Institutions accumulating. Look for trades at volume clusters near highs/lows.",
            2: "P-Profile: Bullish. Aggressive buyers present. POC acts as support on pullbacks.",
            3: "b-Profile: Bearish. Aggressive sellers present. POC acts as resistance on pullbacks.",
            4: "Thin Profile: Strong trend. Trade volume clusters in trend direction."
        }

        info['implication'] = implications.get(profile_type, "")

        return info

    def print_profile_info(self):
        """Print current profile information to console"""
        info = self.get_profile_info()
        print(f"\n=== Trader Dale Profile Analysis ===")
        print(f"Profile Type: {info['type_name']} ({info['type_full_name']})")
        print(f"Confidence: {info['confidence']:.2%}")
        print(f"POC Position: {info['poc_position']:.2%}")
        print(f"Value Area Width Ratio: {info['value_area_width_ratio']:.2%}")
        print(f"Implication: {info['implication']}")
        print("=" * 40)


# Alternative: Simple version that just plots profile type
class SimpleTraderDaleProfile(bt.Indicator):
    """Simplified version that only tracks profile type"""

    lines = ('profile_type',)

    PROFILE_TYPES = {
        0: 'U',
        1: 'D',
        2: 'P',
        3: 'b',
        4: 'T'
    }

    params = (
        ('lookback', 30),
    )

    plotinfo = dict(
        subplot=True,
        plotname='Profile Type',
    )

    plotlines = dict(
        profile_type=dict(
            _name='Profile',
            color='navy',
            linewidth=1,
            _method='line',
        ),
    )

    def __init__(self):
        self.data_window = deque(maxlen=self.p.lookback)

    def next(self):
        # Add current data
        typical = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3
        volume = self.data.volume[0] if self.data.volume[0] > 0 else 1
        self.data_window.append((typical, volume))

        if len(self.data_window) < 10:
            self.lines.profile_type[0] = 0
            return

        # Simple categorization
        prices = [p for p, _ in self.data_window]
        min_price = min(prices)
        max_price = max(prices)
        price_range = max_price - min_price

        if price_range == 0:
            self.lines.profile_type[0] = 0
            return

        # Check if price is trending (recent price vs older price)
        recent_avg = np.mean(prices[-5:]) if len(prices) >= 5 else prices[-1]
        older_avg = np.mean(prices[:-5]) if len(prices) >= 10 else prices[0]

        if abs(recent_avg - older_avg) / price_range > 0.3:
            # Trending - Thin profile
            self.lines.profile_type[0] = 4
        elif abs(recent_avg - older_avg) / price_range < 0.1:
            # Sideways - D profile
            self.lines.profile_type[0] = 1
        else:
            # Mixed - try to determine bias
            if recent_avg > older_avg:
                self.lines.profile_type[0] = 2  # P profile
            else:
                self.lines.profile_type[0] = 3  # b profile


# Example usage in strategy
class MyStrategy(bt.Strategy):
    params = (
        ('profile_lookback', 30),
    )

    def __init__(self):
        # Add the profile categorizer
        self.profile = TraderDaleVolumeProfileCategorizer(
            self.data,
            lookback_period=self.p.profile_lookback,
        )

        # Or use the simple version:
        # self.profile = SimpleTraderDaleProfile(self.data)

        # Track signals
        self.signal_long = False
        self.signal_short = False

    def next(self):
        # Get current profile
        profile_type = int(self.profile.lines.profile_type[0])

        # Trading logic based on profile
        if profile_type == 2:  # P-Profile (bullish)
            self.signal_long = True
            self.signal_short = False
        elif profile_type == 3:  # b-Profile (bearish)
            self.signal_long = False
            self.signal_short = True
        elif profile_type == 1:  # D-Profile (sideways)
            # Range trading or wait for breakout
            self.signal_long = False
            self.signal_short = False
        elif profile_type == 4:  # Thin Profile (trending)
            # Trend following
            # Check price action for direction
            pass

        # Print info every 100 bars
        if len(self) % 100 == 0:
            print(f"Bar {len(self)}: Profile = {self.profile.PROFILE_TYPES.get(profile_type, 'Unknown')}")
