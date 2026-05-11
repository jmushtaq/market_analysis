import backtrader as bt
import backtrader.indicators as btind
from backtrader.talib import LINEARREG
import numpy as np
from scipy import stats

import logging
logger = logging.getLogger(__name__)


class BullFlagIndicator(bt.Indicator):
    """
    Bull Flag Pattern Detector with Linear Regression Channels

    Detects:
    1. Preceding uptrend
    2. Consolidation/volatility contraction
    3. Plots linear regression channels of consolidation highs and lows
    ONLY during consolidation period
    """

    lines = ('upper_channel', 'lower_channel', 'trend_slope', 'volatility_ratio',
             'flag_detected', 'trend_angle', 'consolidation_score',
             'channel_slope_upper', 'channel_slope_lower', 'in_consolidation')

    params = (
        ('trend_period', 20),
        ('consolidation_period', 10),
        ('volatility_ratio', 0.7),
        ('min_trend_strength', 0.005),
        ('max_channel_slope', 0.002),
        ('parallel_threshold', 0.1),
        ('plot_all_consolidations', False),  # Set to True to see all consolidations
    )

    plotinfo = dict(
        subplot=True,
        plotlinelabels=True,
        plot=True
    )

    plotlines = dict(
        upper_channel=dict(color='green', linestyle='--', linewidth=1.5),
        lower_channel=dict(color='red', linestyle='--', linewidth=1.5),
        trend_slope=dict(_plotskip=True),
        volatility_ratio=dict(_plotskip=True),
        #flag_detected=dict(_plotskip=True),
        trend_angle=dict(_plotskip=True),
        consolidation_score=dict(_plotskip=True),
        channel_slope_upper=dict(_plotskip=True),
        channel_slope_lower=dict(_plotskip=True),
        in_consolidation=dict(_plotskip=True),
    )

    def __init__(self):
        # Calculate trend using SMA
        self.trend_sma = btind.SMA(self.data.close, period=self.p.trend_period)

        # Linear regression for trend strength
        self.linreg = LINEARREG(self.data.close, period=self.p.trend_period)

        # Calculate slope of trend
        self.slope = (self.linreg - self.linreg(-self.p.trend_period)) / self.p.trend_period

        # Normalized slope (percentage)
        self.normalized_slope = self.slope / self.data.close

        # For consolidation detection
        self.high_ma = btind.SMA(self.data.high, period=self.p.consolidation_period)
        self.low_ma = btind.SMA(self.data.low, period=self.p.consolidation_period)
        self.range_ma = btind.SMA(self.data.high - self.data.low,
                                 period=self.p.consolidation_period)

        # Volume indicator for confirmation
        self.volume_sma = btind.SMA(self.data.volume, period=self.p.consolidation_period)

        # Store consolidation state
        self.consolidation_start = None
        self.consolidation_end = None
        self.consolidation_data = {}  # Store channel data for the consolidation period

        #self.plotlines['flag_detected'] = dict(subplot=True, color='blue') # Ensure it's in a subplot

    def calculate_linear_regression(self, data_points):
        """Calculate linear regression slope and intercept for given data points"""
        if len(data_points) < 2:
            return 0, 0, 0

        x = np.arange(len(data_points))
        y = np.array(data_points)

        # Handle NaN values
        mask = ~np.isnan(y)
        if np.sum(mask) < 2:
            return 0, 0, 0

        x = x[mask]
        y = y[mask]

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        return slope, intercept, r_value

    def get_consolidation_data(self, current_bar_idx=None):
        """Get highs and lows from the consolidation period using Backtrader's indexing"""
        highs = []
        lows = []
        closes = []
        indices = []  # Store the actual indices for plotting

        # Get data for consolidation period
        for i in range(-self.p.consolidation_period + 1, 1):  # From -(period-1) to 0
            try:
                highs.append(self.data.high[i])
                lows.append(self.data.low[i])
                closes.append(self.data.close[i])
                indices.append(i)  # Store the relative index
            except IndexError:
                # Not enough data yet
                return None, None, None, None

        return highs, lows, closes, indices

    def is_in_consolidation_period(self):
        """Check if we're currently in a consolidation period"""
        # Check if we have a recent flag detection
        if len(self) >= 2 and self.l.flag_detected[-1] == 1:
            # We detected a flag in the previous bar, so we're in consolidation
            if self.consolidation_start is None:
                self.consolidation_start = len(self) - self.p.consolidation_period
            self.consolidation_end = len(self) - 1
            return True

        # Or check if we're within consolidation_period bars of a flag detection
        for i in range(1, self.p.consolidation_period + 1):
            if i < len(self) and self.l.flag_detected[-i] == 1:
                # Found a flag within the consolidation period
                if self.consolidation_start is None:
                    self.consolidation_start = len(self) - i - self.p.consolidation_period
                self.consolidation_end = len(self) - i
                return True

        return False

    def next(self):
        # Initialize to NaN
        self.l.upper_channel[0] = np.nan
        self.l.lower_channel[0] = np.nan
        self.l.flag_detected[0] = 0
        self.l.in_consolidation[0] = 0
        self.l.channel_slope_upper[0] = np.nan
        self.l.channel_slope_lower[0] = np.nan
        self.l.volatility_ratio[0] = np.nan
        self.l.consolidation_score[0] = np.nan
        self.l.trend_angle[0] = np.nan

        # Check if we have enough data
        if len(self) < self.p.consolidation_period * 2:
            return

        # 1. Check for preceding uptrend
        trend_lookback = min(self.p.trend_period, len(self))
        uptrend_condition = (
            self.data.close[0] > self.trend_sma[0] and
            self.normalized_slope[0] > self.p.min_trend_strength and
            self.data.close[0] > self.data.close[-trend_lookback]
        )
        print(f'UPTREND_CONDITION: {self.datas[0].datetime.datetime(0)} - {self.normalized_slope[0]} - {uptrend_condition} ')

        # 2. Check for consolidation/volatility contraction
        recent_range = self.range_ma[0]

        # Calculate prior volatility (before consolidation)
        start_idx = -self.p.consolidation_period * 2
        end_idx = -self.p.consolidation_period

        if start_idx < -len(self):
            start_idx = -len(self)

        prior_ranges = []
        for i in range(start_idx, end_idx):
            if i < 0:
                try:
                    prior_ranges.append(self.data.high[i] - self.data.low[i])
                except IndexError:
                    continue

        if prior_ranges and len(prior_ranges) > 0:
            prior_avg_range = np.mean(prior_ranges)
            volatility_contraction = recent_range / prior_avg_range if prior_avg_range > 0 else 1
            self.l.volatility_ratio[0] = volatility_contraction

            consolidation_condition = (
                volatility_contraction < self.p.volatility_ratio and
                self.high_ma[0] - self.low_ma[0] < prior_avg_range
            )

            # Get consolidation data
            highs, lows, closes, indices = self.get_consolidation_data()

            if highs is not None and len(highs) >= 5:
                # Calculate linear regression for highs
                high_slope, high_intercept, high_r2 = self.calculate_linear_regression(highs)

                # Calculate linear regression for lows
                low_slope, low_intercept, low_r2 = self.calculate_linear_regression(lows)

                # Calculate current channel values
                current_position = len(highs) - 1
                upper_val = high_intercept + (high_slope * current_position)
                lower_val = low_intercept + (low_slope * current_position)

                # Store channel slopes
                self.l.channel_slope_upper[0] = high_slope
                self.l.channel_slope_lower[0] = low_slope

                # Check if channels are parallel or converging
                slope_diff = abs(high_slope - low_slope)
                slope_ratio = slope_diff / abs(high_slope) if high_slope != 0 else 0

                # Check if channels have reasonable slopes
                channels_flat = (
                    abs(high_slope) < self.p.max_channel_slope and
                    abs(low_slope) < self.p.max_channel_slope
                )

                # Check if channels are parallel (similar slopes) or converging
                channels_parallel = slope_ratio < self.p.parallel_threshold

                # Check if price is within channels
                price_in_channels = (
                    self.data.close[0] <= upper_val and
                    self.data.close[0] >= lower_val
                )

                # Check if channels have good fit
                good_fit = high_r2 > 0.3 and low_r2 > 0.3

                # Volume confirmation
                volume_condition = True
                if len(self) >= self.p.consolidation_period * 3:
                    try:
                        recent_volume = self.volume_sma[0]
                        prior_volume_idx = -self.p.consolidation_period * 2
                        if prior_volume_idx > -len(self):
                            prior_volumes = []
                            for i in range(prior_volume_idx, -self.p.consolidation_period):
                                if i < 0:
                                    prior_volumes.append(self.data.volume[i])

                            if prior_volumes:
                                prior_volume_avg = np.mean(prior_volumes)
                                volume_condition = recent_volume < prior_volume_avg * 1.2
                    except:
                        volume_condition = True

                # Calculate consolidation score
                if closes and len(closes) > 0:
                    channel_width = abs(upper_val - lower_val)
                    avg_price = np.mean(closes)

                    if avg_price > 0:
                        width_ratio = channel_width / avg_price
                        self.l.consolidation_score[0] = max(0, 1 - min(width_ratio * 10, 1))
                    else:
                        self.l.consolidation_score[0] = 0

                    # Final bull flag detection
                    bull_flag_detected = (
                        uptrend_condition and
                        consolidation_condition and
                        volume_condition and
                        channels_flat and
                        (channels_parallel or high_slope > low_slope) and
                        price_in_channels and
                        good_fit and
                        self.l.consolidation_score[0] > 0.2
                    )

                    self.l.flag_detected[0] = 1 if bull_flag_detected else 0

                    # Plot trend angle
                    self.l.trend_angle[0] = np.degrees(np.arctan(self.normalized_slope[0])) if self.normalized_slope[0] != 0 else 0

                    # Store channel data if this is the end of a consolidation
                    if bull_flag_detected:
                        # Store the regression parameters for this consolidation
                        self.consolidation_start = len(self) - self.p.consolidation_period
                        self.consolidation_end = len(self) - 1

                        # Store all data points for this consolidation
                        self.consolidation_data = {
                            'high_slope': high_slope,
                            'high_intercept': high_intercept,
                            'low_slope': low_slope,
                            'low_intercept': low_intercept,
                            'indices': list(range(self.consolidation_start, self.consolidation_end + 1))
                        }

                        print(f"Bull Flag detected at bar {len(self)}")
                        print(f"  Consolidation period: {self.consolidation_start} to {self.consolidation_end}")
                        print(f"  Upper channel: {upper_val:.4f}, slope: {high_slope:.6f}")
                        print(f"  Lower channel: {lower_val:.4f}, slope: {low_slope:.6f}")
                        print(f"  Current price: {self.data.close[0]:.4f}")

                # Check if we should plot channels for this bar
                should_plot_channels = False

                # Option 1: Plot only during detected consolidation
                if bull_flag_detected:
                    # We're at the end of consolidation, plot channel
                    should_plot_channels = True
                    self.l.in_consolidation[0] = 1

                    # Also, we should plot channels for previous bars in this consolidation
                    # We can't modify past bars directly, but we can store and use them
                    # For now, we'll just plot the current end point

                # Option 2: Plot during the entire consolidation period
                elif self.is_in_consolidation_period():
                    # We're within consolidation_period bars of a flag detection
                    should_plot_channels = True
                    self.l.in_consolidation[0] = 1

                    # Calculate where we are in the consolidation period
                    consolidation_bar_idx = len(self) - 1 - self.consolidation_start

                    # Calculate channel values for this bar position
                    if consolidation_bar_idx >= 0:
                        upper_val = self.consolidation_data.get('high_intercept', 0) + \
                                   self.consolidation_data.get('high_slope', 0) * consolidation_bar_idx
                        lower_val = self.consolidation_data.get('low_intercept', 0) + \
                                   self.consolidation_data.get('low_slope', 0) * consolidation_bar_idx

                # Option 3: Plot all potential consolidations (for debugging)
                elif self.p.plot_all_consolidations and consolidation_condition:
                    should_plot_channels = True

                # Plot channels if condition is met
                if should_plot_channels:
                    self.l.upper_channel[0] = upper_val
                    self.l.lower_channel[0] = lower_val

    def get_flag_signals(self):
        """Returns dictionary with current flag signals"""
        return {
            'flag_detected': self.l.flag_detected[0],
            'upper_channel': self.l.upper_channel[0],
            'lower_channel': self.l.lower_channel[0],
            'trend_strength': self.normalized_slope[0],
            'volatility_ratio': self.l.volatility_ratio[0],
            'consolidation_score': self.l.consolidation_score[0],
            'trend_angle': self.l.trend_angle[0],
            'channel_slope_upper': self.l.channel_slope_upper[0],
            'channel_slope_lower': self.l.channel_slope_lower[0],
            'in_consolidation': self.l.in_consolidation[0]
        }
