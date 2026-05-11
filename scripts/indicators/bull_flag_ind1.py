import backtrader as bt
import backtrader.indicators as btind
from backtrader.talib import LINEARREG
import numpy as np

class BullFlagIndicator(bt.Indicator):
    """
    Bull Flag Pattern Detector

    Detects:
    1. Preceding uptrend
    2. Consolidation/volatility contraction
    3. Plots channel lines of consolidation

    Parameters:
    - trend_period: Period for trend detection SMA (default: 20)
    - consolidation_period: Period to analyze for consolidation (default: 10)
    - volatility_ratio: Ratio for volatility contraction detection (default: 0.7)
    - min_trend_strength: Minimum slope for uptrend (default: 0.005)
    """

    lines = ('upper_channel', 'lower_channel', 'trend_slope', 'volatility_ratio',
             'flag_detected', 'trend_angle', 'consolidation_score')

    params = (
        ('trend_period', 20),
        ('consolidation_period', 10),
        ('volatility_ratio', 0.7),
        ('min_trend_strength', 0.005),
        ('channel_deviation', 1.0),  # Standard deviations for channel
    )

    plotinfo = dict(
        subplot=False,
        plotlinelabels=True,
        plot=True
    )

    plotlines = dict(
        upper_channel=dict(color='green', linestyle='--', linewidth=1.5),
        lower_channel=dict(color='red', linestyle='--', linewidth=1.5),
        trend_slope=dict(_plotskip=True),
        volatility_ratio=dict(_plotskip=True),
        flag_detected=dict(_plotskip=True),
        trend_angle=dict(_plotskip=True),
        consolidation_score=dict(_plotskip=True),
    )

    def __init__(self):
        # Calculate trend using SMA
        self.trend_sma = btind.SMA(self.data.close, period=self.p.trend_period)

        # Calculate volatility (ATR for better volatility measurement)
        self.atr = btind.ATR(self.data, period=self.p.trend_period)

        # Linear regression for trend strength
        #self.linreg = btind.LinearRegression(self.data.close, period=self.p.trend_period)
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

    def next(self):
        # 1. Check for preceding uptrend
        uptrend_condition = (
            self.data.close[0] > self.trend_sma[0] and
            self.normalized_slope[0] > self.p.min_trend_strength and
            self.data.close[0] > self.data.close[-self.p.trend_period]
        )

        # 2. Check for consolidation/volatility contraction
        if len(self) >= self.p.consolidation_period * 2:
            # Calculate recent volatility
            recent_range = self.range_ma[0]

            # Calculate prior volatility (before consolidation)
            start_idx = -self.p.consolidation_period * 2
            end_idx = -self.p.consolidation_period

            if start_idx < -len(self):
                start_idx = -len(self)

            prior_ranges = []
            for i in range(start_idx, end_idx):
                if i < 0:
                    prior_ranges.append(self.data.high[i] - self.data.low[i])

            if prior_ranges:
                prior_avg_range = np.mean(prior_ranges)
                volatility_contraction = recent_range / prior_avg_range if prior_avg_range > 0 else 1
                self.l.volatility_ratio[0] = volatility_contraction

                consolidation_condition = (
                    volatility_contraction < self.p.volatility_ratio and
                    self.high_ma[0] - self.low_ma[0] < prior_avg_range
                )

                # 3. Calculate consolidation channel lines
                # Use recent highs and lows to define channel
                recent_highs = []
                recent_lows = []

                for i in range(-self.p.consolidation_period, 0):
                    if i < 0:
                        recent_highs.append(self.data.high[i])
                        recent_lows.append(self.data.low[i])

                if recent_highs and recent_lows:
                    upper_band = np.max(recent_highs)
                    lower_band = np.min(recent_lows)

                    # Calculate standard deviation for channel expansion
                    recent_closes = []
                    for i in range(-self.p.consolidation_period, 0):
                        if i < 0:
                            recent_closes.append(self.data.close[i])

                    if recent_closes:
                        std_dev = np.std(recent_closes)

                        # Set channel lines with optional deviation
                        self.l.upper_channel[0] = upper_band + (std_dev * self.p.channel_deviation)
                        self.l.lower_channel[0] = lower_band - (std_dev * self.p.channel_deviation)

                        # Additional consolidation criteria
                        channel_width = self.l.upper_channel[0] - self.l.lower_channel[0]
                        avg_price = np.mean(recent_closes)

                        # Consolidation score (0-1, higher = better consolidation)
                        width_ratio = channel_width / avg_price if avg_price > 0 else 1
                        self.l.consolidation_score[0] = 1 - min(width_ratio, 1)

                        # Volume confirmation (decreasing or stable volume during consolidation)
                        if len(self) >= self.p.consolidation_period * 3:
                            recent_volume = self.volume_sma[0]
                            prior_volume_idx = -self.p.consolidation_period * 2
                            if prior_volume_idx > -len(self):
                                prior_volume_avg = np.mean([
                                    self.data.volume[i]
                                    for i in range(prior_volume_idx, -self.p.consolidation_period)
                                    if i < 0
                                ])
                                volume_decreasing = recent_volume < prior_volume_avg * 1.2
                            else:
                                volume_decreasing = True
                        else:
                            volume_decreasing = True

                        # Final bull flag detection
                        bull_flag_detected = (
                            uptrend_condition and
                            consolidation_condition and
                            volume_decreasing and
                            self.l.consolidation_score[0] > 0.3  # Minimum consolidation score
                        )

                        self.l.flag_detected[0] = 1 if bull_flag_detected else 0

                        # Plot trend angle
                        self.l.trend_angle[0] = np.degrees(np.arctan(self.normalized_slope[0])) if self.normalized_slope[0] != 0 else 0

                        # Only show channels when flag is detected
                        if not bull_flag_detected:
                            self.l.upper_channel[0] = np.nan
                            self.l.lower_channel[0] = np.nan
            else:
                self.l.upper_channel[0] = np.nan
                self.l.lower_channel[0] = np.nan
                self.l.flag_detected[0] = 0
        else:
            self.l.upper_channel[0] = np.nan
            self.l.lower_channel[0] = np.nan
            self.l.flag_detected[0] = 0

    def get_flag_signals(self):
        """Returns dictionary with current flag signals"""
        return {
            'flag_detected': self.l.flag_detected[0],
            'upper_channel': self.l.upper_channel[0],
            'lower_channel': self.l.lower_channel[0],
            'trend_strength': self.normalized_slope[0],
            'volatility_ratio': self.l.volatility_ratio[0],
            'consolidation_score': self.l.consolidation_score[0],
            'trend_angle': self.l.trend_angle[0]
        }

