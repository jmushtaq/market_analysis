import argparse
import datetime
import numpy as np
import backtrader as bt
import backtrader.indicators as btind
from utils.ohlc_reader import get_df, resample

#from scripts.indicators.bull_flag_ind2 import BullFlagIndicator
from scripts.indicators.dist_from_line_ind1 import DistanceFromLine, DistanceFromLineWithBands, DistanceFromLineWithBandsSimple
from scripts.indicators.vol_profile import VolumeProfile #, VolumeProfileCategorizer, VolumeProfileMultiTimeframe
from scripts.indicators.vol_profile2 import VolumeProfileCategorizer
from scripts.indicators.vol_profile_tdale import VolumeProfileCategorizerDale
#from scripts.indicators.triple_ema_conv import TripleEMAConvergence
from scripts.indicators.vcp2 import VolatilityContractionPattern, EnhancedVCP
from scripts.indicators.vcp_trendlines2 import VCPTrendLines
from scripts.indicators.ema_pullback1 import EMAPullbackStrategy, MovePercentIndicator
from scripts.indicators.dual_stochrsi1 import DualDataStochRSI
from scripts.indicators.trend_continuation import TrendContinuation
from scripts.indicators.dual_ema1 import DualEMAIndicator, CloseOpenEMA
from scripts.indicators.dynamic_ema1 import DynamicPeriodEMA, SimpleDynamicEMA, DynamicEMA
from scripts.indicators.donchian_channel1 import DonchianChannel, MultiTimeframeDonchian
from scripts.indicators.impulse_macd import ImpulseMACD, ImpulseMACDSignal
from scripts.indicators.triple_ema_conv_div import TripleEMAConvergence
from scripts.indicators.market_phase import MarketPhaseSimple
from scripts.indicators.calibrated_ema import CalibratedEMA
from scripts.indicators.disp_ema import ForwardEMA
from scripts.indicators.volume_vs_mean import VolumeOscillator, VolumeOscillatorWithZeroLine, BasicVolumeIndicator
from scripts.indicators.ttm_squeeze import TTMSqueeze, ColoredTTMSqueeze, SimpleTTMSqueeze, TTMSqueezePro, TTMSqueezeProBeardy
from scripts.indicators.ttm_squeeze_channel import SqueezeChannel, FlexibleSqueezeChannel
from scripts.indicators.ttm_squeeze2 import BollingerBands, KeltnerChannels, ColoredTTMSqueeze
from scripts.indicators.volume_squeeze import AdvancedSqueezeVolume, SqueezeVolumeAnalyzer
from scripts.indicators.ema_rainbow_strength import RainbowEMAScore
from scripts.indicators.vwap_dev import VWAPDeviation
from scripts.indicators.vwap_dev2 import EnhancedVWAPDeviation
from scripts.indicators.sr_ind import create_dynamic_sr_indicator


import logging
logger = logging.getLogger(__name__)

class WeeklySeparator(bt.Observer):
    lines = ('weekstart',)
    plotinfo = {
        'plot': True,
        'subplot': False,
        'plotlines': {
            'weekstart': dict(
                marker='_',
                markersize=10,
                color='red',
                linestyle='None',
                _skipnan=True,
            )
        }
    }

    def __init__(self):
        super(WeeklySeparator, self).__init__()
        # Calculate a fixed position for markers (e.g., 5% below the lowest price in view)
        self.marker_level = None
        self.last_week_marked = None
        self.marked_weeks = set()

    def __next(self):
        dt_full = self.data.datetime.datetime(0)
        current_year_week = (dt_full.year, dt_full.isocalendar()[1])

        if dt_full.weekday() == 0:
            print(f"Monday detected: {dt_full}, Week: {current_year_week}, Last marked: {self.last_week_marked}")

        if dt_full.weekday() == 0 and current_year_week != self.last_week_marked:
            print(f"Plotting marker for week {current_year_week} at {dt_full}")
            self.lines.weekstart[0] = self.data.low[0] * 0.97
            self.lines.weekstart[1] = self.data.low[1] * 0.97
            self.last_week_marked = current_year_week
        else:
            self.lines.weekstart[0] = float('nan')

    def next(self):
        dt_full = self.data.datetime.datetime(0)
        current_year_week = (dt_full.year, dt_full.isocalendar()[1])
        dt = self.data.datetime.date(0)

        if dt.weekday() == 0: # and current_year_week != self.last_week_marked:
            # Set marker at a fixed percentage below the current low
            # This makes markers visible and consistent
            print(f"Plotting marker for week {current_year_week} at {dt_full}")
            marker_pos = self.data.low[0] * 0.97
            self.lines.weekstart[0] = marker_pos
            self.last_week_marked = current_year_week
        else:
            self.lines.weekstart[0] = float('nan')

# ==================== TREND INDICATOR CLASSES ====================

class RollingLinearRegressionTrend(bt.Indicator):
    """
    Detects uptrend using linear regression slope over a rolling window.
    Non-lagging trend detection based on price regression.
    """
    lines = ('trend', 'signal')
    params = (
        ('period', 20),
        ('threshold', 0.001),  # Minimum slope for uptrend
    )

    def __init__(self):
        self.addminperiod(self.p.period)

    def next(self):
        if len(self.data.close) >= self.p.period:
            # Get recent price data
            prices = self.data.close.get(size=self.p.period)

            # Calculate linear regression slope
            x = np.arange(len(prices))
            y = np.array(prices)

            # Linear regression formula
            n = len(x)
            if n > 0:
                sum_x = np.sum(x)
                sum_y = np.sum(y)
                sum_xy = np.sum(x * y)
                sum_x2 = np.sum(x * x)

                denominator = n * sum_x2 - sum_x * sum_x
                if denominator != 0:
                    slope = (n * sum_xy - sum_x * sum_y) / denominator
                    self.lines.trend[0] = slope
                    max_slope = max(abs(min(self.lines.trend)), abs(max(self.lines.trend)))

                    #import ipdb; ipdb.set_trace()
                    # Signal: 1 for uptrend, -1 for downtrend, 0 for neutral
                    if slope > self.p.threshold:
                        self.lines.signal[0] = .1 #max_slope * 1.05
                    elif slope < -self.p.threshold:
                        self.lines.signal[0] = -.1 #-max_slope * 1.05
                    else:
                        self.lines.signal[0] = 0
                else:
                    self.lines.trend[0] = 0
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0
            self.lines.signal[0] = 0


class ATRChannelTrend(bt.Indicator):
    """
    Detects uptrend using ATR-based price channels.
    Non-lagging as it uses current price relative to recent range.
    """
    lines = ('trend', 'upper', 'lower', 'mid', 'signal')
    params = (
        ('period', 14),
        ('atr_multiplier', 2.0),
        ('trend_threshold', 0.7),  # % of recent high needed for uptrend
    )

    plotinfo = dict(
        subplot=True,
    )

#    plotlines = dict(
#        trend=dict(
#            _plotskip=False
#        ),
#        upper=dict(
#            _plotskip=True
#        ),
#        lower=dict(
#            _plotskip=True
#        ),
#        mid=dict(
#            _plotskip=True
#        ),
#        signal=dict(
#            _plotskip=True
#        ),
#    )

    def __init__(self):
        # Calculate ATR
        self.atr = bt.indicators.AverageTrueRange(period=self.p.period)

        # Calculate moving average for channel center
        self.sma = bt.indicators.SMA(self.data.close, period=self.p.period)

        self.plotlines.trend._plotskip = True
        self.plotlines.upper._plotskip = True
        self.plotlines.lower._plotskip = True
        self.plotlines.mid._plotskip = True
#        self.lines.trend.plotlines._plotskip = True
#        self.lines.upper.plotlines._plotskip = True
#        self.lines.lower.plotlines._plotskip = True
#        self.lines.mid.plotlines._plotskip = True

    def next(self):
        # Calculate channel bounds
        atr_value = self.atr[0]
        current_sma = self.sma[0]

        self.lines.upper[0] = current_sma + (atr_value * self.p.atr_multiplier)
        self.lines.lower[0] = current_sma - (atr_value * self.p.atr_multiplier)
        self.lines.mid[0] = current_sma

        # Calculate trend strength based on price position in channel
        if atr_value > 0:
            # Normalized position within channel (0 to 1)
            channel_range = self.lines.upper[0] - self.lines.lower[0]
            if channel_range > 0:
                position = (self.data.close[0] - self.lines.lower[0]) / channel_range
                self.lines.trend[0] = position

                # Signal based on threshold
                if position > self.p.trend_threshold:
                    self.lines.signal[0] = 1
                elif position < (1 - self.p.trend_threshold):
                    self.lines.signal[0] = -1
                else:
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0.5
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0.5
            self.lines.signal[0] = 0


class MomentumOscillatorTrend(bt.Indicator):
    """
    Detects uptrend using momentum oscillators (RSI + Stochastic).
    Combines multiple momentum indicators for trend confirmation.
    """
    lines = ('trend', 'rsi_signal', 'stoch_signal', 'signal')
    params = (
        ('rsi_period', 14),
        ('stoch_period', 14),
        ('rsi_overbought', 70),
        ('rsi_oversold', 30),
        ('stoch_overbought', 80),
        ('stoch_oversold', 20),
    )

    def __init__(self):
        # RSI indicator
        self.rsi = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)

        # Stochastic indicator
        self.stoch = bt.indicators.Stochastic(
            self.data,
            period=self.p.stoch_period
        )

    def next(self):
        # Get current values
        rsi_val = self.rsi[0]
        stoch_k = self.stoch.percK[0]
        stoch_d = self.stoch.percD[0]

        # Calculate individual signals
        rsi_signal = 0
        if rsi_val > 50:
            rsi_signal = 1
        elif rsi_val < 50:
            rsi_signal = -1

        stoch_signal = 0
        if stoch_k > 50 and stoch_d > 50:
            stoch_signal = 1
        elif stoch_k < 50 and stoch_d < 50:
            stoch_signal = -1

        self.lines.rsi_signal[0] = rsi_signal
        self.lines.stoch_signal[0] = stoch_signal

        # Combined trend (weighted average)
        combined = (rsi_signal + stoch_signal) / 2
        self.lines.trend[0] = combined

        # Final signal based on combined value
        if combined > 0.5:
            self.lines.signal[0] = 1
        elif combined < -0.5:
            self.lines.signal[0] = -1
        else:
            self.lines.signal[0] = 0


class VolumeWeightedTrend(bt.Indicator):
    """
    Detects uptrend with volume confirmation.
    Non-lagging as it uses current volume-price relationship.
    """
    lines = ('trend', 'vwap', 'volume_ratio', 'signal')
    params = (
        ('period', 20),
        ('volume_threshold', 1.2),  # Volume must be X times average
        ('price_threshold', 0.005),  # Price must be Y% above VWAP
    )

    def __init__(self):
        # Calculate VWAP-like indicator
        typical_price = (self.data.high + self.data.low + self.data.close) / 3
        price_volume = typical_price * self.data.volume

        self.rolling_pv = bt.indicators.SumN(price_volume, period=self.p.period)
        self.rolling_volume = bt.indicators.SumN(self.data.volume, period=self.p.period)

        # Average volume for comparison
        self.avg_volume = bt.indicators.SMA(self.data.volume, period=self.p.period)

    def next(self):
        # Calculate VWAP
        if self.rolling_volume[0] > 0:
            vwap = self.rolling_pv[0] / self.rolling_volume[0]
            #self.lines.vwap[0] = vwap

            # Calculate volume ratio (current vs average)
            if self.avg_volume[0] > 0:
                volume_ratio = self.data.volume[0] / self.avg_volume[0]
                self.lines.volume_ratio[0] = volume_ratio

                # Calculate trend strength
                price_vs_vwap = (self.data.close[0] - vwap) / vwap

                # Combine price and volume signals
                trend_strength = price_vs_vwap * volume_ratio
                self.lines.trend[0] = trend_strength

                # Generate signal
                if (trend_strength > self.p.price_threshold and
                    volume_ratio > self.p.volume_threshold):
                    self.lines.signal[0] = 1
                elif (trend_strength < -self.p.price_threshold and
                      volume_ratio > self.p.volume_threshold):
                    self.lines.signal[0] = -1
                else:
                    self.lines.signal[0] = 0
            else:
                self.lines.trend[0] = 0
                self.lines.signal[0] = 0
        else:
            self.lines.trend[0] = 0
            self.lines.signal[0] = 0


# ==================== ANCHORED VWAP INDICATOR ====================

class AnchoredVWAP(bt.Indicator):
    """
    Anchored Volume Weighted Average Price (AVWAP)
    Calculates VWAP from a specific anchor point (start of day, week, month, year)
    """
    lines = ('vwap',)
    params = (
        ('anchor', 'week'),  # Options: 'day', 'week', 'month', 'year'
    )

    plotinfo = dict(
        subplot=False, # Plot on main chart
        plotname = f"AVWAP ({params[0][1]})",
    )

    plotlines = dict(
        vwap=dict(
            #marker='^',
            #markersize=12.0,
            color='purple',
            fillstyle='full',
            linestyle='--',
            linewidth=2,
            _name='VWAP',
            _plotskip=False,
            _skipnan=True,
        )
    )

    def __init__(self):
        # Initialize variables to track anchor periods
        self.last_anchor_date = None
        self.cumulative_volume = 0.0
        self.cumulative_price_volume = 0.0
        #self.lines.vwap._skipnan = True

    def _get_anchor_period(self, dt):
        """Extract the anchor period from a datetime object"""
        if self.p.anchor == 'day':
            return (dt.year, dt.month, dt.day)
        elif self.p.anchor == 'week':
            # Use ISO week year and week number
            year, week, _ = dt.isocalendar()
            return (year, week)
        elif self.p.anchor == 'month':
            return (dt.year, dt.month)
        elif self.p.anchor == 'year':
            return (dt.year,)
        else:
            return (dt.year, dt.month, dt.day)  # Default to day

    def next(self):
        # Get current datetime
        dt = self.data.datetime.date(0)
        current_dt = self.data.datetime.datetime(0)
        current_anchor = self._get_anchor_period(current_dt)

        if not hasattr(self, '_debug_printed'):
            print(f"Using data feed with timeframe: {self.data._timeframe}")
            print(f"Data feed name: {self.data._name}")
            self._debug_printed = True

        # Check if we've moved to a new anchor period
        if self.last_anchor_date != current_anchor:
            # Reset cumulative values for new anchor period
            self.cumulative_volume = 0.0
            self.cumulative_price_volume = 0.0
            self.last_anchor_date = current_anchor

        # Calculate typical price (HLC/3)
        typical_price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        current_volume = self.data.volume[0] if self.data.volume[0] > 0 else 0.000001

        # Update cumulative values
        price_volume = typical_price * current_volume
        self.cumulative_price_volume += price_volume
        self.cumulative_volume += current_volume

        # Calculate VWAP
        if self.cumulative_volume > 0:
            self.lines.vwap[0] = self.cumulative_price_volume / self.cumulative_volume
        else:
            self.lines.vwap[0] = typical_price

        if dt.weekday() in [5, 6]: #weekend
            print(f'WEEKDAY: {dt.weekday()}')
            self.lines.vwap[0] = float('nan')


class MaCrossStrategy(bt.Strategy):
    params = (
        ('avwap_anchor', 'week'),
        ('avwap_show', True),
        ('vwap_dev_show', False),
        ('vwap_dev2_show', True),
        ('sr_ind_show', True),
        ('sma_show', False),
        ('ema_show', False),
        ('rainbow_ema_show', True),
        ('rainbow_ema_data1_show', False),
        ('ema_rainbow_strength_show', True),
        ('volume_profile_show', False),
        ('vcp_show', False),
        ('ema_pullback_show', False),
        ('dual_stochrsi_show', False),
        ('trend_cont_show', False),
        ('dual_ema_show', False),
        ('dema_show', False),
        ('donchian_show', False),
        ('impulse_macd_show', False),
        ('triple_ema_convdiv_show', False),
        ('market_phase_show', False),
        ('calib_ema_show', False),
        ('vol_osc_show', False),
        ('bbands_show', True),
        ('ttm_squeeze_show', False),
        ('ttm_squeeze2_show', True),
        ('squeeze_channel_show', True),
    )

    def __init__(self, ind=None):
        self.dataclose = self.datas[0].close

        if self.params.dual_ema_show:
            self.dual_ema = DualEMAIndicator(
                self.data1,
                period1=20,
                period2=20,
                price1='close',
                price2='open',
                signal_threshold=0.5,
                crossover_mode=True
            )

            self.close_open_ema = CloseOpenEMA(
                self.data1,
                period=13,
                threshold=1.0
            )

        if self.params.dema_show:
            self.dynamic_ema = SimpleDynamicEMA(
                self.data0,
                fast_period=10,
                slow_period=50,
                base_period=20,
            )

        if self.params.donchian_show:
            self.donchian = DonchianChannel(
                self.data0,
                period=20,
                plot_middle=True,
                plot_breakout_signals=True,
                fill_channel=True,  # Fill area between bands
            )

            self.multi_donchian = MultiTimeframeDonchian(
                self.data0,
                primary_period=20,
                secondary_period=50,
                require_both=True,
            )

        if self.params.impulse_macd_show:
            self.impulse_macd = ImpulseMACD(
                self.data0,
                fast=12,
                slow=26,
                signal_period=9,
                momentum_period=10,
                impulse_period=5,
                color_histogram=True,
            )

#            self.impulse_macd2 = ImpulseMACD(
#                self.data1,
#                fast=12,
#                slow=26,
#                signal_period=9,
#                momentum_period=10,
#                impulse_period=5,
#                color_histogram=True,
#            )


            # Signals on main chart
#            self.impulse_signals = ImpulseMACDSignal(
#                self.data0,
#                fast=12,
#                slow=26,
#                signal_period=9,
#                momentum_period=10,
#                impulse_period=5,
#                plot_on_main=True,
#            )

        if self.params.triple_ema_convdiv_show:
            self.conv_indicator = TripleEMAConvergence(
                self.data0,
                fast_period=10,
                medium_period=20,
                slow_period=50,
                convergence_threshold=0.02,
                divergence_threshold=0.05,
            )

        if self.params.market_phase_show:
            #self.phase_indicator = MarketPhaseIndicatorSimple(
            self.phase_indicator = MarketPhaseSimple(
                self.data,
                fast_period=10,
                medium_period=20,
                slow_period=50,
                contraction_threshold=0.015,  # 1.5%
                expansion_threshold=0.03,     # 3%
                plot_histogram=True,
            )

        if self.params.calib_ema_show:
            self.dynamic_ema = CalibratedEMA(
                self.data1,
                min_period=10,
                max_period=50,
                lookback=20,
                #trend_threshold=2.0,
                touch_tolerance=0.005,
                adjust_every=3,
                #use_opens=True,
            )

        if self.params.calib_ema_show:
            #self.dynamic_ema = CalibratedEMA(
            self.forward_ema = SimpleForwardEMA(
                self.data0,
                period=9,
                displace=5,
            )

        if self.params.vol_osc_show:
            #self.vol_osc = VolumeOscillatorWithZeroLine(
            #self.vol_osc = BasicVolumeIndicator(
            self.vol_osc = VolumeOscillator(
                self.data0,
                ma_period=20,
            )

#        if self.params.ttm_squeeze_show:
#            self.squeeze = ColoredTTMSqueeze(
#                self.data0,
#                bb_period=20,
#                bb_dev=2.0,
#                kc_period=20,
#                kc_mult=1.5,
#                momentum_period=12,
#                smooth_period=6,
#            )
#
##            self.squeeze = TTMSqueezeProBeardy(
##                self.data0,
##                bb_length=20,
##                bb_stddev=2.0,
##                kc_length=10,
##                kc_mult=1.5,
##                roc_length=12,
##                roc_smooth=6,
##                signal_period=9,
##            )
#
#            # Add squeeze channel observer
#            if self.params.squeeze_channel_show:
#                self.squeeze_channel = SqueezeChannel(
#                    squeeze_indicator=self.squeeze,
#                    top_color='green',
#                    bottom_color='red',
#                    top_style='--',
#                    bottom_style='--',
#                    line_width=1,
#                    alpha=0.6,
#                    use_close=False,  # False = use high/low, True = use close
#                    up_candle_use_high=False,    # For up candles: True=use high, False=use close
#                    down_candle_use_low=False,   # For down candles: True=use low, False=use close
#                )

        if self.params.bbands_show:
            self.bb = BollingerBands(
                self.data0,
                period=20,
                devfactor=2.0,
            )
            self.bb.plotinfo.plot = False

            self.kc = KeltnerChannels(
                self.data0,
                period=20,
                atr_period=10,
                mult=1.5,
                use_ema=True,
            )
            self.kc.plotinfo.plot = False

            if self.params.ttm_squeeze2_show:
                self.squeeze = ColoredTTMSqueeze(
                    self.data0,
                    bb_indicator=self.bb,  # Pass the Bollinger Bands indicator
                    kc_indicator=self.kc,  # Pass the Keltner Channels indicator
                    momentum_period=12,
                    smooth_period=6,
                )

                # Add volume analyzer
                self.squeeze_volume = SqueezeVolumeAnalyzer(
                    squeeze_indicator=self.squeeze,
                    volume_period=20,
                    squeeze_threshold=0.7,
                    breakout_threshold=1.5,
                    spike_multiplier=2.0,
                )

#                # Or use advanced version
#                self.adv_volume = AdvancedSqueezeVolume(
#                    self.data0,
#                    squeeze_indicator=self.squeeze,
#                    short_period=10,
#                    long_period=30,
#                )


            # Add squeeze channel observer
            if self.params.squeeze_channel_show:
                self.squeeze_channel = SqueezeChannel(
                    squeeze_indicator=self.squeeze,
                    top_color='green',
                    bottom_color='red',
                    top_style='--',
                    bottom_style='--',
                    line_width=1,
                    alpha=0.6,
                    use_close=False,  # False = use high/low, True = use close
                    up_candle_use_high=False,    # For up candles: True=use high, False=use close
                    down_candle_use_low=False,   # For down candles: True=use low, False=use close
                )

        if self.params.ema_rainbow_strength_show:
            self.rainbow_score = RainbowEMAScore(
                self.data0,
                periods=[8, 13, 21, 34, 55, 89],
                threshold=0.001,
                smooth_period=3,
            )






        if self.params.sma_show:
            ma_200_1hr = bt.ind.SMA(self.data1, period = 200, plotname='SMA_200_1H')
            ma_200_4hr = bt.ind.SMA(self.data2, period = 200, plotname='SMA_200_4H')
            ma_100_1D = bt.ind.SMA(self.data3, period = 100, plotname='SMA_100_1D')
            ma_200_1D = bt.ind.SMA(self.data3, period = 200, plotname='SMA_200_1D')

        if self.params.ema_show:
            ema_21 = bt.ind.EMA(self.data0, period = 21, plotname='EMA_21')
            ema_50 = bt.ind.EMA(self.data0, period = 50, plotname='EMA_50_15T')
            #ema_100 = bt.ind.EMA(self.data0, period = 100, plotname='EMA_100_15T')
            ema_150 = bt.ind.EMA(self.data0, period = 150, plotname='EMA_150_15T')
            ema_100_1H = bt.ind.EMA(self.data1, period = 100, plotname='EMA_100_1H')
            ema_100_4H = bt.ind.EMA(self.data2, period = 100, plotname='EMA_100_4H')
            ma_100_1D = bt.ind.SMA(self.data3, period = 100, plotname='SMA_100_1D')

        if self.params.rainbow_ema_show:
            ema_8 = bt.ind.EMA(self.data0, period = 8, plotname='EMA_8')
            ema_13 = bt.ind.EMA(self.data0, period = 13, plotname='EMA_13')
            ema_21 = bt.ind.EMA(self.data0, period = 21, plotname='EMA_21')
            ema_34 = bt.ind.EMA(self.data0, period = 34, plotname='EMA_34')
            ema_55 = bt.ind.EMA(self.data0, period = 55, plotname='EMA_55')
            ema_89 = bt.ind.EMA(self.data0, period = 89, plotname='EMA_89')
            sma_100_1H = bt.ind.SMA(self.data1, period = 100, plotname='SMA_100_1H')
            sma_200_1H = bt.ind.SMA(self.data1, period = 200, plotname='SMA_200_1H')
            sma_100_1D = bt.ind.SMA(self.data3, period = 100, plotname='SMA_100_1D')

        if self.params.rainbow_ema_data1_show:
            ema_8 = bt.ind.EMA(self.data1, period = 8, plotname='EMA_8_1H')
            ema_13 = bt.ind.EMA(self.data1, period = 13, plotname='EMA_13_1H')
            ema_21 = bt.ind.EMA(self.data1, period = 21, plotname='EMA_21_1H')
            ema_34 = bt.ind.EMA(self.data1, period = 34, plotname='EMA_34_H1')
            ema_55 = bt.ind.EMA(self.data1, period = 55, plotname='EMA_55_1H')
            ema_89 = bt.ind.EMA(self.data1, period = 89, plotname='EMA_89_1H')
            ema_100_4H = bt.ind.SMA(self.data2, period = 100, plotname='SMA_100_4H')
            ma_100_1D = bt.ind.SMA(self.data3, period = 100, plotname='SMA_100_1D')



        # 1. Linear Regression Trend
        self.linreg_trend = RollingLinearRegressionTrend(
            period=20,
            threshold=0.001
        )
        self.linreg_trend.plotinfo.plotname = "LinReg Trend"
        self.linreg_trend.plotinfo.subplot = True
        self.linreg_trend.plotinfo.plotlinelabels = True

        # ==================== ADD ANCHORED VWAP ====================
        if self.params.avwap_show:
            self.avwap = AnchoredVWAP(
                self.data0,
                anchor=self.params.avwap_anchor
            )
            self.avwap_bands = DistanceFromLineWithBandsSimple(
                self.data0,
                reference_line=self.avwap.vwap,
                atr_period=14,
                #band_multipliers=(1.0, 2.0, 3.0),
                band_multipliers=(2.5),
            )

            if self.params.vwap_dev_show:
                self.vwap_dev = VWAPDeviation(
                    self.data0,
                    vwap_line=self.avwap.vwap,  # Connect to your VWAP line
                    price_source='close',  # or 'mid', 'hlc3', etc.
                    smooth_period=3,
                    cap_at_100=True,
                    show_zero_line=True,
                )

            if self.params.vwap_dev2_show:
                self.vwap_dev = EnhancedVWAPDeviation(
                    self.data0,
                    vwap_line=self.avwap.lines.vwap,
                    use_atr_normalization=True,
                    use_statistical_bands=True,
                    use_momentum=False,
                    use_volume_confirmation=False,
                    atr_period=14,
                    band_lookback=100,
                    momentum_period=5,
                    volume_ma_period=20,
                )

            if self.params.sr_ind_show:
                self.dynamic_sr = create_dynamic_sr_indicator(
                    self.data0,
                    #ema_periods=[8, 13, 21, 34, 55, 89],  # Your rainbow EMAs
                    #sma_periods=[34, 55, 89],
                    include_vwap=True,
                    #vwap_line=self.avwap.lines.vwap if hasattr(self, 'avwap') else None,
                    vwap_line=self.avwap.lines.vwap,
                    tolerance_method='atr',
                    tolerance_value=0.5,
                )



        if self.params.volume_profile_show:
            self.volume_profile = VolumeProfile(
                self.data0,  # Use main data feed
                reset_freq='daily',
                value_area_percent=0.70,
                num_bins=20
            )

            # Configure plotting
            self.volume_profile.plotinfo.plotname = "Weekly Volume Profile"
            self.volume_profile.plotinfo.subplot = False  # Plot on main chart

            self.profile_categorizer = VolumeProfileCategorizer(
                self.data0,
                volume_profile=self.volume_profile,  # Pass the volume profile instance
                volume_ratio_threshold=0.4,
                thin_profile_threshold=0.3,
                d_profile_threshold=0.20,  # Changed from 0.25
                poc_position_tolerance=0.15,  # New parameter
                price_close_percentile=0.5  # New parameter
            )

        if self.params.vcp_show:
            self.vcp = VolatilityContractionPattern(
                self.data1
            )

#            self.vcp = VCPTrendLines(
#                self.data1,
#                vcp_indicator=self.vcp,
#            )

        if self.params.ema_pullback_show:
            self.vcp = EMAPullbackStrategy(
                self.data0
            )

            self.vcp_percmove = MovePercentIndicator(
                self.data0,
                lookback=25,
                min_contractions=4
            )

        if self.params.dual_stochrsi_show:
#            self.dual_stoch1 = DualDataStochRSI(
#                self.data0,
#                self.data1,
#                stoch1_period=14,
#                stoch2_period=14,  # Same period on both timeframes
#                plot_stoch1_k=True,
#                plot_stoch1_d=False,
#                plot_stoch2_k=True,
#                plot_stoch2_d=False,
#            )

            self.dual_stoch2 = DualDataStochRSI(
                self.data1,
                self.data2,
                stoch1_period=14,
                stoch2_period=14,  # Same period on both timeframes
                plot_stoch1_k=True,
                plot_stoch1_d=False,
                plot_stoch2_k=True,
                plot_stoch2_d=False,
            )

            self.dual_stoch2.plotinfo.plot = True
            self.dual_stoch2.plotinfo.subplot = True

        if self.params.trend_cont_show:
        # Create the indicators
            self.vcp = VolatilityContractionPattern(self.data1)
            self.move_percent = MovePercentIndicator(self.data0)
            #self.dual_stoch = DualDataStochRSI(self.data1, self.data2)
            self.dual_stoch = DualDataStochRSI(
                self.data1,
                self.data2,
                stoch1_period=14,
                stoch2_period=14,  # Same period on both timeframes
                plot_stoch1_k=True,
                plot_stoch1_d=False,
                plot_stoch2_k=True,
                plot_stoch2_d=False,
            )
            self.dual_stoch.plotinfo.plot = True
            self.dual_stoch.plotinfo.subplot = True


            # Create the TrendContinuation indicator
            self.trend_cont = TrendContinuation(self.data0)

            # Link external indicators
            self.trend_cont.set_vcp_indicator(self.vcp)
            self.trend_cont.set_move_percent_indicator(self.move_percent)
            self.trend_cont.set_dual_stoch_indicator(self.dual_stoch)

            # Configure parameters
            self.trend_cont.params.ema_fast_period = 50
            self.trend_cont.params.ema_slow_period = 150
            self.trend_cont.params.move_threshold = 3.0
            self.trend_cont.params.vcp_threshold = 70



        self.trend_signals = {
#            'linreg': self.linreg_trend.signal,
#            'atr': self.atr_trend.signal,
#            'momentum': self.momentum_trend.signal,
#            'volume': self.volume_trend.signal
        }


    def log(self, txt, dt=None):
        #import ipdb; ipdb.set_trace()
        dt = dt or self.datas[0].datetime.datetime(0)
        print(f'{dt.isoformat()} {txt}')

    def next(self):
        # You can use the trend signals in your strategy logic
        # For example, require at least 3 out of 4 indicators to agree on uptrend
        uptrend_count = 0
        for name, signal in self.trend_signals.items():
            if signal[0] == 1:
                uptrend_count += 1

        return
        # Example strategy logic using trend confirmation
        if not self.position:
            if self.crossover > 0 and self.above and uptrend_count >= 3:
                self.log('Buy: ' + str(self.dataclose[0]))
                self.buy()
        elif self.crossover < 0 or uptrend_count < 2:
            self.log(f'Close: {self.dataclose[0]}')
            self.close()

def run_strategy(args=None):
    args = parse_args(args)

    #cerebro = bt.Cerebro(runonce=False, stdstats=False)
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(100000.0)
    cerebro.broker.setcommission(commission=0.001)

    #df0 = get_df(symbol=args.market, start=args.fromdate, end=args.todate)
    #df = resample(df0, freq='1H')
    df = get_df(symbol=args.market, start=args.fromdate, end=args.todate)
    #import ipdb; ipdb.set_trace()

    # Create data feed
    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open='open',
        high='high',
        low='low',
        close='close',
        volume='volume',
        openinterest=None,
        timeframe=bt.TimeFrame.Minutes,
        compression=15,
    )

    cerebro.adddata(data, name=args.market)
#    cerebro.adddata(data_1D, name=args.market)
    #data1 = cerebro.resampledata(data, timeframe = bt.TimeFrame.Minutes, compression = 5, name='5T')
    #data1 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=240)

    data1 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=60, name='1H')
    data1.compensate(data)  # let the system know ops on data1 affect data0
    data1.plotinfo.plotmaster = data
    data1.plotinfo.sameaxis = True
    data1.plotinfo.plot = True
    data1.plotinfo.ignore = True

    data2 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=240, name='4H')
    data2.compensate(data)  # let the system know ops on data1 affect data0
    data2.plotinfo.sameaxis = True
    data2.plotinfo.plot = True
    data2.plotinfo.plotmaster = data
    data2.plotinfo.ignore = True

    data3 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=1440, name='1D')
    data3.compensate(data)  # let the system know ops on data1 affect data0
    data3.plotinfo.sameaxis = True
    data3.plotinfo.plot = True
    data3.plotinfo.plotmaster = data
    data3.plotinfo.ignore = True

#    data4 = cerebro.resampledata(data, timeframe=bt.TimeFrame.Weeks, compression=1, name='1W')
#    data4.compensate(data)  # let the system know ops on data1 affect data0
#    data4.plotinfo.plotmaster = data
#    data4.plotinfo.sameaxis = True


    # Pass anchor parameter to strategy
    cerebro.addstrategy(
        MaCrossStrategy,
#        avwap_anchor=args.avwap_anchor,
#        avwap_show=args.avwap_show
    )

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')

    # ==================== CONFIGURE PLOTTING ====================
    # Set up multi-plot configuration
    #cerebro.plotinfo.plotlog = True

    # Configure the number of subplots (main chart + 4 trend indicators)
    # Backtrader will automatically arrange them

    # Add the observer
#    cerebro.addobserver(WeeklySeparator)

    # Run strategy
    print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())

    # Print analyzers
    strat = results[0]

    if hasattr(strat.analyzers, 'drawdown'):
        drawdown = strat.analyzers.drawdown.get_analysis()
        max_dd = drawdown.get('max', {})
        print(f"Max Drawdown: {max_dd.get('drawdown', 0):.2f}%")

    if hasattr(strat.analyzers, 'returns'):
        returns = strat.analyzers.returns.get_analysis()
        rtot = returns.get('rtot', 0)
        print(f"Total Return: {rtot*100:.2f}%")

    if args.plot:  # Plot if requested to
        # Configure plot to show all subplots
        cerebro.plot(
            style='candle',
            volume=False,
#            figsize=(16, 12),
            barup='green',
            bardown='red',
            # Increase spacing between subplots
            subtxtsize=8,
            # Show all plots
            #show=False if hasattr(cerebro.plotter, 'iplot') else True
            show=True
        )

#        cerebro.plot(style={
#            'data0': dict(
#                style='candle', barup='green', bardown='red',
#            ),
#            'data1': dict(
#                style='candle', barup='blue', bardown='orange',
#            )
#        })


#        cerebro.plot(style='candle',
#             barup='green', bardown='red',
#             plotkwargs={
#                 0: dict(barup='green', bardown='red'),
#                 1: dict(barup='blue', bardown='orange'),
#        })

def parse_args(pargs=None):
    '''
        python scripts/strategy/ema_pullback_strategy4.py --fromdate '2014-01-01' --todate='2015-12-31' --market='AAPL' --avwap-anchor week --plot
    '''
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Divergence/Convergence Line Strategy'
    )

    parser.add_argument('--fromdate', required=False,
                       default='2015-01-01',
                       help='Starting date in YYYY-MM-DD format')

    parser.add_argument('--todate', required=False,
                       default='2015-12-31',
                       help='Ending date in YYYY-MM-DD format')

    parser.add_argument('--market', required=False,
                       default='AAPL',
                       help='Market symbol (e.g., AAPL)')

    parser.add_argument('--resample', action='store_true',
                       help='Resample to 15-minute bars')

    parser.add_argument('--plot', action='store_true',
                       help='Plot the backtest results')

    parser.add_argument('--avwap-anchor', required=False,
                       default='week',
                       choices=['day', 'week', 'month', 'year'],
                       help='Anchor period for AVWAP (day, week, month, year)')

    parser.add_argument('--avwap-show', action='store_true',
                       default=True,
                       help='Show AVWAP on the chart')

    if pargs is not None:
        return parser.parse_args(pargs)

    return parser.parse_args()


if __name__ == '__main__':
    run_strategy()


