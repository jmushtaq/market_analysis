import backtrader as bt
import backtrader.indicators as btind
import numpy as np
import math


# ENHANCED SQUEEZE CHANNEL WITH CANDLE COLOR FILTERING
class SqueezeChannel(bt.Observer):
    """
    Enhanced squeeze channel that filters by candle color
    Top line: Max of green (up) candles only
    Bottom line: Min of red (down) candles only
    Configurable to use high/low or close
    """
    lines = ('squeeze_top', 'squeeze_bottom')

    params = (
        ('squeeze_indicator', None),
        ('top_color', 'green'),
        ('bottom_color', 'red'),
        ('top_style', '--'),
        ('bottom_style', '--'),
        ('line_width', 2),
        ('alpha', 0.6),
        ('use_close', False),  # True: use close, False: use high/low
        ('up_candle_use_high', True),  # For up candles: True=use high, False=use close
        ('down_candle_use_low', True),  # For down candles: True=use low, False=use close
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Enhanced Squeeze Channel',
        plotlinelabels=True,
    )

    plotlines = dict(
        squeeze_top=dict(
            color='green',
            linestyle='--',
            linewidth=2,
            alpha=0.6,
            _plotskip=False,
        ),
        squeeze_bottom=dict(
            color='red',
            linestyle='--',
            linewidth=2,
            alpha=0.6,
            _plotskip=False,
        ),
    )

    def __init__(self):
        super(SqueezeChannel, self).__init__()

        # Get indicator reference
        self.indicator = self.p.squeeze_indicator

        # Squeeze state
        self.squeeze_active = False
        self.top_level = None  # Max of up candles
        self.bottom_level = None  # Min of down candles

        # Color tracking
        self.is_up_candle = False
        self.is_down_candle = False

        # Apply color parameters
        self.plotlines.squeeze_top.color = self.p.top_color
        self.plotlines.squeeze_bottom.color = self.p.bottom_color

    def _is_up_candle(self):
        """Check if current candle is green/up (close > open)"""
        return self.data.close[0] > self.data.open[0]

    def _is_down_candle(self):
        """Check if current candle is red/down (close < open)"""
        return self.data.close[0] < self.data.open[0]

    def _get_up_candle_value(self):
        """Get the value to use for up candles based on configuration"""
        if self.p.use_close or not self.p.up_candle_use_high:
            return self.data.close[0]  # Use close for up candles
        else:
            return self.data.high[0]  # Use high for up candles

    def _get_down_candle_value(self):
        """Get the value to use for down candles based on configuration"""
        if self.p.use_close or not self.p.down_candle_use_low:
            return self.data.close[0]  # Use close for down candles
        else:
            return self.data.low[0]  # Use low for down candles

    def _in_squeeze(self):
        """Check if currently in squeeze"""
        if self.indicator is None:
            # Try to find indicator
            if hasattr(self, '_owner'):
                # Check if strategy has the indicator
                if hasattr(self._owner, 'squeeze_colored'):
                    self.indicator = self._owner.squeeze_colored
                elif hasattr(self._owner, 'indicators'):
                    for ind in self._owner.indicators:
                        if isinstance(ind, (ColoredTTMSqueeze, TTMSqueeze, SimpleTTMSqueeze, TTMSqueezePro)):
                            self.indicator = ind
                            break

        if self.indicator is None:
            return False

        # Try to get squeeze value from different indicator types
        try:
            # Try squeeze line
            if hasattr(self.indicator.lines, 'squeeze'):
                val = self.indicator.lines.squeeze[0]
                return not np.isnan(val)
            # Try squeeze_dots line
            elif hasattr(self.indicator.lines, 'squeeze_dots'):
                val = self.indicator.lines.squeeze_dots[0]
                return not np.isnan(val)
        except:
            return False

        return False

    def _handle_squeeze_start(self):
        """Handle the start of a new squeeze period"""
        self.squeeze_active = True

        # Determine current candle type
        self.is_up_candle = self._is_up_candle()
        self.is_down_candle = self._is_down_candle()

        # Initialize levels based on candle type
        if self.is_up_candle:
            # Up candle - set top level, bottom level remains None
            self.top_level = self._get_up_candle_value()
            self.bottom_level = None
        elif self.is_down_candle:
            # Down candle - set bottom level, top level remains None
            self.bottom_level = self._get_down_candle_value()
            self.top_level = None
        else:
            # Doji or equal open/close - ignore for extremes
            self.top_level = None
            self.bottom_level = None

        # Set initial channel lines
        self.lines.squeeze_top[0] = self.top_level if self.top_level is not None else float('nan')
        self.lines.squeeze_bottom[0] = self.bottom_level if self.bottom_level is not None else float('nan')

    def _handle_squeeze_continuation(self):
        """Handle continuation of a squeeze period"""
        # Determine current candle type
        self.is_up_candle = self._is_up_candle()
        self.is_down_candle = self._is_down_candle()

        # Update top level (only from up candles)
        if self.is_up_candle:
            up_value = self._get_up_candle_value()
            if self.top_level is None:
                self.top_level = up_value
            else:
                self.top_level = max(self.top_level, up_value)

        # Update bottom level (only from down candles)
        if self.is_down_candle:
            down_value = self._get_down_candle_value()
            if self.bottom_level is None:
                self.bottom_level = down_value
            else:
                self.bottom_level = min(self.bottom_level, down_value)

        # Set channel lines
        self.lines.squeeze_top[0] = self.top_level if self.top_level is not None else float('nan')
        self.lines.squeeze_bottom[0] = self.bottom_level if self.bottom_level is not None else float('nan')

    def _handle_squeeze_end(self):
        """Handle the end of a squeeze period"""
        self.squeeze_active = False
        self.top_level = None
        self.bottom_level = None
        self.is_up_candle = False
        self.is_down_candle = False

        # Clear lines
        self.lines.squeeze_top[0] = float('nan')
        self.lines.squeeze_bottom[0] = float('nan')

    def next(self):
        # Check squeeze status
        is_squeeze = self._in_squeeze()

        # Handle state transitions
        if is_squeeze and not self.squeeze_active:
            # Squeeze started
            self._handle_squeeze_start()
        elif not is_squeeze and self.squeeze_active:
            # Squeeze ended
            self._handle_squeeze_end()
        elif is_squeeze and self.squeeze_active:
            # Squeeze continues
            self._handle_squeeze_continuation()
        else:
            # Not in squeeze - ensure lines are NaN
            self.lines.squeeze_top[0] = float('nan')
            self.lines.squeeze_bottom[0] = float('nan')


# FLEXIBLE SQUEEZE CHANNEL WITH MULTIPLE CONFIGURATION OPTIONS
class FlexibleSqueezeChannel(bt.Observer):
    """
    Flexible squeeze channel with multiple configuration options
    Can filter by candle color and choose which price component to use
    """
    lines = ('resistance_line', 'support_line')

    params = (
        ('squeeze_indicator', None),
        ('resistance_color', 'green'),
        ('support_color', 'red'),
        ('line_style', '--'),
        ('line_width', 1),
        ('alpha', 0.7),
        # Configuration options
        ('resistance_source', 'up_high'),  # Options: 'up_high', 'up_close', 'all_high', 'all_close'
        ('support_source', 'down_low'),    # Options: 'down_low', 'down_close', 'all_low', 'all_close'
        # Alternative: simple boolean flags
        ('filter_by_candle_color', True),  # True: separate up/down, False: use all candles
        ('use_close_prices', False),       # True: use close, False: use high/low
    )

    plotinfo = dict(
        plot=True,
        subplot=False,
        plotname='Flexible Squeeze Channel',
        plotlinelabels=True,
    )

    plotlines = dict(
        resistance_line=dict(
            color='green',
            linestyle='--',
            linewidth=1,
            alpha=0.7,
            _plotskip=False,
        ),
        support_line=dict(
            color='red',
            linestyle='--',
            linewidth=1,
            alpha=0.7,
            _plotskip=False,
        ),
    )

    def __init__(self):
        super(FlexibleSqueezeChannel, self).__init__()

        # Get indicator reference
        self.indicator = self.p.squeeze_indicator

        # Squeeze state
        self.squeeze_active = False
        self.resistance_level = None
        self.support_level = None

        # Apply color parameters
        self.plotlines.resistance_line.color = self.p.resistance_color
        self.plotlines.support_line.color = self.p.support_color
        self.plotlines.resistance_line.linestyle = self.p.line_style
        self.plotlines.support_line.linestyle = self.p.line_style

    def _is_up_candle(self):
        """Check if candle is up (green)"""
        return self.data.close[0] > self.data.open[0]

    def _is_down_candle(self):
        """Check if candle is down (red)"""
        return self.data.close[0] < self.data.open[0]

    def _get_resistance_value(self):
        """Get resistance value based on configuration"""
        if not self.p.filter_by_candle_color or self._is_up_candle():
            # Include this candle for resistance
            if self.p.use_close_prices or 'close' in self.p.resistance_source:
                return self.data.close[0]
            else:
                return self.data.high[0]
        return None

    def _get_support_value(self):
        """Get support value based on configuration"""
        if not self.p.filter_by_candle_color or self._is_down_candle():
            # Include this candle for support
            if self.p.use_close_prices or 'close' in self.p.support_source:
                return self.data.close[0]
            else:
                return self.data.low[0]
        return None

    def _in_squeeze(self):
        """Check if currently in squeeze"""
        if self.indicator is None:
            # Try to find indicator
            if hasattr(self, '_owner'):
                if hasattr(self._owner, 'squeeze_colored'):
                    self.indicator = self._owner.squeeze_colored
                elif hasattr(self._owner, 'indicators'):
                    for ind in self._owner.indicators:
                        if isinstance(ind, (ColoredTTMSqueeze, TTMSqueeze, SimpleTTMSqueeze, TTMSqueezePro)):
                            self.indicator = ind
                            break

        if self.indicator is None:
            return False

        try:
            if hasattr(self.indicator.lines, 'squeeze'):
                return not np.isnan(self.indicator.lines.squeeze[0])
            elif hasattr(self.indicator.lines, 'squeeze_dots'):
                return not np.isnan(self.indicator.lines.squeeze_dots[0])
        except:
            pass

        return False

    def next(self):
        # Check squeeze status
        is_squeeze = self._in_squeeze()

        # Handle state transitions
        if is_squeeze and not self.squeeze_active:
            # Squeeze started
            self.squeeze_active = True
            self.resistance_level = self._get_resistance_value()
            self.support_level = self._get_support_value()

        elif not is_squeeze and self.squeeze_active:
            # Squeeze ended
            self.squeeze_active = False
            self.resistance_level = None
            self.support_level = None
            self.lines.resistance_line[0] = float('nan')
            self.lines.support_line[0] = float('nan')
            return

        elif is_squeeze and self.squeeze_active:
            # Squeeze continues - update levels
            resistance_val = self._get_resistance_value()
            support_val = self._get_support_value()

            # Update resistance (max of up candles or all candles)
            if resistance_val is not None:
                if self.resistance_level is None:
                    self.resistance_level = resistance_val
                else:
                    self.resistance_level = max(self.resistance_level, resistance_val)

            # Update support (min of down candles or all candles)
            if support_val is not None:
                if self.support_level is None:
                    self.support_level = support_val
                else:
                    self.support_level = min(self.support_level, support_val)

        # Set the lines (or NaN if no value)
        if self.squeeze_active:
            self.lines.resistance_line[0] = self.resistance_level if self.resistance_level is not None else float('nan')
            self.lines.support_line[0] = self.support_level if self.support_level is not None else float('nan')
        else:
            self.lines.resistance_line[0] = float('nan')
            self.lines.support_line[0] = float('nan')


'''
if self.params.ttm_squeeze_show:
    self.squeeze_colored = ColoredTTMSqueeze(
        self.data0,
        bb_period=20,
        bb_dev=2.0,
        kc_period=20,
        kc_mult=1.5,
        momentum_period=12,
        smooth_period=6,
    )

    # Add enhanced squeeze channel
    if self.params.squeeze_channel_show:
        # OPTION 1: Use high/low of colored candles (default)
        self.squeeze_channel = EnhancedSqueezeChannel(
            squeeze_indicator=self.squeeze_colored,
            top_color='green',
            bottom_color='red',
            top_style='--',
            bottom_style='--',
            line_width=1,
            alpha=0.6,
            use_close=False,  # False = use high/low, True = use close
            up_candle_use_high=True,    # For up candles: True=use high, False=use close
            down_candle_use_low=True,   # For down candles: True=use low, False=use close
        )

        # OPTION 2: Use close of colored candles
        self.squeeze_channel = EnhancedSqueezeChannel(
            squeeze_indicator=self.squeeze_colored,
            top_color='green',
            bottom_color='red',
            top_style='--',
            bottom_style='--',
            line_width=1,
            alpha=0.6,
            use_close=True,  # True = use close prices for both
            up_candle_use_high=False,   # Ignored when use_close=True
            down_candle_use_low=False,  # Ignored when use_close=True
        )

        # OPTION 3: Use the flexible version
        self.squeeze_channel = FlexibleSqueezeChannel(
            squeeze_indicator=self.squeeze_colored,
            resistance_color='green',
            support_color='red',
            line_style='--',
            line_width=1,
            alpha=0.7,
            # Configuration:
            filter_by_candle_color=True,  # Separate up/down candles
            use_close_prices=False,       # False = use high/low, True = use close
            # Or use the detailed source options:
            # resistance_source='up_high',  # 'up_high', 'up_close', 'all_high', 'all_close'
            # support_source='down_low',    # 'down_low', 'down_close', 'all_low', 'all_close'
        )
'''
