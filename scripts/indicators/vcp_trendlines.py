import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VCPTrendLines(bt.Indicator):
    """
    Trend Lines based on VCP Contraction Patterns

    Draws trend lines for:
    1. Up Trends: Using highs/close prices during VCP contraction
    2. Down Trends: Using lows/close prices during VCP contraction
    3. Extends lines to the right for visualization
    """

    lines = (
        'up_trend_line',    # Upper trend line for uptrend VCP
        'down_trend_line',  # Lower trend line for downtrend VCP
        'support_line',     # Support line (for uptrend)
        'resistance_line',  # Resistance line (for downtrend)
        'up_trend_break',   # Signal for uptrend line break
        'down_trend_break', # Signal for downtrend line break
    )

    params = (
        ('vcp_indicator', None),        # Reference to VCP indicator
        ('extend_bars', 10),           # Number of bars to extend trend lines (visual only)
        ('use_highs_lows', True),      # True=use highs/lows, False=use close
        ('min_vcp_score', 70),         # Minimum VCP score to draw lines
        ('trend_line_period', 20),     # Period to calculate trend line
        ('debug', False),              # Debug mode
        ('break_threshold', 0.02),     # 2% break threshold for trend lines
    )

    plotinfo = dict(
        subplot=False,  # Plot on main chart
        plotlinelabels=True,
        plotymargin=0.1,
    )

    plotlines = dict(
        up_trend_line=dict(
            _name='Up Trend',
            color='green',
            linewidth=2,
            linestyle='--',
            _skipnan=True,  # Only plot where contraction occurs
        ),
        down_trend_line=dict(
            _name='Down Trend',
            color='red',
            linewidth=2,
            linestyle='--',
            _skipnan=True,  # Only plot where contraction occurs
        ),
        support_line=dict(
            _name='Support',
            color='darkgreen',
            linewidth=1.5,
            linestyle=':',
            alpha=0.7,
            _skipnan=True,
        ),
        resistance_line=dict(
            _name='Resistance',
            color='darkred',
            linewidth=1.5,
            linestyle=':',
            alpha=0.7,
            _skipnan=True,
        ),
        up_trend_break=dict(
            _name='Up Trend Break',
            color='black',
            linewidth=0,
            marker='v',
            markersize=8,
            fillstyle='full',
            _plotskip=True,
        ),
        down_trend_break=dict(
            _name='Down Trend Break',
            color='white',
            linewidth=0,
            marker='^',
            markersize=8,
            fillstyle='full',
            _plotskip=True,
        ),
    )

    def __init__(self):
        super().__init__()

        # Initialize VCP indicator if not provided
        if self.p.vcp_indicator is None:
            self.vcp = VolatilityContractionPattern(self.data)
        else:
            self.vcp = self.p.vcp_indicator

        # Buffers for storing trend line points
        self.uptrend_points = []  # (idx, price) for uptrend line
        self.downtrend_points = []  # (idx, price) for downtrend line

        # Current trend line parameters
        self.up_slope = None
        self.up_intercept = None
        self.down_slope = None
        self.down_intercept = None

        # Current trend state
        self.current_trend = None  # 'up', 'down', or None
        self.trend_start_idx = None
        self.last_vcp_status = None

        # Pattern tracking
        self.pattern_start = None
        self.last_pattern_details = None

    def _get_price_point(self, for_high=True):
        """Get price point for trend line (high or low)"""
        if self.p.use_highs_lows:
            return self.data.high[0] if for_high else self.data.low[0]
        else:
            return self.data.close[0]

    def _calculate_trend_line(self, points):
        """Calculate trend line from points using linear regression"""
        if len(points) < 2:
            return None, None

        # Extract x (index) and y (price) values
        x_vals = np.array([p[0] for p in points])
        y_vals = np.array([p[1] for p in points])

        # Simple linear regression (y = mx + b)
        try:
            m, b = np.polyfit(x_vals, y_vals, 1)
            return m, b
        except:
            return None, None

    def _calculate_line_value(self, slope, intercept, idx):
        """Calculate line value at specific index"""
        if slope is None or intercept is None:
            return None
        return slope * idx + intercept

    def _update_trend_line_drawing(self):
        """Update trend line drawing for current and past bars only"""
        current_idx = len(self.data) - 1

        # Clear previous values
        self.lines.up_trend_line[0] = float('nan')
        self.lines.down_trend_line[0] = float('nan')
        self.lines.support_line[0] = float('nan')
        self.lines.resistance_line[0] = float('nan')

        # Draw uptrend line if we have parameters
        if self.up_slope is not None and self.up_intercept is not None:
            # Calculate for current bar
            current_value = self._calculate_line_value(self.up_slope, self.up_intercept, current_idx)
            if current_value is not None:
                self.lines.up_trend_line[0] = current_value

                # Also draw for some past bars to make line visible
                lookback = min(20, current_idx)
                for i in range(lookback + 1):
                    idx = current_idx - i
                    if idx >= 0:
                        value = self._calculate_line_value(self.up_slope, self.up_intercept, idx)
                        if value is not None:
                            self.lines.up_trend_line[-i] = value

        # Draw downtrend line if we have parameters
        if self.down_slope is not None and self.down_intercept is not None:
            # Calculate for current bar
            current_value = self._calculate_line_value(self.down_slope, self.down_intercept, current_idx)
            if current_value is not None:
                self.lines.down_trend_line[0] = current_value

                # Also draw for some past bars
                lookback = min(20, current_idx)
                for i in range(lookback + 1):
                    idx = current_idx - i
                    if idx >= 0:
                        value = self._calculate_line_value(self.down_slope, self.down_intercept, idx)
                        if value is not None:
                            self.lines.down_trend_line[-i] = value

    def _draw_support_resistance(self):
        """Draw support/resistance lines based on pattern details"""
        if not hasattr(self.vcp, 'get_pattern_details'):
            return

        pattern_details = self.vcp.get_pattern_details()
        if pattern_details is None:
            return

        self.last_pattern_details = pattern_details

        # Draw support line (for uptrend)
        if self.current_trend == 'up' and 'pattern_low' in pattern_details and pattern_details['pattern_low']:
            support_price = pattern_details['pattern_low']
            self.lines.support_line[0] = support_price

            # Draw for some past bars
            lookback = min(20, len(self.data) - 1)
            for i in range(lookback + 1):
                self.lines.support_line[-i] = support_price

        # Draw resistance line (for downtrend)
        elif self.current_trend == 'down' and 'pattern_high' in pattern_details and pattern_details['pattern_high']:
            resistance_price = pattern_details['pattern_high']
            self.lines.resistance_line[0] = resistance_price

            # Draw for some past bars
            lookback = min(20, len(self.data) - 1)
            for i in range(lookback + 1):
                self.lines.resistance_line[-i] = resistance_price

    def _check_trend_line_break(self):
        """Check if price has broken through trend line"""
        if self.current_trend is None:
            return

        current_price = self.data.close[0]

        # Check uptrend line break
        if self.current_trend == 'up' and self.up_slope is not None and self.up_intercept is not None:
            line_value = self._calculate_line_value(self.up_slope, self.up_intercept, len(self.data) - 1)
            if line_value is not None:
                # Price below uptrend line = break
                if current_price < line_value * (1 - self.p.break_threshold):
                    self.lines.up_trend_break[0] = current_price * 0.99  # Slightly below price for visibility
                    return 'up_break'

        # Check downtrend line break
        elif self.current_trend == 'down' and self.down_slope is not None and self.down_intercept is not None:
            line_value = self._calculate_line_value(self.down_slope, self.down_intercept, len(self.data) - 1)
            if line_value is not None:
                # Price above downtrend line = break
                if current_price > line_value * (1 + self.p.break_threshold):
                    self.lines.down_trend_break[0] = current_price * 1.01  # Slightly above price for visibility
                    return 'down_break'

        # Reset break signals if no break
        self.lines.up_trend_break[0] = float('nan')
        self.lines.down_trend_break[0] = float('nan')
        return None

    def _update_uptrend_calculation(self, vcp_status, current_idx):
        """Update uptrend line calculation"""
        # Get current price point (use high for uptrend)
        price_point = self._get_price_point(for_high=True)

        # Add point to trend line
        self.uptrend_points.append((current_idx, price_point))

        # Keep only recent points for trend calculation
        if len(self.uptrend_points) > self.p.trend_line_period:
            self.uptrend_points.pop(0)

        # Calculate trend line if we have enough points
        if len(self.uptrend_points) >= 2:
            self.up_slope, self.up_intercept = self._calculate_trend_line(self.uptrend_points)

            # Validate slope is positive for uptrend
            if self.up_slope is not None and self.up_slope <= 0:
                self.up_slope = None
                self.up_intercept = None

    def _update_downtrend_calculation(self, vcp_status, current_idx):
        """Update downtrend line calculation"""
        # Get current price point (use low for downtrend)
        price_point = self._get_price_point(for_high=False)

        # Add point to trend line
        self.downtrend_points.append((current_idx, price_point))

        # Keep only recent points for trend calculation
        if len(self.downtrend_points) > self.p.trend_line_period:
            self.downtrend_points.pop(0)

        # Calculate trend line if we have enough points
        if len(self.downtrend_points) >= 2:
            self.down_slope, self.down_intercept = self._calculate_trend_line(self.downtrend_points)

            # Validate slope is negative for downtrend
            if self.down_slope is not None and self.down_slope >= 0:
                self.down_slope = None
                self.down_intercept = None

    def _detect_trend_change(self, vcp_status):
        """Detect if trend has changed"""
        if self.last_vcp_status is None:
            self.last_vcp_status = vcp_status
            return False

        # Check for trend change
        was_in_uptrend = self.last_vcp_status.get('in_uptrend', False)
        now_in_uptrend = vcp_status.get('in_uptrend', False)

        trend_changed = False

        if was_in_uptrend != now_in_uptrend:
            trend_changed = True
            self.current_trend = 'up' if now_in_uptrend else 'down'
            self.trend_start_idx = len(self.data) - 1

            # Clear opposite trend points and parameters
            if self.current_trend == 'up':
                self.downtrend_points = []
                self.down_slope = None
                self.down_intercept = None
            else:
                self.uptrend_points = []
                self.up_slope = None
                self.up_intercept = None

        self.last_vcp_status = vcp_status
        return trend_changed

    def next(self):
        current_idx = len(self.data) - 1

        # Get VCP status
        try:
            vcp_status = self.vcp.get_vcp_status()
            vcp_signal = self.vcp.lines.vcp_signal[0]
        except:
            # VCP indicator not ready
            return

        # Check if VCP pattern is strong enough
        if vcp_signal < self.p.min_vcp_score:
            # Clear lines if pattern is weak
            if self.current_trend is not None:
                self.current_trend = None
                self.uptrend_points = []
                self.downtrend_points = []
                self.up_slope = None
                self.up_intercept = None
                self.down_slope = None
                self.down_intercept = None
            return

        # Detect trend change
        self._detect_trend_change(vcp_status)

        # Only draw lines during VCP contraction
        if not vcp_status.get('in_contraction', False):
            # Clear trend lines when not in contraction
            if self.current_trend == 'up':
                self.up_slope = None
                self.up_intercept = None
            elif self.current_trend == 'down':
                self.down_slope = None
                self.down_intercept = None
            return

        # Update trend lines based on current trend
        if self.current_trend == 'up' or vcp_status.get('in_uptrend', False):
            if self.current_trend is None:
                self.current_trend = 'up'
                self.trend_start_idx = current_idx
            self._update_uptrend_calculation(vcp_status, current_idx)

        elif self.current_trend == 'down' or (not vcp_status.get('in_uptrend', True)):
            if self.current_trend is None:
                self.current_trend = 'down'
                self.trend_start_idx = current_idx
            self._update_downtrend_calculation(vcp_status, current_idx)

        # Update drawing
        self._update_trend_line_drawing()
        self._draw_support_resistance()

        # Check for trend line breaks
        self._check_trend_line_break()

        # Debug output
        if self.p.debug and self.current_trend:
            trend_info = self.get_trend_line_info()
            if 'current_value' in trend_info:
                print(f"Bar {current_idx}: {self.current_trend} trend line at {trend_info['current_value']:.2f}")

    def get_trend_line_info(self):
        """Get information about current trend lines"""
        current_idx = len(self.data) - 1

        info = {
            'current_trend': self.current_trend,
            'trend_start': self.trend_start_idx,
            'uptrend_points': len(self.uptrend_points),
            'downtrend_points': len(self.downtrend_points),
            'current_vcp_score': self.vcp.lines.vcp_signal[0] if hasattr(self.vcp, 'lines') else 0,
            'in_contraction': self.last_vcp_status.get('in_contraction', False) if self.last_vcp_status else False,
            'pattern_details': self.last_pattern_details,
        }

        # Calculate current trend line values if available
        if self.current_trend == 'up' and self.up_slope is not None and self.up_intercept is not None:
            current_value = self._calculate_line_value(self.up_slope, self.up_intercept, current_idx)
            if current_value is not None:
                info['current_value'] = current_value
                info['slope'] = self.up_slope
                info['intercept'] = self.up_intercept

        elif self.current_trend == 'down' and self.down_slope is not None and self.down_intercept is not None:
            current_value = self._calculate_line_value(self.down_slope, self.down_intercept, current_idx)
            if current_value is not None:
                info['current_value'] = current_value
                info['slope'] = self.down_slope
                info['intercept'] = self.down_intercept

        return info


# Simplified strategy example
class VCPTrendLineStrategy(bt.Strategy):
    params = (
        ('min_vcp_score', 75),
        ('break_threshold', 0.02),
    )

    def __init__(self):
        # Create VCP indicator on data2 (higher timeframe)
        self.vcp = VolatilityContractionPattern(self.data1)

        # Create trend lines indicator on main data
        self.trend_lines = VCPTrendLines(
            self.data0,
            vcp_indicator=self.vcp,
            min_vcp_score=self.p.min_vcp_score,
            break_threshold=self.p.break_threshold,
            debug=False,
        )

    def next(self):
        # Access trend line info
        trend_info = self.trend_lines.get_trend_line_info()

        # Check for trend line break signals
        if self.trend_lines.lines.up_trend_break[0] > 0:
            # Uptrend line broken - potential sell signal
            if self.position:
                self.close()
                if self.p.debug:
                    print(f"Uptrend broken at bar {len(self.data)-1}")

        elif self.trend_lines.lines.down_trend_break[0] > 0:
            # Downtrend line broken - potential buy signal
            if not self.position and trend_info.get('in_contraction', False):
                self.buy()
                if self.p.debug:
                    print(f"Downtrend broken at bar {len(self.data)-1}")

