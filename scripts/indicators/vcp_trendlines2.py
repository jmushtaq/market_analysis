import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class VCPTrendLines(bt.Indicator):
    """
    Trend Lines based on VCP Contraction Patterns

    Draws trend lines ONLY during VCP contraction periods and extends them
    to the right for a given number of bars.
    """

    lines = (
        'up_trend_line',    # Upper trend line for uptrend VCP
        'down_trend_line',  # Lower trend line for downtrend VCP
        'support_line',     # Support line (for uptrend)
        'resistance_line',  # Resistance line (for downtrend)
        'vcp_zone',        # Shows VCP contraction zone (0 or 1)
    )

    params = (
        ('vcp_indicator', None),        # Reference to VCP indicator
        ('extend_bars', 50),           # Number of bars to extend trend lines after contraction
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
            _skipnan=True,
        ),
        down_trend_line=dict(
            _name='Down Trend',
            color='red',
            linewidth=2,
            linestyle='--',
            _skipnan=True,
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
        vcp_zone=dict(
            _name='VCP Zone',
            color='yellow',
            linewidth=0,
            _plotskip=True,  # Hide by default
            alpha=0.3,
            _method='bar',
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
        self.uptrend_points = []
        self.downtrend_points = []

        # Current trend line parameters
        self.up_slope = None
        self.up_intercept = None
        self.up_start_idx = None

        self.down_slope = None
        self.down_intercept = None
        self.down_start_idx = None

        # VCP contraction tracking
        self.in_contraction = False
        self.contraction_start = None
        self.contraction_end = None
        self.extension_end = None  # When to stop extending lines

        # Current trend state
        self.current_trend = None
        self.last_vcp_status = None

        # Pattern tracking
        self.pattern_details = None
        self.last_contraction_price_points = []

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
            return float('nan')
        return slope * idx + intercept

    def _clear_all_lines(self):
        """Clear all trend lines"""
        self.lines.up_trend_line[0] = float('nan')
        self.lines.down_trend_line[0] = float('nan')
        self.lines.support_line[0] = float('nan')
        self.lines.resistance_line[0] = float('nan')

    def _update_vcp_zone_marker(self, in_zone):
        """Update VCP zone marker for visualization"""
        self.lines.vcp_zone[0] = 1 if in_zone else 0

    def _start_contraction_period(self, current_idx):
        """Start a new VCP contraction period"""
        self.in_contraction = True
        self.contraction_start = current_idx
        self.contraction_end = None
        self.extension_end = None

        # Clear previous contraction points
        self.last_contraction_price_points = []

        if self.p.debug:
            print(f"VCP contraction started at bar {current_idx}")

    def _end_contraction_period(self, current_idx):
        """End the current VCP contraction period"""
        if not self.in_contraction:
            return

        self.contraction_end = current_idx
        self.extension_end = current_idx + self.p.extend_bars

        if self.p.debug:
            print(f"VCP contraction ended at bar {current_idx}, extending to bar {self.extension_end}")

    def _is_in_extension_period(self, current_idx):
        """Check if we're in the extension period after contraction"""
        if self.extension_end is None:
            return False
        return current_idx <= self.extension_end

    def _update_uptrend_calculation(self, current_idx):
        """Update uptrend line calculation during contraction"""
        # Get current price point (use high for uptrend)
        price_point = self._get_price_point(for_high=True)

        # Store point for this contraction
        self.last_contraction_price_points.append((current_idx, price_point))

        # Keep only points from current contraction
        if self.contraction_start is not None:
            self.last_contraction_price_points = [
                p for p in self.last_contraction_price_points
                if p[0] >= self.contraction_start
            ]

        # We need at least 2 points in current contraction to calculate trend line
        if len(self.last_contraction_price_points) >= 2:
            self.up_slope, self.up_intercept = self._calculate_trend_line(self.last_contraction_price_points)
            self.up_start_idx = self.contraction_start

            # Validate slope is positive for uptrend
            if self.up_slope is not None and self.up_slope <= 0:
                self.up_slope = None
                self.up_intercept = None
                self.up_start_idx = None

    def _update_downtrend_calculation(self, current_idx):
        """Update downtrend line calculation during contraction"""
        # Get current price point (use low for downtrend)
        price_point = self._get_price_point(for_high=False)

        # Store point for this contraction
        self.last_contraction_price_points.append((current_idx, price_point))

        # Keep only points from current contraction
        if self.contraction_start is not None:
            self.last_contraction_price_points = [
                p for p in self.last_contraction_price_points
                if p[0] >= self.contraction_start
            ]

        # We need at least 2 points in current contraction to calculate trend line
        if len(self.last_contraction_price_points) >= 2:
            self.down_slope, self.down_intercept = self._calculate_trend_line(self.last_contraction_price_points)
            self.down_start_idx = self.contraction_start

            # Validate slope is negative for downtrend
            if self.down_slope is not None and self.down_slope >= 0:
                self.down_slope = None
                self.down_intercept = None
                self.down_start_idx = None

    def _draw_uptrend_line(self, current_idx):
        """Draw uptrend line if we're in contraction or extension period"""
        if self.up_slope is None or self.up_intercept is None:
            self.lines.up_trend_line[0] = float('nan')
            return

        # Only draw if we're in contraction or extension period
        should_draw = False

        if self.in_contraction:
            # In contraction - always draw
            should_draw = True
        elif self._is_in_extension_period(current_idx):
            # In extension period after contraction
            should_draw = True

            # Also draw for previous bars in the extension period
            if self.contraction_end is not None:
                start_draw = max(self.contraction_end, current_idx - 20)
                for i in range(current_idx - start_draw + 1):
                    idx = current_idx - i
                    if idx >= start_draw:
                        value = self._calculate_line_value(self.up_slope, self.up_intercept, idx)
                        self.lines.up_trend_line[-i] = value

        if should_draw:
            value = self._calculate_line_value(self.up_slope, self.up_intercept, current_idx)
            self.lines.up_trend_line[0] = value

            # Also draw for some past bars in the contraction
            if self.contraction_start is not None:
                lookback = min(20, current_idx - self.contraction_start)
                for i in range(lookback + 1):
                    idx = current_idx - i
                    if idx >= self.contraction_start:
                        value = self._calculate_line_value(self.up_slope, self.up_intercept, idx)
                        self.lines.up_trend_line[-i] = value
        else:
            self.lines.up_trend_line[0] = float('nan')

    def _draw_downtrend_line(self, current_idx):
        """Draw downtrend line if we're in contraction or extension period"""
        if self.down_slope is None or self.down_intercept is None:
            self.lines.down_trend_line[0] = float('nan')
            return

        # Only draw if we're in contraction or extension period
        should_draw = False

        if self.in_contraction:
            # In contraction - always draw
            should_draw = True
        elif self._is_in_extension_period(current_idx):
            # In extension period after contraction
            should_draw = True

            # Also draw for previous bars in the extension period
            if self.contraction_end is not None:
                start_draw = max(self.contraction_end, current_idx - 20)
                for i in range(current_idx - start_draw + 1):
                    idx = current_idx - i
                    if idx >= start_draw:
                        value = self._calculate_line_value(self.down_slope, self.down_intercept, idx)
                        self.lines.down_trend_line[-i] = value

        if should_draw:
            value = self._calculate_line_value(self.down_slope, self.down_intercept, current_idx)
            self.lines.down_trend_line[0] = value

            # Also draw for some past bars in the contraction
            if self.contraction_start is not None:
                lookback = min(20, current_idx - self.contraction_start)
                for i in range(lookback + 1):
                    idx = current_idx - i
                    if idx >= self.contraction_start:
                        value = self._calculate_line_value(self.down_slope, self.down_intercept, idx)
                        self.lines.down_trend_line[-i] = value
        else:
            self.lines.down_trend_line[0] = float('nan')

    def _draw_support_resistance(self):
        """Draw support/resistance lines only during contraction/extension"""
        if not hasattr(self.vcp, 'get_pattern_details'):
            return

        pattern_details = self.vcp.get_pattern_details()
        self.pattern_details = pattern_details

        if pattern_details is None:
            self.lines.support_line[0] = float('nan')
            self.lines.resistance_line[0] = float('nan')
            return

        # Only draw if we're in contraction or extension
        if not (self.in_contraction or self._is_in_extension_period(len(self.data) - 1)):
            self.lines.support_line[0] = float('nan')
            self.lines.resistance_line[0] = float('nan')
            return

        # Draw support line (for uptrend)
        if self.current_trend == 'up' and 'pattern_low' in pattern_details and pattern_details['pattern_low']:
            support_price = pattern_details['pattern_low']
            self.lines.support_line[0] = support_price

            # Draw for contraction period
            if self.contraction_start is not None:
                current_idx = len(self.data) - 1
                start_idx = max(self.contraction_start, current_idx - 20)
                for i in range(current_idx - start_idx + 1):
                    self.lines.support_line[-i] = support_price
        else:
            self.lines.support_line[0] = float('nan')

        # Draw resistance line (for downtrend)
        if self.current_trend == 'down' and 'pattern_high' in pattern_details and pattern_details['pattern_high']:
            resistance_price = pattern_details['pattern_high']
            self.lines.resistance_line[0] = resistance_price

            # Draw for contraction period
            if self.contraction_start is not None:
                current_idx = len(self.data) - 1
                start_idx = max(self.contraction_start, current_idx - 20)
                for i in range(current_idx - start_idx + 1):
                    self.lines.resistance_line[-i] = resistance_price
        else:
            self.lines.resistance_line[0] = float('nan')

    def _detect_trend_change(self, vcp_status):
        """Detect if trend has changed"""
        if self.last_vcp_status is None:
            self.last_vcp_status = vcp_status
            return False

        # Check for trend change
        was_in_uptrend = self.last_vcp_status.get('in_uptrend', False)
        now_in_uptrend = vcp_status.get('in_uptrend', False)

        if was_in_uptrend != now_in_uptrend:
            self.current_trend = 'up' if now_in_uptrend else 'down'
            self.last_vcp_status = vcp_status

            # Reset contraction tracking on trend change
            self.in_contraction = False
            self.contraction_start = None
            self.contraction_end = None
            self.extension_end = None
            self.up_slope = None
            self.up_intercept = None
            self.down_slope = None
            self.down_intercept = None
            self.last_contraction_price_points = []

            if self.p.debug:
                print(f"Trend changed to {self.current_trend} at bar {len(self.data)-1}")

            return True

        self.last_vcp_status = vcp_status
        return False

    def next(self):
        current_idx = len(self.data) - 1

        # Get VCP status
        try:
            vcp_status = self.vcp.get_vcp_status()
            vcp_signal = self.vcp.lines.vcp_signal[0]
        except:
            # VCP indicator not ready
            self._clear_all_lines()
            self._update_vcp_zone_marker(False)
            return

        # Check if VCP pattern is strong enough
        if vcp_signal < self.p.min_vcp_score:
            self._clear_all_lines()
            self._update_vcp_zone_marker(False)
            if self.in_contraction:
                self._end_contraction_period(current_idx)
                self.in_contraction = False
            return

        # Detect trend change
        self._detect_trend_change(vcp_status)

        # Check if we're in VCP contraction
        in_vcp_contraction = vcp_status.get('in_contraction', False)

        # Update VCP zone marker
        self._update_vcp_zone_marker(in_vcp_contraction or self._is_in_extension_period(current_idx))

        # Handle contraction start/end
        if in_vcp_contraction and not self.in_contraction:
            # Starting new contraction
            self._start_contraction_period(current_idx)
            self.in_contraction = True
            self.last_contraction_price_points = []

        elif not in_vcp_contraction and self.in_contraction:
            # Ending contraction
            self._end_contraction_period(current_idx)
            self.in_contraction = False

        elif in_vcp_contraction and self.in_contraction and self._is_in_extension_period(current_idx):
            # Still in contraction, but extension period might have passed
            # Reset extension end since we're still in contraction
            self.extension_end = current_idx + self.p.extend_bars

        # Update trend line calculations if in contraction
        if self.in_contraction:
            if self.current_trend == 'up' or vcp_status.get('in_uptrend', False):
                self._update_uptrend_calculation(current_idx)
                # Clear downtrend during uptrend
                self.down_slope = None
                self.down_intercept = None
            else:
                self._update_downtrend_calculation(current_idx)
                # Clear uptrend during downtrend
                self.up_slope = None
                self.up_intercept = None

        # Draw trend lines (only if in contraction or extension)
        if self.in_contraction or self._is_in_extension_period(current_idx):
            if self.current_trend == 'up' or vcp_status.get('in_uptrend', False):
                self._draw_uptrend_line(current_idx)
                self.lines.down_trend_line[0] = float('nan')
            else:
                self._draw_downtrend_line(current_idx)
                self.lines.up_trend_line[0] = float('nan')

            # Draw support/resistance
            self._draw_support_resistance()
        else:
            # Not in contraction or extension - clear all lines
            self._clear_all_lines()
            # Clear trend line parameters
            if not self.in_contraction:
                self.up_slope = None
                self.up_intercept = None
                self.down_slope = None
                self.down_intercept = None
                self.last_contraction_price_points = []

        # Debug output
        if self.p.debug and (self.in_contraction or self._is_in_extension_period(current_idx)):
            if self.current_trend == 'up' and self.up_slope is not None:
                value = self._calculate_line_value(self.up_slope, self.up_intercept, current_idx)
                print(f"Bar {current_idx}: Uptrend line at {value:.2f}, in_contraction={self.in_contraction}")
            elif self.current_trend == 'down' and self.down_slope is not None:
                value = self._calculate_line_value(self.down_slope, self.down_intercept, current_idx)
                print(f"Bar {current_idx}: Downtrend line at {value:.2f}, in_contraction={self.in_contraction}")

    def get_trend_line_info(self):
        """Get information about current trend lines"""
        current_idx = len(self.data) - 1

        info = {
            'current_trend': self.current_trend,
            'in_contraction': self.in_contraction,
            'in_extension': self._is_in_extension_period(current_idx),
            'contraction_start': self.contraction_start,
            'contraction_end': self.contraction_end,
            'extension_end': self.extension_end,
            'current_vcp_score': self.vcp.lines.vcp_signal[0] if hasattr(self.vcp, 'lines') else 0,
            'pattern_details': self.pattern_details,
        }

        # Calculate current trend line values if available
        if self.current_trend == 'up' and self.up_slope is not None and self.up_intercept is not None:
            current_value = self._calculate_line_value(self.up_slope, self.up_intercept, current_idx)
            if not np.isnan(current_value):
                info['current_value'] = current_value
                info['slope'] = self.up_slope
                info['intercept'] = self.up_intercept

        elif self.current_trend == 'down' and self.down_slope is not None and self.down_intercept is not None:
            current_value = self._calculate_line_value(self.down_slope, self.down_intercept, current_idx)
            if not np.isnan(current_value):
                info['current_value'] = current_value
                info['slope'] = self.down_slope
                info['intercept'] = self.down_intercept

        return info

