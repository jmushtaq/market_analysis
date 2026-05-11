import backtrader as bt
import backtrader.indicators as btind
import numpy as np


class RainbowEMAScore(bt.Indicator):
    """
    Rainbow EMA Alignment Score Indicator

    Analyzes the alignment of multiple EMAs (Rainbow indicators) and provides
    a score based on their trend alignment.

    Positive scores indicate uptrend, negative scores indicate downtrend.

    Scale is dynamic based on the number of EMA periods provided:
    - n EMAs: Scale from -(n-1) to +(n-1)
    Examples:
    - 6 EMAs: -5 to +5
    - 7 EMAs: -6 to +6
    - 8 EMAs: -7 to +7

    Score Definitions:
    +max: All EMAs aligned in perfect uptrend order (fastest > ... > slowest)
    +(max-1): All but fastest EMA aligned in uptrend order
    ... and so on down to +1
    -max: All EMAs aligned in perfect downtrend order (fastest < ... < slowest)

    0: No clear alignment pattern
    """

    lines = ('score', 'trend_strength')

    params = (
        ('periods', [8, 13, 21, 34, 55, 89]),  # EMA periods to analyze
        ('threshold', 0.001),  # Minimum difference threshold for "aligned"
        ('smooth_period', 3),  # Smoothing period for the score
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Rainbow EMA Score',
        plotymargin=0.1,
        # Will be set dynamically in __init__
    )

    plotlines = dict(
        score=dict(
            color='blue',
            linewidth=2,
            alpha=0.8,
        ),
        trend_strength=dict(
            color='green',
            linewidth=1,
            alpha=0.4,
            _plotskip=True,  # Hidden by default
        ),
    )

    def __init__(self):
        # Sort periods for proper ordering (fastest to slowest)
        self.periods = sorted(self.p.periods)

        if len(self.periods) < 2:
            raise ValueError("At least 2 EMA periods are required")

        # Determine max score based on number of periods
        self.max_score = len(self.periods) - 1

        # Set dynamic plot lines
        self.plotinfo.plothlines = list(range(-self.max_score, self.max_score + 1))
        self.plotinfo.plotname = f'Rainbow EMA Score ({-self.max_score} to {self.max_score})'

        # Store EMAs for easy access
        self.emas = {}

        # Create EMA indicators for each period
        for period in self.periods:
            ema = btind.ExponentialMovingAverage(
                self.data.close,
                period=period
            )
            self.emas[period] = ema

        # Smooth the score if requested
        if self.p.smooth_period > 1:
            self.smooth = btind.SimpleMovingAverage(
                self.lines.score,
                period=self.p.smooth_period
            )
        else:
            self.smooth = None

        # Add minimum period (wait for longest EMA)
        self.addminperiod(max(self.periods))

    def _check_alignment(self, ema_values, periods_to_check):
        """
        Check if the specified EMAs are aligned in uptrend or downtrend order.

        Returns:
            tuple: (is_aligned, is_uptrend)
        """
        if len(periods_to_check) < 2:
            return False, True

        # Check if all EMAs in the list are available
        for period in periods_to_check:
            if np.isnan(ema_values[period]):
                return False, True

        # Check uptrend (fast > slow)
        is_uptrend = True
        for i in range(len(periods_to_check) - 1):
            fast_period = periods_to_check[i]
            slow_period = periods_to_check[i + 1]

            if ema_values[fast_period] <= ema_values[slow_period] + self.p.threshold:
                is_uptrend = False
                break

        # Check downtrend (fast < slow)
        is_downtrend = True
        for i in range(len(periods_to_check) - 1):
            fast_period = periods_to_check[i]
            slow_period = periods_to_check[i + 1]

            if ema_values[fast_period] >= ema_values[slow_period] - self.p.threshold:
                is_downtrend = False
                break

        # Return results
        if is_uptrend:
            return True, True
        elif is_downtrend:
            return True, False
        else:
            return False, True

    def _calculate_score(self, ema_values):
        """
        Calculate alignment score based on EMA values.

        Returns:
            int: Score from -max_score to +max_score
        """
        # Start with all periods, then remove fastest one each time
        periods_to_check = list(self.periods)

        # Check from most EMAs to fewest EMAs
        for level in range(self.max_score, 0, -1):
            # Check alignment for current set of periods
            is_aligned, is_uptrend = self._check_alignment(ema_values, periods_to_check)

            if is_aligned:
                return level if is_uptrend else -level

            # Remove the fastest EMA for next check
            if len(periods_to_check) > 2:
                periods_to_check.pop(0)

        # No clear alignment
        return 0

    def _calculate_trend_strength(self, ema_values):
        """
        Calculate a normalized trend strength indicator (0 to 1).

        Returns:
            float: Trend strength from 0 to 1
        """
        if len(self.periods) < 2:
            return 0

        # Calculate the average slope between consecutive EMAs
        slopes = []
        for i in range(len(self.periods) - 1):
            fast = ema_values[self.periods[i]]
            slow = ema_values[self.periods[i + 1]]

            if not np.isnan(fast) and not np.isnan(slow):
                # Normalize by price to make it scale-independent
                slope = (fast - slow) / slow
                slopes.append(slope)

        if not slopes:
            return 0

        # Average slope (absolute value for strength)
        avg_slope = np.mean(np.abs(slopes))

        # Normalize to 0-1 range (clamp at 0.05 for reasonable scaling)
        strength = min(1.0, avg_slope / 0.05)

        return strength

    def next(self):
        # Wait for all EMAs to have values
        for period in self.periods:
            if np.isnan(self.emas[period][0]):
                self.lines.score[0] = float('nan')
                self.lines.trend_strength[0] = float('nan')
                return

        # Get current EMA values
        ema_values = {}
        for period in self.periods:
            ema_values[period] = self.emas[period][0]

        # Calculate score
        score = self._calculate_score(ema_values)

        # Calculate trend strength
        trend_strength = self._calculate_trend_strength(ema_values)

        # Set the lines
        self.lines.score[0] = score
        self.lines.trend_strength[0] = trend_strength

        # Color the score line based on value
        if score > 0:
            self.plotlines.score.color = 'green'
        elif score < 0:
            self.plotlines.score.color = 'red'
        else:
            self.plotlines.score.color = 'blue'

    def get_alignment_info(self):
        """
        Get detailed information about EMA alignment.

        Returns:
            dict: Detailed alignment information
        """
        # Get current EMA values
        ema_values = {}
        for period in self.periods:
            ema_values[period] = self.emas[period][0] if len(self.emas[period]) > 0 else float('nan')

        # Calculate which EMAs are aligned
        alignment_info = {
            'score': self.lines.score[0],
            'trend_strength': self.lines.trend_strength[0],
            'ema_values': ema_values,
            'aligned_groups': [],
            'trend': 'neutral',
            'max_score': self.max_score,
            'periods_used': self.periods,
        }

        # Check each possible group (from largest to smallest)
        periods_to_check = list(self.periods)

        for level in range(self.max_score, 0, -1):
            aligned, uptrend = self._check_alignment(ema_values, periods_to_check)
            if aligned:
                alignment_info['aligned_groups'].append({
                    'periods': list(periods_to_check),
                    'level': level,
                    'uptrend': uptrend
                })

            # Remove fastest EMA for next check
            if len(periods_to_check) > 2:
                periods_to_check.pop(0)

        # Determine overall trend
        score = alignment_info['score']
        if score > 0:
            alignment_info['trend'] = 'uptrend'
        elif score < 0:
            alignment_info['trend'] = 'downtrend'

        return alignment_info


class SimpleRainbowScore(bt.Indicator):
    """
    Simplified Rainbow EMA Score indicator.

    Provides a visual representation of EMA alignment with colored bars.
    Automatically adjusts scale based on included EMAs.
    """

    lines = ('score',)

    params = (
        ('periods', [8, 13, 21, 34, 55, 89]),
        ('bar_width', 0.8),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Rainbow Score',
        plotymargin=0.1,
        # Will be set dynamically
    )

    plotlines = dict(
        score=dict(
            _method='bar',  # Plot as bars
            width=0.8,
            alpha=0.7,
        ),
    )

    def __init__(self):
        # Sort periods
        self.periods = sorted(self.p.periods)
        self.max_score = len(self.periods) - 1

        # Set dynamic plot lines
        self.plotinfo.plothlines = [-self.max_score, 0, self.max_score]
        self.plotinfo.plotname = f'Rainbow Score ({-self.max_score} to {self.max_score})'

        # Store EMAs
        self.emas = {}
        for period in self.periods:
            self.emas[period] = btind.ExponentialMovingAverage(
                self.data.close,
                period=period
            )

        self.addminperiod(max(self.periods))

    def _get_score(self):
        """Calculate the alignment score."""
        # Check from most EMAs to fewest EMAs
        for level in range(self.max_score, 0, -1):
            # Get periods for this level (fastest to slowest)
            periods_to_check = self.periods[:level+1]

            # Check uptrend
            uptrend = True
            for i in range(len(periods_to_check) - 1):
                fast = self.emas[periods_to_check[i]][0]
                slow = self.emas[periods_to_check[i + 1]][0]

                if np.isnan(fast) or np.isnan(slow) or fast <= slow:
                    uptrend = False
                    break

            if uptrend:
                return level

            # Check downtrend
            downtrend = True
            for i in range(len(periods_to_check) - 1):
                fast = self.emas[periods_to_check[i]][0]
                slow = self.emas[periods_to_check[i + 1]][0]

                if np.isnan(fast) or np.isnan(slow) or fast >= slow:
                    downtrend = False
                    break

            if downtrend:
                return -level

        return 0

    def next(self):
        # Check if we have enough data
        for period in self.periods:
            if np.isnan(self.emas[period][0]):
                self.lines.score[0] = float('nan')
                return

        # Calculate and set score
        score = self._get_score()
        self.lines.score[0] = score

        # Color the bars
        if score > 0:
            self.plotlines.score.color = 'lime'
        elif score < 0:
            self.plotlines.score.color = 'red'
        else:
            self.plotlines.score.color = 'gray'


# Example usage demonstrating different configurations:
class RainbowEMAScoreExamples:
    """
    Examples of how to use the Rainbow EMA Score with different configurations
    """

    @staticmethod
    def example_6_emas(cerebro, data):
        """
        6 EMAs configuration (scale: -5 to +5)
        """
        # Create EMAs
        for period in [8, 13, 21, 34, 55, 89]:
            bt.ind.EMA(data, period=period, plotname=f'EMA_{period}')

        # Add rainbow score indicator
        indicator = RainbowEMAScore(
            data,
            periods=[8, 13, 21, 34, 55, 89],
            threshold=0.001,
            smooth_period=3,
        )
        cerebro.addindicator(indicator)
        return indicator

    @staticmethod
    def example_7_emas(cerebro, data):
        """
        7 EMAs configuration with EMA 5 (scale: -6 to +6)
        """
        # Create EMAs
        for period in [5, 8, 13, 21, 34, 55, 89]:
            bt.ind.EMA(data, period=period, plotname=f'EMA_{period}')

        # Add rainbow score indicator
        indicator = RainbowEMAScore(
            data,
            periods=[5, 8, 13, 21, 34, 55, 89],
            threshold=0.001,
            smooth_period=3,
        )
        cerebro.addindicator(indicator)
        return indicator

    @staticmethod
    def example_8_emas(cerebro, data):
        """
        8 EMAs configuration with EMA 3 and 5 (scale: -7 to +7)
        """
        # Create EMAs
        for period in [3, 5, 8, 13, 21, 34, 55, 89]:
            bt.ind.EMA(data, period=period, plotname=f'EMA_{period}')

        # Add rainbow score indicator
        indicator = RainbowEMAScore(
            data,
            periods=[3, 5, 8, 13, 21, 34, 55, 89],
            threshold=0.001,
            smooth_period=3,
        )
        cerebro.addindicator(indicator)
        return indicator

    @staticmethod
    def example_custom_emas(cerebro, data, periods):
        """
        Custom EMA configuration
        """
        # Create EMAs
        for period in periods:
            bt.ind.EMA(data, period=period, plotname=f'EMA_{period}')

        # Add rainbow score indicator
        indicator = RainbowEMAScore(
            data,
            periods=periods,
            threshold=0.001,
            smooth_period=3,
        )
        cerebro.addindicator(indicator)
        return indicator


# USAGE in your strategy:
"""
# In your strategy __init__ method:

# Option 1: Standard 6 EMAs (scale -5 to +5)
self.rainbow_6 = RainbowEMAScore(
    self.data0,
    periods=[8, 13, 21, 34, 55, 89],
)

# Option 2: 7 EMAs with EMA 5 (scale -6 to +6)
self.rainbow_7 = RainbowEMAScore(
    self.data0,
    periods=[5, 8, 13, 21, 34, 55, 89],
)

# Option 3: 8 EMAs with EMA 3 and 5 (scale -7 to +7)
self.rainbow_8 = RainbowEMAScore(
    self.data0,
    periods=[3, 5, 8, 13, 21, 34, 55, 89],
)

# Option 4: Custom EMA set - any combination you want!
self.rainbow_custom = RainbowEMAScore(
    self.data0,
    periods=[3, 5, 8, 13, 21, 34, 55, 89, 144],  # Added 144 EMA
)

# Option 5: Minimal setup
self.rainbow_mini = RainbowEMAScore(
    self.data0,
    periods=[8, 21, 55],  # Scale: -2 to +2
)

# Create your EMAs separately (optional, indicator creates its own)
# The indicator will automatically create EMAs for all periods you specify

# Trading logic
rainbow_info = self.rainbow_6.get_alignment_info()

# Strong uptrend signals
if rainbow_info['score'] >= rainbow_info['max_score'] - 1:
    print(f"Very strong uptrend: Score {rainbow_info['score']}/{rainbow_info['max_score']}")
    # Consider strong long positions

# Strong downtrend signals
elif rainbow_info['score'] <= -(rainbow_info['max_score'] - 1):
    print(f"Very strong downtrend: Score {rainbow_info['score']}/{rainbow_info['max_score']}")
    # Consider strong short positions

# The indicator will automatically:
# 1. Sort your periods (fastest to slowest)
# 2. Calculate the max score (n-1)
# 3. Adjust plot scale accordingly
# 4. Color the line based on trend direction
"""

