import backtrader as bt
import backtrader.indicators as btind
import numpy as np

class MarketPhaseSimple(bt.Indicator):
    """
    Simple Market Phase Indicator that actually works
    """

    lines = ('phase',)

    params = (
        ('fast_period', 10),
        ('medium_period', 20),
        ('slow_period', 50),
        ('contraction_threshold', 0.015),
        ('expansion_threshold', 0.03),
        ('plot_histogram', True),
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Market Phase',
        plothlines=[0, 1, 2, 3],
        plotyticks=[0, 1, 2, 3],
    )

    def __init__(self):
        # Create EMAs
        self.ema_fast = btind.EMA(self.data.close, period=self.p.fast_period)
        self.ema_medium = btind.EMA(self.data.close, period=self.p.medium_period)
        self.ema_slow = btind.EMA(self.data.close, period=self.p.slow_period)

        # Add minimum period
        self.addminperiod(max(self.p.fast_period, self.p.medium_period, self.p.slow_period))

        # Set plot method based on histogram parameter
        if self.p.plot_histogram:
            self.plotlines.phase._method = 'bar'

    def next(self):
        # Get EMA values
        fast = self.ema_fast[0]
        medium = self.ema_medium[0]
        slow = self.ema_slow[0]

        # Skip if missing data
        if any(np.isnan([fast, medium, slow])):
            self.lines.phase[0] = 0
            return

        # Calculate spread between EMAs
        max_val = max(fast, medium, slow)
        min_val = min(fast, medium, slow)
        avg_val = (fast + medium + slow) / 3.0

        if avg_val != 0:
            spread = (max_val - min_val) / avg_val
        else:
            spread = 0

        # Check alignment
        uptrend = fast > medium > slow
        downtrend = fast < medium < slow

        # Determine phase
        if spread < self.p.contraction_threshold:  # Contraction
            self.lines.phase[0] = 0
        elif spread < self.p.expansion_threshold:  # Expansion
            self.lines.phase[0] = 1
        else:  # High spread
            if uptrend:
                self.lines.phase[0] = 2  # Uptrend
            elif downtrend:
                self.lines.phase[0] = 3  # Downtrend
            else:
                self.lines.phase[0] = 1  # Expansion without clear trend

