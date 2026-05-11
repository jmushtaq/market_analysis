import backtrader as bt
import backtrader.talib as talib


class DualDataStochRSI(bt.Indicator):
    """
    Dual Stochastic RSI for TWO data feeds (different timeframes)
    Requires TWO data feeds to be passed
    """
    lines = ('stoch1_k', 'stoch1_d', 'stoch2_k', 'stoch2_d')

    params = (
        ('stoch1_period', 14),           # Period for first data feed
        ('stoch2_period', 14),           # Period for second data feed
        ('fastk_period', 3),             # %K period for both
        ('fastd_period', 3),             # %D period for both
        ('plot_stoch1_k', True),         # Plot first data %K line
        ('plot_stoch1_d', True),         # Plot first data %D line
        ('plot_stoch2_k', True),         # Plot second data %K line
        ('plot_stoch2_d', True),         # Plot second data %D line
    )

    plotinfo = dict(
        plot=True,
        subplot=True,
        plotname='Dual Data StochRSI',
        plotlinelabels=True,
        plotymargin=0.1,
        plothlines=[20, 50, 80],
        plotyticks=[0, 20, 50, 80, 100],
    )

    plotlines = dict(
        stoch1_k=dict(
            _name='TF1 %K',
            color='cyan',
            linewidth=1,
            alpha=0.8,
            #_plotskip=self.p.plot_stoch1_k,
        ),
        stoch1_d=dict(
            _name='TF1 %D',
            color='blue',
            linewidth=1,
            linestyle='--',
            alpha=0.8,
            #_plotskip=self.p.plot_stoch1_d,
        ),
        stoch2_k=dict(
            _name='TF2 %K',
            color='orange',
            linewidth=1.5,
            alpha=0.8,
            #_plotskip=self.p.plot_stoch2_k,
        ),
        stoch2_d=dict(
            _name='TF2 %D',
            color='red',
            linewidth=1.5,
            linestyle='--',
            alpha=0.8,
            #_plotskip=lambda self: not self.p.plot_stoch2_d,
        ),
    )

    def __init__(self):
        self.plotlines.stoch1_k._plotskip = self.p.plot_stoch1_k
        self.plotlines.stoch1_d._plotskip = self.p.plot_stoch1_d
        self.plotlines.stoch2_k._plotskip = self.p.plot_stoch2_k
        self.plotlines.stoch2_d._plotskip = self.p.plot_stoch2_d
        # self.data0 is the first data feed, self.data1 is the second
        # Calculate Stochastic RSI on first data feed
        self.stoch1 = talib.STOCHRSI(
            self.data0.close,
            timeperiod=self.p.stoch1_period,
            fastk_period=self.p.fastk_period,
            fastd_period=self.p.fastd_period,
        )

        # Calculate Stochastic RSI on second data feed
        self.stoch2 = talib.STOCHRSI(
            self.data1.close,
            timeperiod=self.p.stoch2_period,
            fastk_period=self.p.fastk_period,
            fastd_period=self.p.fastd_period,
        )

    def next(self):
        self.lines.stoch1_k[0] = self.stoch1.fastk[0]
        self.lines.stoch1_d[0] = self.stoch1.fastd[0]
        self.lines.stoch2_k[0] = self.stoch2.fastk[0]
        self.lines.stoch2_d[0] = self.stoch2.fastd[0]
