# To Test (copy from git clone https://github.com/backtrader2/backtrader) - samples and datas
python samples/data-pandas/data-pandas.py

created ipython startup --> ~/.ipython/profile_default/startup/init.py
from utils.ohlc_reader import (
    DefaultOhlcReader,
    get_df,
    #tz_convert,
    resample,
)

ipython (shell)
    df = get_df(symbol='AAPL')
    resample(df, '1H').tail(10)
    df.tail(20)

