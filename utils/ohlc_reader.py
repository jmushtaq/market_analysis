import pandas as pd
import numpy as np

from datetime import datetime, date, timedelta, timezone
from dateutil.relativedelta import relativedelta

import sys
import os
import pytz

import logging
logger = logging.getLogger()
logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s',
                                         level=logging.INFO, stream=sys.stdout)
logger.setLevel(logging.INFO)


def get_df(symbol='AAPL', start='2022-01-01', end='2022-12-31'):
    return DefaultOhlcReader(symbol=symbol, start=start, end=end).create()
    
def tz_convert(dt, tz=pytz.UTC):
    """
        tz_perth = pytz.timezone('Australia/Perth')
        tz_UTC = pytz.UTC

        tz_convert(dt, tz=tz_perth):
    """
    try:
        #import ipdb; ipdb.set_trace()
        if isinstance(dt, str):
            return pd.Timestamp(dt).tz_localize(tz=tz)
        elif isinstance(dt, datetime.datetime):
            return pd.Timestamp(dt) if dt.tzinfo==tz else pd.Timestamp(dt).tz_localize(tz=tz)
        elif dt.tzinfo:
            if dt.tzinfo == tz:
                return dt
            else:
                return dt.tz_convert(tz=tz) if isinstance(dt, pd.Timestamp) else pd.Timestamp(dt).tz_convert(tz=tz)
        else:
            return dt.tz_localize(tz=tz) if isinstance(dt, pd.Timestamp) else pd.Timestamp(dt).tz_localize(tz=tz)
    except Exception as e:
        raise 'Error converting date to timezone - {}'.format(e)


def resample(df, freq, cur_date=None, closed=None, label=None, include_date=False, ohlcv=True):
    """
    Returns resample dataframe. Truncates to cur_date, if given
    """
    if not ohlcv:
        how = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'openAsk': 'first',
            'openBid': 'first',
            'highAsk': 'max',
            'highBid': 'max',
            'lowAsk': 'min',
            'lowBid': 'min',
            'closeAsk': 'last',
            'closeBid': 'last',
            'complete': np.any
        }
    else:
        how = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'barCount': 'sum',
            'wap': 'mean',
        }


    #import ipdb; ipdb.set_trace()
    # label='right' and closed='right' ensure that index at right is not truncated
    #df = df.resample(freq, how=how, label='right', closed='right')
    #df = df.resample(freq, how=how, closed=closed, label=label) # closed and label required for plot function (axis indexing)
    if include_date:
        how.update({'date': 'min'})
        if 'date' not in df.columns:
            df.insert(0, 'date', range(len(df)))

    try:
        df = df.resample(freq, closed=closed, label=label).agg(how) # closed and label required for plot function (axis indexing)

        col_order = pd.Index(how.keys())
        df =  df.reindex(columns=col_order)
    except Exception as e:
        #import ipdb; ipdb.set_trace()
        raise e

    return df.dropna() if not cur_date else df[:cur_date].dropna()


class DefaultOhlcReader():
    '''
    Return dataframe of OHLC prices for the period, with appended:
    1. sigma,
    2. interest rate, and
    3. talib columns

    ohlc = DefaultOhlcReader(symbol='AAPL', start='2022-06-28', end='2022-07-31')
    ohlc_df = ohlc.create()

    chain = DefaultChainGenerator(ohlc_df, symbol='AAPL')
    chain_df = chain.create()
    '''
    #def __init__(self, symbol, start='2022-06-28', end='2023-02-28', iv_premium=0.0, ohlc_basedir='utils/ibkr/data/STK/15_mins', irate_basedir='utils/iex/data'):
    _repo_basedir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def __init__(self, symbol, start='2022-01-01', end='2022-12-31', iv_premium=0.0, ohlc_basedir=None, irate_basedir=None, ohlc_only=True):
        if ohlc_basedir is None:
            ohlc_basedir = os.path.join(self._repo_basedir, 'data', 'ibkr', 'STK', '15_mins')
        if irate_basedir is None:
            irate_basedir = os.path.join(self._repo_basedir, 'utils', 'iex', 'data')
        self.symbol = symbol
        self.start = pd.to_datetime(start)
        self.end = pd.to_datetime(end)
        self.ohlc_basedir = ohlc_basedir
        self.irate_basedir = irate_basedir
        self.iv_premium = iv_premium
        self.ohlc_only = ohlc_only

    def create(self):
        ''' Creates the irates file for US, to retrieve the interest rates to add to option chain
        '''
        file_list = self.get_ohlc_files()
        res = []
        for filename in file_list:
            #import ipdb; ipdb.set_trace()
            # Get underlying close price
            df = pd.read_csv(filename, parse_dates=['date'])

            # clean bad rows
            df = df.drop(df[df.date=='date'].index)
            df = df.apply(pd.to_numeric)
            #df['date'] = pd.to_datetime(df.date.dt.date)

            try:
                df.date = pd.to_datetime(df.date)
            except Exception as e:
                import ipdb; ipdb.set_trace()
                pass


            df.set_index('date', inplace=True)
            res.append(df)

        # combine all to a single df
        df = pd.concat(res)

        # truncate end_date - still need history for sigma calc
        df = df[df.index<=self.end]

        if not self.ohlc_only:
            #import ipdb; ipdb.set_trace()
            df['symbol'] = self.symbol
            #df['sigma'] = df.close.pct_change().rolling(21).std()*(252**0.5)

            #df['iv'] = df.sigma
            df['sigma'] = df.close.pct_change().rolling(21).std()*(252**0.5) * (1 + self.iv_premium/100)

            # IV rank gauges the current level of IV relative to the range of IVs over the past 52-weeks.
            # historical volatility rank (in place of IV Rank). x[-1] --> is current row value [IV Rank = (current IV - 52 week IV low) / (52 week IV high - 52 week IV low)]
            df['sigma_rank'] = df.sigma.rolling(252).apply(lambda x: int((x[-1] - x.min()) / (x.max() - x.min()) * 100))

            # IV percentile calculates the percentage of days in the past 52-weeks in which IV was lower than the current value.
            # [IV Percentile = (# days when IV was lower than current IV) / 252]
            df['sigma_perc'] = df.sigma.rolling(252).apply(lambda x: int(len(x[x < x[-1]]) / 252 * 100))

            # Merge - add interest rate (Query the closest datetime index)
            irates_df = self.get_irates_df()
            df = pd.merge_asof(left=df, right=irates_df, right_index=True, left_index=True, direction='nearest', tolerance=pd.Timedelta('7 days'))

        return df[df.index>=self.start]

    def get_irates_df(self):
        ''' Reads the irates file for US, to retrieve the interest rates to add to option chain

        '''
        #import ipdb; ipdb.set_trace()
        rates_df =  pd.read_csv(f'{self.irate_basedir}/TREASURY_RATES/treasury_rates_2020-2023.csv', parse_dates=['date'], index_col='date')
        rates_df.rename(columns={'value':'irate'}, inplace=True)
        rates_df.sort_index(inplace=True)

        return rates_df['irate']

    def get_ohlc_files(self) -> list:
        ''' Reads the ohlc files for a given symbol, to retrieve the underlying (close) price to add to option chain

        '''
        def in_range(file):
            #import ipdb; ipdb.set_trace()
            year = int(file.split('/')[-1].split('_')[2].split('.')[0])
            symbol = file.split('/')[-1].split('_')[0]
            size = os.path.getsize(file)
            return year >= self.start.year-2 and year <= self.end.year and size>10000 and symbol==self.symbol

        file_list = []
        # start year -1 n for loop because we need extra points to compute sigma
        for year in range(self.start.year-2, self.end.year+1):
            #import ipdb; ipdb.set_trace()
            path = f'{self.ohlc_basedir}/SPY_{year}'
            file_list += [f'{path}/{file}' for file in os.listdir(path) if file.endswith('.csv') and in_range(f'{path}/{file}')]
            #print(len(file_list))

        file_list.sort()
        return file_list


