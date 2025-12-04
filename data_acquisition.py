"""
Data Acquisition Module
Downloads and preprocesses market data from various sources
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os
from config import DATA_DIR, DEFAULT_START_DATE, DEFAULT_END_DATE


class DataAcquisition:
    """Class to handle market data acquisition and preprocessing"""
    
    def __init__(self, tickers, start_date=None, end_date=None):
        """
        Initialize DataAcquisition object
        
        Parameters:
        -----------
        tickers : list or str
            Stock ticker symbols
        start_date : str
            Start date in 'YYYY-MM-DD' format
        end_date : str
            End date in 'YYYY-MM-DD' format
        """
        self.tickers = [tickers] if isinstance(tickers, str) else tickers
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or DEFAULT_END_DATE
        self.data = {}
        
    def download_data(self, save_csv=True):
        """
        Download historical market data
        
        Parameters:
        -----------
        save_csv : bool
            Whether to save data to CSV files
            
        Returns:
        --------
        dict : Dictionary of DataFrames with ticker data
        """
        print(f"Downloading data for {len(self.tickers)} ticker(s)...")
        
        for ticker in self.tickers:
            try:
                print(f"  Fetching {ticker}...", end=' ')
                data = yf.download(ticker, start=self.start_date, 
                                 end=self.end_date, progress=False)
                
                if data.empty:
                    print(f"No data found for {ticker}")
                    continue
                
                # Clean column names
                data.columns = [col[0] if isinstance(col, tuple) else col 
                              for col in data.columns]
                
                self.data[ticker] = data
                
                if save_csv:
                    filepath = os.path.join(DATA_DIR, f'{ticker}_data.csv')
                    data.to_csv(filepath)
                
                print(f"✓ ({len(data)} rows)")
                
            except Exception as e:
                print(f"✗ Error: {str(e)}")
        
        return self.data
    
    def load_from_csv(self, ticker):
        """
        Load data from saved CSV file
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
            
        Returns:
        --------
        DataFrame : Historical data for the ticker
        """
        filepath = os.path.join(DATA_DIR, f'{ticker}_data.csv')
        if os.path.exists(filepath):
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
            self.data[ticker] = data
            return data
        else:
            raise FileNotFoundError(f"No data file found for {ticker}")
    
    def calculate_returns(self, price_column='Close'):
        """
        Calculate daily returns for all tickers
        
        Parameters:
        -----------
        price_column : str
            Column name to use for return calculation
            
        Returns:
        --------
        DataFrame : Daily returns for all tickers
        """
        returns = pd.DataFrame()
        
        for ticker, data in self.data.items():
            if price_column in data.columns:
                returns[ticker] = data[price_column].pct_change()
        
        return returns.dropna()
    
    def get_price_data(self, ticker, column='Close'):
        """
        Get price data for a specific ticker
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
        column : str
            Price column to retrieve
            
        Returns:
        --------
        Series : Price data
        """
        if ticker in self.data:
            return self.data[ticker][column]
        else:
            raise ValueError(f"No data found for {ticker}")
    
    def preprocess_for_modeling(self, ticker, column='Close'):
        """
        Preprocess data for time series modeling
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
        column : str
            Column to preprocess
            
        Returns:
        --------
        Series : Cleaned and prepared data
        """
        data = self.get_price_data(ticker, column)
        
        # Remove NaN values
        data = data.dropna()
        
        # Remove outliers (beyond 5 standard deviations)
        returns = data.pct_change().dropna()
        threshold = 5 * returns.std()
        outliers = (returns.abs() > threshold)
        
        if outliers.any():
            print(f"Removed {outliers.sum()} outliers from {ticker}")
            data = data[~outliers]
        
        return data
    
    def get_summary_statistics(self, ticker):
        """
        Get summary statistics for a ticker
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
            
        Returns:
        --------
        DataFrame : Summary statistics
        """
        if ticker not in self.data:
            raise ValueError(f"No data found for {ticker}")
        
        data = self.data[ticker]
        returns = data['Close'].pct_change().dropna()
        
        stats = {
            'Start Date': data.index[0],
            'End Date': data.index[-1],
            'Total Days': len(data),
            'Current Price': data['Close'].iloc[-1],
            'Price Change': data['Close'].iloc[-1] - data['Close'].iloc[0],
            'Percent Change': ((data['Close'].iloc[-1] / data['Close'].iloc[0]) - 1) * 100,
            'Average Daily Return': returns.mean() * 100,
            'Daily Volatility': returns.std() * 100,
            'Min Price': data['Close'].min(),
            'Max Price': data['Close'].max(),
            'Average Volume': data['Volume'].mean() if 'Volume' in data.columns else None
        }
        
        return pd.Series(stats)


if __name__ == "__main__":
    # Example usage
    tickers = ['SPY', 'AAPL', 'GS']
    da = DataAcquisition(tickers)
    data = da.download_data()
    
    print("\nSummary Statistics for SPY:")
    print(da.get_summary_statistics('SPY'))
    
    print("\nDaily Returns (first 5 rows):")
    returns = da.calculate_returns()
    print(returns.head())
