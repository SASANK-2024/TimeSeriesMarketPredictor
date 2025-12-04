"""
Utility functions for the Market Risk Analytics System
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os


def annualize_return(returns, periods_per_year=252):
    """
    Annualize returns
    
    Parameters:
    -----------
    returns : Series or float
        Period returns
    periods_per_year : int
        Number of periods in a year
        
    Returns:
    --------
    float : Annualized return
    """
    if isinstance(returns, pd.Series):
        compound_growth = (1 + returns).prod()
        n_periods = len(returns)
        return compound_growth ** (periods_per_year / n_periods) - 1
    else:
        return (1 + returns) ** periods_per_year - 1


def annualize_volatility(returns, periods_per_year=252):
    """
    Annualize volatility
    
    Parameters:
    -----------
    returns : Series
        Period returns
    periods_per_year : int
        Number of periods in a year
        
    Returns:
    --------
    float : Annualized volatility
    """
    return returns.std() * np.sqrt(periods_per_year)


def calculate_cumulative_returns(returns):
    """
    Calculate cumulative returns
    
    Parameters:
    -----------
    returns : Series
        Daily returns
        
    Returns:
    --------
    Series : Cumulative returns
    """
    return (1 + returns).cumprod() - 1


def create_lagged_features(data, lags):
    """
    Create lagged features for time series modeling
    
    Parameters:
    -----------
    data : Series
        Time series data
    lags : int or list
        Number of lags or list of lag values
        
    Returns:
    --------
    DataFrame : Data with lagged features
    """
    df = pd.DataFrame(data)
    df.columns = ['value']
    
    if isinstance(lags, int):
        lags = range(1, lags + 1)
    
    for lag in lags:
        df[f'lag_{lag}'] = df['value'].shift(lag)
    
    return df.dropna()


def calculate_rolling_metrics(data, window=30):
    """
    Calculate rolling statistics
    
    Parameters:
    -----------
    data : Series
        Time series data
    window : int
        Rolling window size
        
    Returns:
    --------
    DataFrame : Rolling statistics
    """
    df = pd.DataFrame(index=data.index)
    df['value'] = data
    df['rolling_mean'] = data.rolling(window=window).mean()
    df['rolling_std'] = data.rolling(window=window).std()
    df['rolling_min'] = data.rolling(window=window).min()
    df['rolling_max'] = data.rolling(window=window).max()
    
    return df


def mean_absolute_percentage_error(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE)
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    float : MAPE value
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def root_mean_squared_error(y_true, y_pred):
    """
    Calculate Root Mean Squared Error (RMSE)
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    float : RMSE value
    """
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))


def direction_accuracy(y_true, y_pred):
    """
    Calculate directional accuracy (percentage of correct direction predictions)
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    float : Direction accuracy percentage
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    true_direction = np.diff(y_true) > 0
    pred_direction = np.diff(y_pred) > 0
    
    return np.mean(true_direction == pred_direction) * 100


def save_results_to_excel(results_dict, filename, sheet_names=None):
    """
    Save multiple DataFrames to Excel file with separate sheets
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with sheet names as keys and DataFrames as values
    filename : str
        Output filename
    sheet_names : list
        Custom sheet names (optional)
    """
    from config import REPORTS_DIR
    
    filepath = os.path.join(REPORTS_DIR, filename)
    
    with pd.ExcelWriter(filepath, engine='xlsxwriter') as writer:
        for sheet_name, df in results_dict.items():
            df.to_excel(writer, sheet_name=sheet_name)
    
    print(f"Results saved to: {filepath}")
    return filepath


def format_percentage(value, decimals=2):
    """Format value as percentage"""
    return f"{value:.{decimals}f}%"


def format_currency(value, symbol='$', decimals=2):
    """Format value as currency"""
    return f"{symbol}{value:,.{decimals}f}"


def print_section_header(title, width=80):
    """Print formatted section header"""
    print("\n" + "=" * width)
    print(f"{title:^{width}}")
    print("=" * width)


def print_metrics_table(metrics_dict, title=None):
    """
    Print metrics in a formatted table
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary of metric names and values
    title : str
        Optional title for the table
    """
    if title:
        print_section_header(title)
    
    max_key_len = max(len(str(k)) for k in metrics_dict.keys())
    
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            print(f"{key:<{max_key_len}} : {value:>12.4f}")
        else:
            print(f"{key:<{max_key_len}} : {value:>12}")


def get_timestamp():
    """Get formatted timestamp for filenames"""
    return datetime.now().strftime('%Y%m%d_%H%M%S')
