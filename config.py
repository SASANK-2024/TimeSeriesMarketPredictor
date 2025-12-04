"""
Configuration file for Market Risk Analytics System
"""

import os
from datetime import datetime, timedelta

# Project Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# Create directories if they don't exist
for directory in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Data Configuration
DEFAULT_START_DATE = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')  # 5 years
DEFAULT_END_DATE = datetime.now().strftime('%Y-%m-%d')
DEFAULT_TICKERS = ['SPY', 'AAPL', 'MSFT', 'JPM', 'GS', '^VIX']

# Risk Metrics Configuration
RISK_FREE_RATE = 0.04  # 4% annual risk-free rate
TRADING_DAYS_PER_YEAR = 252
CONFIDENCE_LEVELS = [0.95, 0.99]  # For VaR calculations

# Forecasting Configuration
ARIMA_DEFAULT_ORDER = (5, 1, 0)  # (p, d, q)
ARIMA_SEASONAL_ORDER = (1, 1, 1, 5)  # (P, D, Q, s)
FORECAST_HORIZON = 30  # days

# LSTM Configuration
LSTM_LOOKBACK = 60  # 60 days of historical data
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_VALIDATION_SPLIT = 0.2
LSTM_UNITS = [50, 50]  # Two LSTM layers with 50 units each

# Visualization Configuration
FIGSIZE_DEFAULT = (14, 7)
FIGSIZE_LARGE = (16, 10)
DPI = 100
STYLE = 'seaborn-v0_8-darkgrid'
