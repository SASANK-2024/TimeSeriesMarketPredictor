"""
Visualization Module
Comprehensive visualization tools for market data, risk metrics, and forecasts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from config import FIGSIZE_DEFAULT, FIGSIZE_LARGE, DPI, STYLE, OUTPUT_DIR

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class Visualizer:
    """Class for creating market analysis visualizations"""
    
    def __init__(self, output_dir=OUTPUT_DIR):
        """
        Initialize Visualizer
        
        Parameters:
        -----------
        output_dir : str
            Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_price_history(self, data, ticker, figsize=FIGSIZE_DEFAULT, 
                          save=False, filename=None):
        """
        Plot price history with volume
        
        Parameters:
        -----------
        data : DataFrame
            OHLCV data
        ticker : str
            Ticker symbol
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Price plot
        ax1.plot(data.index, data['Close'], label='Close Price', linewidth=2)
        ax1.fill_between(data.index, data['Low'], data['High'], 
                        alpha=0.3, label='High-Low Range')
        ax1.set_title(f'{ticker} - Price History', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Volume plot
        colors = ['g' if data['Close'].iloc[i] >= data['Open'].iloc[i] 
                 else 'r' for i in range(len(data))]
        ax2.bar(data.index, data['Volume'], color=colors, alpha=0.5)
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'{ticker}_price_history.png')
        
        return fig
    
    def plot_returns_distribution(self, returns, ticker, figsize=FIGSIZE_DEFAULT,
                                 save=False, filename=None):
        """
        Plot returns distribution with statistics
        
        Parameters:
        -----------
        returns : Series
            Daily returns
        ticker : str
            Ticker symbol
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        axes[0].hist(returns * 100, bins=50, alpha=0.7, edgecolor='black')
        axes[0].axvline(returns.mean() * 100, color='r', linestyle='--', 
                       linewidth=2, label=f'Mean: {returns.mean()*100:.2f}%')
        axes[0].set_title(f'{ticker} - Returns Distribution', fontweight='bold')
        axes[0].set_xlabel('Daily Return (%)')
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats as sp_stats
        sp_stats.probplot(returns, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'{ticker}_returns_distribution.png')
        
        return fig
    
    def plot_drawdown(self, drawdown_series, max_dd_info, ticker,
                     figsize=FIGSIZE_DEFAULT, save=False, filename=None):
        """
        Plot drawdown analysis
        
        Parameters:
        -----------
        drawdown_series : Series
            Drawdown series
        max_dd_info : dict
            Maximum drawdown information
        ticker : str
            Ticker symbol
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot drawdown
        ax.fill_between(drawdown_series.index, drawdown_series * 100, 0,
                       alpha=0.5, color='red', label='Drawdown')
        ax.plot(drawdown_series.index, drawdown_series * 100, 
               color='darkred', linewidth=1)
        
        # Mark maximum drawdown period
        peak_date = max_dd_info['Peak Date']
        trough_date = max_dd_info['Trough Date']
        recovery_date = max_dd_info['Recovery Date']
        
        ax.axvline(peak_date, color='green', linestyle='--', 
                  label=f'Peak: {peak_date.strftime("%Y-%m-%d")}')
        ax.axvline(trough_date, color='red', linestyle='--',
                  label=f'Trough: {trough_date.strftime("%Y-%m-%d")}')
        if recovery_date:
            ax.axvline(recovery_date, color='blue', linestyle='--',
                      label=f'Recovery: {recovery_date.strftime("%Y-%m-%d")}')
        
        ax.set_title(f'{ticker} - Drawdown Analysis\n'
                    f'Max Drawdown: {max_dd_info["Max Drawdown (%)"]:.2f}%',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.legend(loc='lower left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'{ticker}_drawdown.png')
        
        return fig
    
    def plot_rolling_metrics(self, returns, window=60, figsize=FIGSIZE_LARGE,
                           save=False, filename=None):
        """
        Plot rolling risk metrics
        
        Parameters:
        -----------
        returns : Series
            Daily returns
        window : int
            Rolling window size
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        from risk_metrics import RiskMetrics
        
        risk = RiskMetrics(returns)
        rolling_vol = risk.calculate_rolling_volatility(window)
        rolling_sharpe = risk.calculate_rolling_sharpe(window)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Rolling volatility
        ax1.plot(rolling_vol.index, rolling_vol * 100, linewidth=2, color='orange')
        ax1.fill_between(rolling_vol.index, rolling_vol * 100, alpha=0.3, color='orange')
        ax1.set_title(f'{window}-Day Rolling Volatility', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Annualized Volatility (%)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Rolling Sharpe ratio
        ax2.plot(rolling_sharpe.index, rolling_sharpe, linewidth=2, color='green')
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.fill_between(rolling_sharpe.index, rolling_sharpe, 0, 
                        where=(rolling_sharpe >= 0), alpha=0.3, color='green',
                        label='Positive Sharpe')
        ax2.fill_between(rolling_sharpe.index, rolling_sharpe, 0,
                        where=(rolling_sharpe < 0), alpha=0.3, color='red',
                        label='Negative Sharpe')
        ax2.set_title(f'{window}-Day Rolling Sharpe Ratio', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Sharpe Ratio', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'rolling_metrics_{window}d.png')
        
        return fig
    
    def plot_forecast_comparison(self, actual, arima_forecast, lstm_forecast,
                                ticker, figsize=FIGSIZE_LARGE, save=False, 
                                filename=None):
        """
        Compare ARIMA and LSTM forecasts
        
        Parameters:
        -----------
        actual : Series
            Actual prices
        arima_forecast : array
            ARIMA predictions
        lstm_forecast : array
            LSTM predictions
        ticker : str
            Ticker symbol
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot historical data
        split_point = len(actual) - len(arima_forecast)
        ax.plot(actual.index[:split_point], actual.values[:split_point],
               label='Historical', linewidth=2, color='blue')
        
        # Plot actual test data
        test_dates = actual.index[split_point:]
        ax.plot(test_dates, actual.values[split_point:],
               label='Actual', linewidth=2, color='black', linestyle='--')
        
        # Plot forecasts
        ax.plot(test_dates, arima_forecast,
               label='ARIMA Forecast', linewidth=2, color='red', alpha=0.7)
        ax.plot(test_dates, lstm_forecast,
               label='LSTM Forecast', linewidth=2, color='green', alpha=0.7)
        
        ax.set_title(f'{ticker} - Forecast Comparison', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'{ticker}_forecast_comparison.png')
        
        return fig
    
    def plot_forecast_with_confidence(self, historical, forecast_df, ticker,
                                     figsize=FIGSIZE_DEFAULT, save=False,
                                     filename=None):
        """
        Plot forecast with confidence intervals
        
        Parameters:
        -----------
        historical : Series
            Historical prices
        forecast_df : DataFrame
            Forecast with confidence intervals (mean, lower, upper)
        ticker : str
            Ticker symbol
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot historical data
        ax.plot(historical.index, historical.values, 
               label='Historical', linewidth=2, color='blue')
        
        # Create forecast dates
        last_date = historical.index[-1]
        forecast_dates = pd.date_range(start=last_date, periods=len(forecast_df)+1)[1:]
        
        # Plot forecast
        ax.plot(forecast_dates, forecast_df['mean'], 
               label='Forecast', linewidth=2, color='red')
        
        # Plot confidence intervals
        ax.fill_between(forecast_dates, 
                       forecast_df['mean_ci_lower'],
                       forecast_df['mean_ci_upper'],
                       alpha=0.3, color='red', label='95% Confidence Interval')
        
        ax.set_title(f'{ticker} - Forecast with Confidence Intervals',
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or f'{ticker}_forecast_confidence.png')
        
        return fig
    
    def plot_correlation_matrix(self, returns_df, figsize=(12, 10),
                               save=False, filename=None):
        """
        Plot correlation matrix heatmap
        
        Parameters:
        -----------
        returns_df : DataFrame
            Returns for multiple assets
        figsize : tuple
            Figure size
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        corr_matrix = returns_df.corr()
        
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax)
        
        ax.set_title('Asset Returns Correlation Matrix', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            self._save_figure(fig, filename or 'correlation_matrix.png')
        
        return fig
    
    def create_interactive_dashboard(self, data, ticker, save=False, 
                                    filename=None):
        """
        Create interactive Plotly dashboard
        
        Parameters:
        -----------
        data : DataFrame
            OHLCV data
        ticker : str
            Ticker symbol
        save : bool
            Whether to save the plot
        filename : str
            Filename for saving
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(f'{ticker} - Price', 'Volume', 'Daily Returns'),
            row_heights=[0.5, 0.2, 0.3]
        )
        
        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='Price'
            ),
            row=1, col=1
        )
        
        # Volume bars
        colors = ['green' if data['Close'].iloc[i] >= data['Open'].iloc[i]
                 else 'red' for i in range(len(data))]
        fig.add_trace(
            go.Bar(x=data.index, y=data['Volume'], name='Volume',
                  marker_color=colors),
            row=2, col=1
        )
        
        # Returns
        returns = data['Close'].pct_change() * 100
        fig.add_trace(
            go.Scatter(x=data.index, y=returns, name='Returns (%)',
                      line=dict(color='blue', width=1)),
            row=3, col=1
        )
        
        # Update layout
        fig.update_layout(
            title=f'{ticker} - Interactive Dashboard',
            xaxis3_title='Date',
            yaxis1_title='Price ($)',
            yaxis2_title='Volume',
            yaxis3_title='Returns (%)',
            height=900,
            showlegend=False,
            hovermode='x unified'
        )
        
        fig.update_xaxes(rangeslider_visible=False)
        
        if save:
            filepath = os.path.join(self.output_dir, 
                                   filename or f'{ticker}_dashboard.html')
            fig.write_html(filepath)
            print(f"Interactive dashboard saved to: {filepath}")
        
        return fig
    
    def _save_figure(self, fig, filename):
        """
        Save figure to output directory
        
        Parameters:
        -----------
        fig : matplotlib figure
            Figure to save
        filename : str
            Filename
        """
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=DPI, bbox_inches='tight')
        print(f"Plot saved to: {filepath}")
        plt.close(fig)


if __name__ == "__main__":
    # Example usage
    from data_acquisition import DataAcquisition
    
    # Get sample data
    da = DataAcquisition(['SPY', 'AAPL'])
    data = da.download_data()
    
    # Initialize visualizer
    viz = Visualizer()
    
    # Plot price history
    viz.plot_price_history(data['SPY'], 'SPY', save=True)
    
    # Plot returns distribution
    returns = da.calculate_returns()
    viz.plot_returns_distribution(returns['SPY'], 'SPY', save=True)
    
    # Plot correlation matrix
    viz.plot_correlation_matrix(returns, save=True)
    
    # Create interactive dashboard
    viz.create_interactive_dashboard(data['SPY'], 'SPY', save=True)
    
    print("\nVisualization examples completed!")
