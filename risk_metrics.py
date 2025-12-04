"""
Risk Metrics Module
Calculates various market risk metrics including volatility, drawdown, Sharpe ratio, VaR, etc.
"""

import pandas as pd
import numpy as np
from scipy import stats
from config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR, CONFIDENCE_LEVELS
from utils import annualize_return, annualize_volatility


class RiskMetrics:
    """Class to calculate various risk metrics for financial data"""
    
    def __init__(self, returns, prices=None, risk_free_rate=RISK_FREE_RATE):
        """
        Initialize RiskMetrics object
        
        Parameters:
        -----------
        returns : Series or DataFrame
            Daily returns data
        prices : Series or DataFrame
            Price data (optional, for some calculations)
        risk_free_rate : float
            Annual risk-free rate
        """
        self.returns = returns
        self.prices = prices
        self.risk_free_rate = risk_free_rate
        
    def calculate_volatility(self, annualized=True):
        """
        Calculate volatility (standard deviation of returns)
        
        Parameters:
        -----------
        annualized : bool
            Whether to annualize the volatility
            
        Returns:
        --------
        float or Series : Volatility
        """
        vol = self.returns.std()
        if annualized:
            vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
        return vol
    
    def calculate_sharpe_ratio(self, annualized=True):
        """
        Calculate Sharpe Ratio
        
        Parameters:
        -----------
        annualized : bool
            Whether to use annualized values
            
        Returns:
        --------
        float or Series : Sharpe ratio
        """
        if annualized:
            mean_return = annualize_return(self.returns, TRADING_DAYS_PER_YEAR)
            std_return = annualize_volatility(self.returns, TRADING_DAYS_PER_YEAR)
            return (mean_return - self.risk_free_rate) / std_return
        else:
            daily_rf = self.risk_free_rate / TRADING_DAYS_PER_YEAR
            return (self.returns.mean() - daily_rf) / self.returns.std()
    
    def calculate_sortino_ratio(self, annualized=True):
        """
        Calculate Sortino Ratio (uses downside deviation instead of total volatility)
        
        Parameters:
        -----------
        annualized : bool
            Whether to use annualized values
            
        Returns:
        --------
        float or Series : Sortino ratio
        """
        daily_rf = self.risk_free_rate / TRADING_DAYS_PER_YEAR
        downside_returns = self.returns[self.returns < daily_rf]
        downside_std = downside_returns.std()
        
        if annualized:
            mean_return = annualize_return(self.returns, TRADING_DAYS_PER_YEAR)
            downside_std = downside_std * np.sqrt(TRADING_DAYS_PER_YEAR)
            return (mean_return - self.risk_free_rate) / downside_std
        else:
            return (self.returns.mean() - daily_rf) / downside_std
    
    def calculate_maximum_drawdown(self):
        """
        Calculate Maximum Drawdown
        
        Returns:
        --------
        dict : Maximum drawdown metrics including percentage, start, and end dates
        """
        if self.prices is None:
            # Calculate from returns if prices not provided
            cumulative = (1 + self.returns).cumprod()
        else:
            cumulative = self.prices
        
        # Calculate running maximum
        running_max = cumulative.expanding().max()
        
        # Calculate drawdown
        drawdown = (cumulative - running_max) / running_max
        
        # Find maximum drawdown
        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        
        # Find peak before maximum drawdown
        peak_date = cumulative[:max_dd_date].idxmax()
        peak_value = cumulative.loc[peak_date]
        trough_value = cumulative.loc[max_dd_date]
        
        # Find recovery date (if recovered)
        recovery_date = None
        after_trough = cumulative[max_dd_date:]
        recovery_mask = after_trough >= peak_value
        if recovery_mask.any():
            recovery_date = after_trough[recovery_mask].index[0]
        
        return {
            'Max Drawdown (%)': max_dd * 100,
            'Peak Date': peak_date,
            'Trough Date': max_dd_date,
            'Recovery Date': recovery_date,
            'Peak Value': peak_value,
            'Trough Value': trough_value,
            'Drawdown Duration (days)': (max_dd_date - peak_date).days,
            'Recovery Duration (days)': (recovery_date - max_dd_date).days if recovery_date else None,
            'Drawdown Series': drawdown
        }
    
    def calculate_var(self, confidence_level=0.95, method='historical'):
        """
        Calculate Value at Risk (VaR)
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95%)
        method : str
            'historical' or 'parametric'
            
        Returns:
        --------
        float : VaR value
        """
        if method == 'historical':
            return np.percentile(self.returns, (1 - confidence_level) * 100)
        elif method == 'parametric':
            mean = self.returns.mean()
            std = self.returns.std()
            z_score = stats.norm.ppf(1 - confidence_level)
            return mean + z_score * std
        else:
            raise ValueError("Method must be 'historical' or 'parametric'")
    
    def calculate_cvar(self, confidence_level=0.95):
        """
        Calculate Conditional Value at Risk (CVaR) / Expected Shortfall
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95%)
            
        Returns:
        --------
        float : CVaR value
        """
        var = self.calculate_var(confidence_level, method='historical')
        return self.returns[self.returns <= var].mean()
    
    def calculate_beta(self, market_returns):
        """
        Calculate Beta relative to market returns
        
        Parameters:
        -----------
        market_returns : Series
            Market (benchmark) returns
            
        Returns:
        --------
        float : Beta value
        """
        covariance = np.cov(self.returns, market_returns)[0][1]
        market_variance = np.var(market_returns)
        return covariance / market_variance
    
    def calculate_information_ratio(self, benchmark_returns):
        """
        Calculate Information Ratio
        
        Parameters:
        -----------
        benchmark_returns : Series
            Benchmark returns
            
        Returns:
        --------
        float : Information ratio
        """
        active_returns = self.returns - benchmark_returns
        tracking_error = active_returns.std()
        return active_returns.mean() / tracking_error * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    def calculate_calmar_ratio(self):
        """
        Calculate Calmar Ratio (annualized return / maximum drawdown)
        
        Returns:
        --------
        float : Calmar ratio
        """
        ann_return = annualize_return(self.returns, TRADING_DAYS_PER_YEAR)
        max_dd = abs(self.calculate_maximum_drawdown()['Max Drawdown (%)'] / 100)
        return ann_return / max_dd if max_dd != 0 else np.inf
    
    def calculate_skewness(self):
        """
        Calculate skewness of returns
        
        Returns:
        --------
        float : Skewness
        """
        return self.returns.skew()
    
    def calculate_kurtosis(self):
        """
        Calculate excess kurtosis of returns
        
        Returns:
        --------
        float : Excess kurtosis
        """
        return self.returns.kurtosis()
    
    def calculate_rolling_volatility(self, window=30):
        """
        Calculate rolling volatility
        
        Parameters:
        -----------
        window : int
            Rolling window size
            
        Returns:
        --------
        Series : Rolling volatility
        """
        return self.returns.rolling(window=window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    def calculate_rolling_sharpe(self, window=60):
        """
        Calculate rolling Sharpe ratio
        
        Parameters:
        -----------
        window : int
            Rolling window size
            
        Returns:
        --------
        Series : Rolling Sharpe ratio
        """
        daily_rf = self.risk_free_rate / TRADING_DAYS_PER_YEAR
        rolling_mean = self.returns.rolling(window=window).mean()
        rolling_std = self.returns.rolling(window=window).std()
        return (rolling_mean - daily_rf) / rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    def get_comprehensive_risk_report(self):
        """
        Generate comprehensive risk metrics report
        
        Returns:
        --------
        dict : Dictionary of all risk metrics
        """
        max_dd = self.calculate_maximum_drawdown()
        
        report = {
            'Return Metrics': {
                'Mean Daily Return (%)': self.returns.mean() * 100,
                'Annualized Return (%)': annualize_return(self.returns, TRADING_DAYS_PER_YEAR) * 100,
                'Cumulative Return (%)': ((1 + self.returns).prod() - 1) * 100,
            },
            'Risk Metrics': {
                'Daily Volatility (%)': self.returns.std() * 100,
                'Annualized Volatility (%)': self.calculate_volatility(annualized=True) * 100,
                'Maximum Drawdown (%)': max_dd['Max Drawdown (%)'],
                'Downside Deviation (%)': self.returns[self.returns < 0].std() * 100,
            },
            'Risk-Adjusted Metrics': {
                'Sharpe Ratio': self.calculate_sharpe_ratio(),
                'Sortino Ratio': self.calculate_sortino_ratio(),
                'Calmar Ratio': self.calculate_calmar_ratio(),
            },
            'VaR Metrics': {
                'VaR 95% (Historical)': self.calculate_var(0.95, 'historical') * 100,
                'VaR 99% (Historical)': self.calculate_var(0.99, 'historical') * 100,
                'CVaR 95%': self.calculate_cvar(0.95) * 100,
                'CVaR 99%': self.calculate_cvar(0.99) * 100,
            },
            'Distribution Metrics': {
                'Skewness': self.calculate_skewness(),
                'Excess Kurtosis': self.calculate_kurtosis(),
                'Best Day Return (%)': self.returns.max() * 100,
                'Worst Day Return (%)': self.returns.min() * 100,
            },
            'Drawdown Details': {
                'Peak Date': max_dd['Peak Date'],
                'Trough Date': max_dd['Trough Date'],
                'Recovery Date': max_dd['Recovery Date'],
                'Drawdown Duration (days)': max_dd['Drawdown Duration (days)'],
            }
        }
        
        return report


if __name__ == "__main__":
    # Example usage
    from data_acquisition import DataAcquisition
    
    # Get sample data
    da = DataAcquisition(['SPY'])
    data = da.download_data()
    returns = da.calculate_returns()
    prices = da.get_price_data('SPY', 'Close')
    
    # Calculate risk metrics
    risk = RiskMetrics(returns['SPY'], prices)
    report = risk.get_comprehensive_risk_report()
    
    # Print report
    print("\n" + "="*60)
    print("COMPREHENSIVE RISK REPORT - SPY")
    print("="*60)
    
    for category, metrics in report.items():
        print(f"\n{category}:")
        print("-" * 40)
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {metric:<30} : {value:>12.4f}")
            else:
                print(f"  {metric:<30} : {value}")
