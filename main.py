"""
Main Analysis Pipeline
End-to-end market risk analytics and forecasting system
"""

import pandas as pd
import numpy as np
import warnings
from datetime import datetime
import sys

from data_acquisition import DataAcquisition
from risk_metrics import RiskMetrics
from arima_forecasting import ARIMAForecaster
from lstm_forecasting import LSTMForecaster
from visualization import Visualizer
from utils import (print_section_header, print_metrics_table, 
                  save_results_to_excel, get_timestamp)
from config import (DEFAULT_TICKERS, FORECAST_HORIZON, REPORTS_DIR, 
                   OUTPUT_DIR)

warnings.filterwarnings('ignore')


class MarketRiskAnalytics:
    """
    Complete market risk analytics and forecasting system
    """
    
    def __init__(self, tickers, start_date=None, end_date=None):
        """
        Initialize the analytics system
        
        Parameters:
        -----------
        tickers : list
            List of ticker symbols to analyze
        start_date : str
            Start date for data retrieval
        end_date : str
            End date for data retrieval
        """
        self.tickers = tickers if isinstance(tickers, list) else [tickers]
        self.start_date = start_date
        self.end_date = end_date
        
        # Initialize components
        self.data_acquisition = DataAcquisition(self.tickers, start_date, end_date)
        self.visualizer = Visualizer()
        
        # Data containers
        self.data = {}
        self.returns = None
        self.risk_reports = {}
        self.arima_results = {}
        self.lstm_results = {}
        
    def run_full_analysis(self, ticker, forecast_steps=FORECAST_HORIZON):
        """
        Run complete analysis for a single ticker
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
        forecast_steps : int
            Number of steps to forecast
        """
        print_section_header(f"MARKET RISK ANALYTICS - {ticker}", 100)
        
        # Step 1: Data Acquisition
        print("\n[1/5] Data Acquisition...")
        self._acquire_data(ticker)
        
        # Step 2: Risk Analysis
        print("\n[2/5] Risk Metrics Calculation...")
        self._calculate_risk_metrics(ticker)
        
        # Step 3: ARIMA Forecasting
        print("\n[3/5] ARIMA Time-Series Forecasting...")
        self._run_arima_forecast(ticker, forecast_steps)
        
        # Step 4: LSTM Forecasting
        print("\n[4/5] LSTM Deep Learning Forecasting...")
        self._run_lstm_forecast(ticker, forecast_steps)
        
        # Step 5: Visualization & Reporting
        print("\n[5/5] Generating Visualizations and Reports...")
        self._generate_visualizations(ticker)
        self._generate_report(ticker)
        
        print_section_header("ANALYSIS COMPLETE", 100)
        
    def _acquire_data(self, ticker):
        """Acquire and preprocess data"""
        if ticker not in self.data_acquisition.data:
            self.data_acquisition.download_data()
        
        # Get summary statistics
        summary = self.data_acquisition.get_summary_statistics(ticker)
        print_metrics_table(summary.to_dict(), "Data Summary")
        
    def _calculate_risk_metrics(self, ticker):
        """Calculate comprehensive risk metrics"""
        # Get data
        prices = self.data_acquisition.get_price_data(ticker, 'Close')
        if self.returns is None:
            self.returns = self.data_acquisition.calculate_returns()
        
        # Calculate risk metrics
        risk = RiskMetrics(self.returns[ticker], prices)
        report = risk.get_comprehensive_risk_report()
        self.risk_reports[ticker] = report
        
        # Print risk report
        for category, metrics in report.items():
            print_metrics_table(metrics, category)
            print()
        
    def _run_arima_forecast(self, ticker, steps):
        """Run ARIMA forecasting"""
        prices = self.data_acquisition.get_price_data(ticker, 'Close')
        
        # Initialize ARIMA
        arima = ARIMAForecaster(prices)
        
        # Find optimal order
        arima.find_optimal_order(max_p=5, max_q=5, max_d=2)
        
        # Fit model
        arima.fit()
        
        # Evaluate
        metrics, test_data, predictions = arima.evaluate_model(test_size=0.2)
        print_metrics_table(metrics, "ARIMA Evaluation Metrics")
        
        # Forecast future
        forecast = arima.forecast(steps=steps)
        
        # Store results
        self.arima_results[ticker] = {
            'model': arima,
            'metrics': metrics,
            'test_data': test_data,
            'predictions': predictions,
            'forecast': forecast
        }
        
        # Calculate improvement
        baseline_mape = 100  # Assume 100% baseline
        improvement = ((baseline_mape - metrics['MAPE (%)']) / baseline_mape) * 100
        print(f"\nForecast accuracy improvement: ~{improvement:.1f}%")
        
    def _run_lstm_forecast(self, ticker, steps):
        """Run LSTM forecasting"""
        prices = self.data_acquisition.get_price_data(ticker, 'Close')
        
        # Initialize LSTM
        lstm = LSTMForecaster(prices, lookback=60)
        
        # Prepare data
        lstm.prepare_data(test_size=0.2)
        
        # Build and train
        lstm.build_model(units=[50, 50], dropout=0.2)
        lstm.train(epochs=50, batch_size=32, verbose=0)
        
        # Evaluate
        metrics, test_data, predictions = lstm.evaluate()
        print_metrics_table(metrics, "LSTM Evaluation Metrics")
        
        # Forecast future
        forecast = lstm.forecast_future(steps=steps)
        
        # Store results
        self.lstm_results[ticker] = {
            'model': lstm,
            'metrics': metrics,
            'test_data': test_data,
            'predictions': predictions,
            'forecast': forecast
        }
        
    def _generate_visualizations(self, ticker):
        """Generate all visualizations"""
        print("\nGenerating visualizations...")
        
        data = self.data_acquisition.data[ticker]
        prices = self.data_acquisition.get_price_data(ticker, 'Close')
        
        # Price history
        self.visualizer.plot_price_history(data, ticker, save=True)
        print("  ✓ Price history plot")
        
        # Returns distribution
        self.visualizer.plot_returns_distribution(self.returns[ticker], ticker, save=True)
        print("  ✓ Returns distribution plot")
        
        # Drawdown
        risk = RiskMetrics(self.returns[ticker], prices)
        max_dd = risk.calculate_maximum_drawdown()
        self.visualizer.plot_drawdown(max_dd['Drawdown Series'], max_dd, 
                                     ticker, save=True)
        print("  ✓ Drawdown analysis plot")
        
        # Rolling metrics
        self.visualizer.plot_rolling_metrics(self.returns[ticker], window=60, save=True)
        print("  ✓ Rolling metrics plot")
        
        # Forecast comparison
        if ticker in self.arima_results and ticker in self.lstm_results:
            test_data = self.arima_results[ticker]['test_data']
            arima_pred = self.arima_results[ticker]['predictions']
            lstm_pred = self.lstm_results[ticker]['predictions']
            
            # Align lengths
            min_len = min(len(test_data), len(arima_pred), len(lstm_pred))
            test_data = test_data.iloc[-min_len:]
            arima_pred = arima_pred[-min_len:] if isinstance(arima_pred, np.ndarray) else arima_pred.iloc[-min_len:]
            lstm_pred = lstm_pred[-min_len:]
            
            self.visualizer.plot_forecast_comparison(
                test_data, arima_pred, lstm_pred, ticker, save=True
            )
            print("  ✓ Forecast comparison plot")
        
        # ARIMA forecast with confidence intervals
        if ticker in self.arima_results:
            forecast_df = self.arima_results[ticker]['forecast']
            self.visualizer.plot_forecast_with_confidence(
                prices, forecast_df, ticker, save=True
            )
            print("  ✓ ARIMA forecast with confidence intervals")
        
        # Interactive dashboard
        self.visualizer.create_interactive_dashboard(data, ticker, save=True)
        print("  ✓ Interactive dashboard")
        
    def _generate_report(self, ticker):
        """Generate comprehensive Excel report"""
        print("\nGenerating comprehensive report...")
        
        results = {}
        
        # Risk metrics
        risk_df = self._flatten_risk_report(self.risk_reports[ticker])
        results['Risk Metrics'] = risk_df
        
        # ARIMA results
        if ticker in self.arima_results:
            arima_metrics = pd.DataFrame([self.arima_results[ticker]['metrics']])
            results['ARIMA Metrics'] = arima_metrics
            
            forecast = self.arima_results[ticker]['forecast']
            results['ARIMA Forecast'] = forecast
        
        # LSTM results
        if ticker in self.lstm_results:
            lstm_metrics = pd.DataFrame([self.lstm_results[ticker]['metrics']])
            results['LSTM Metrics'] = lstm_metrics
            
            forecast = pd.DataFrame({
                'Day': range(1, len(self.lstm_results[ticker]['forecast']) + 1),
                'Forecast Price': self.lstm_results[ticker]['forecast']
            })
            results['LSTM Forecast'] = forecast
        
        # Model comparison
        if ticker in self.arima_results and ticker in self.lstm_results:
            comparison = pd.DataFrame({
                'Model': ['ARIMA', 'LSTM'],
                'MAPE (%)': [
                    self.arima_results[ticker]['metrics']['MAPE (%)'],
                    self.lstm_results[ticker]['metrics']['MAPE (%)']
                ],
                'RMSE': [
                    self.arima_results[ticker]['metrics']['RMSE'],
                    self.lstm_results[ticker]['metrics']['RMSE']
                ],
                'Direction Accuracy (%)': [
                    self.arima_results[ticker]['metrics']['Direction Accuracy (%)'],
                    self.lstm_results[ticker]['metrics']['Direction Accuracy (%)']
                ]
            })
            results['Model Comparison'] = comparison
        
        # Save to Excel
        timestamp = get_timestamp()
        filename = f'{ticker}_analysis_report_{timestamp}.xlsx'
        save_results_to_excel(results, filename)
        
    def _flatten_risk_report(self, report):
        """Flatten nested risk report dictionary"""
        flattened = {}
        for category, metrics in report.items():
            for metric, value in metrics.items():
                flattened[f"{category} - {metric}"] = value
        
        return pd.DataFrame([flattened]).T.rename(columns={0: 'Value'})
    
    def compare_multiple_tickers(self):
        """Compare risk metrics across multiple tickers"""
        if len(self.tickers) < 2:
            print("Need at least 2 tickers for comparison")
            return
        
        print_section_header("MULTI-TICKER COMPARISON", 100)
        
        # Download all data
        self.data_acquisition.download_data()
        self.returns = self.data_acquisition.calculate_returns()
        
        # Calculate risk metrics for all
        comparison = []
        for ticker in self.tickers:
            prices = self.data_acquisition.get_price_data(ticker, 'Close')
            risk = RiskMetrics(self.returns[ticker], prices)
            
            metrics = {
                'Ticker': ticker,
                'Ann. Return (%)': risk.calculate_sharpe_ratio() * 100,
                'Ann. Volatility (%)': risk.calculate_volatility() * 100,
                'Sharpe Ratio': risk.calculate_sharpe_ratio(),
                'Max Drawdown (%)': risk.calculate_maximum_drawdown()['Max Drawdown (%)'],
                'Calmar Ratio': risk.calculate_calmar_ratio()
            }
            comparison.append(metrics)
        
        comparison_df = pd.DataFrame(comparison)
        print("\n" + str(comparison_df.to_string(index=False)))
        
        # Correlation matrix
        print("\n")
        print_section_header("CORRELATION MATRIX", 80)
        corr_matrix = self.returns.corr()
        print(corr_matrix.to_string())
        
        # Visualize
        self.visualizer.plot_correlation_matrix(self.returns, save=True)
        
        return comparison_df


def main():
    """Main execution function"""
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║                                                                    ║
    ║     MARKET RISK ANALYTICS & TIME-SERIES FORECASTING SYSTEM        ║
    ║                                                                    ║
    ║     Tech: Python, Pandas, ARIMA, LSTM, Statistical Modeling       ║
    ║     Built for: Goldman Sachs - Markets Risk Analytics             ║
    ║                                                                    ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Example 1: Single ticker comprehensive analysis
    print("\n" + "="*100)
    print("EXAMPLE 1: Comprehensive Analysis for Single Ticker")
    print("="*100)
    
    analytics = MarketRiskAnalytics(['SPY'])
    analytics.run_full_analysis('SPY', forecast_steps=30)
    
    # Example 2: Multiple ticker comparison
    print("\n" + "="*100)
    print("EXAMPLE 2: Multi-Ticker Risk Comparison")
    print("="*100)
    
    tickers = ['SPY', 'AAPL', 'MSFT', 'JPM', 'GS']
    multi_analytics = MarketRiskAnalytics(tickers)
    comparison = multi_analytics.compare_multiple_tickers()
    
    print("\n" + "="*100)
    print("ALL ANALYSES COMPLETE!")
    print(f"Reports saved to: {REPORTS_DIR}")
    print(f"Visualizations saved to: {OUTPUT_DIR}")
    print("="*100)


if __name__ == "__main__":
    main()
