# Example Analysis Notebook
# Market Risk Analytics - Interactive Examples

"""
This file provides example usage for each component of the system.
Run sections individually to understand each module.
"""

# ============================================================================
# SETUP
# ============================================================================

import warnings
warnings.filterwarnings('ignore')

from data_acquisition import DataAcquisition
from risk_metrics import RiskMetrics
from arima_forecasting import ARIMAForecaster, compare_arima_models
from lstm_forecasting import LSTMForecaster, compare_lstm_architectures
from visualization import Visualizer
from utils import print_section_header, print_metrics_table

# ============================================================================
# EXAMPLE 1: Basic Data Acquisition
# ============================================================================

print_section_header("EXAMPLE 1: DATA ACQUISITION")

# Download data for multiple tickers
tickers = ['SPY', 'AAPL', 'GS']
da = DataAcquisition(tickers, start_date='2019-01-01')
data = da.download_data()

# View summary statistics
for ticker in tickers:
    print(f"\n{ticker} Summary:")
    print(da.get_summary_statistics(ticker))

# Calculate returns
returns = da.calculate_returns()
print("\nDaily Returns (first 5 rows):")
print(returns.head())

# ============================================================================
# EXAMPLE 2: Risk Metrics Analysis
# ============================================================================

print_section_header("EXAMPLE 2: COMPREHENSIVE RISK ANALYSIS")

# Analyze SPY
ticker = 'SPY'
prices = da.get_price_data(ticker, 'Close')
risk = RiskMetrics(returns[ticker], prices)

# Get full risk report
report = risk.get_comprehensive_risk_report()

# Print each category
for category, metrics in report.items():
    print_metrics_table(metrics, category)
    print()

# Calculate specific metrics
print(f"Sharpe Ratio: {risk.calculate_sharpe_ratio():.4f}")
print(f"Sortino Ratio: {risk.calculate_sortino_ratio():.4f}")
print(f"Maximum Drawdown: {risk.calculate_maximum_drawdown()['Max Drawdown (%)']:.2f}%")
print(f"VaR 95%: {risk.calculate_var(0.95)*100:.2f}%")

# ============================================================================
# EXAMPLE 3: ARIMA Time-Series Forecasting
# ============================================================================

print_section_header("EXAMPLE 3: ARIMA FORECASTING")

# Initialize ARIMA
prices_spy = da.get_price_data('SPY', 'Close')
arima = ARIMAForecaster(prices_spy)

# Check stationarity
stationarity = arima.check_stationarity()
print(f"Is data stationary? {stationarity['Is Stationary']}")
print(f"ADF p-value: {stationarity['p-value']:.4f}")

# Find optimal parameters
print("\nFinding optimal ARIMA parameters...")
optimal_order = arima.find_optimal_order(max_p=5, max_q=5, max_d=2)
print(f"Optimal order: {optimal_order}")

# Fit model
arima.fit()
print(f"\nModel AIC: {arima.fitted_model.aic:.2f}")
print(f"Model BIC: {arima.fitted_model.bic:.2f}")

# Evaluate performance
metrics, test_data, predictions = arima.evaluate_model(test_size=0.2)
print_metrics_table(metrics, "ARIMA Performance Metrics")

# Generate future forecast
forecast = arima.forecast(steps=30)
print("\n30-Day Forecast (first 10 days):")
print(forecast.head(10))

# Compare multiple ARIMA orders
print("\nComparing different ARIMA configurations...")
orders = [(1,1,0), (2,1,0), (1,1,1), (2,1,2), (5,1,0)]
comparison = compare_arima_models(prices_spy, orders)
print(comparison)

# ============================================================================
# EXAMPLE 4: LSTM Deep Learning Forecasting
# ============================================================================

print_section_header("EXAMPLE 4: LSTM FORECASTING")

# Initialize LSTM
lstm = LSTMForecaster(prices_spy, lookback=60)

# Prepare data
lstm.prepare_data(test_size=0.2)

# Build model
print("\nBuilding LSTM architecture...")
lstm.build_model(units=[50, 50], dropout=0.2)

# Train model
print("\nTraining LSTM model...")
lstm.train(epochs=30, batch_size=32, verbose=1)

# Evaluate
metrics, actuals, predictions = lstm.evaluate()
print_metrics_table(metrics, "LSTM Performance Metrics")

# Forecast future values
future_forecast = lstm.forecast_future(steps=30)
print(f"\n30-Day Forecast (first 10):")
print(future_forecast[:10])

# Save model
lstm.save_model('spy_lstm_model.h5')

# Compare architectures
print("\nComparing LSTM architectures...")
configs = [
    {'lookback': 30, 'units': [50], 'epochs': 20},
    {'lookback': 60, 'units': [50, 50], 'epochs': 20},
    {'lookback': 90, 'units': [100, 50], 'epochs': 20}
]
arch_comparison = compare_lstm_architectures(prices_spy, configs)
print(arch_comparison)

# ============================================================================
# EXAMPLE 5: Visualization
# ============================================================================

print_section_header("EXAMPLE 5: VISUALIZATION")

viz = Visualizer()

# Price history
print("Creating price history plot...")
viz.plot_price_history(data['SPY'], 'SPY', save=True)

# Returns distribution
print("Creating returns distribution plot...")
viz.plot_returns_distribution(returns['SPY'], 'SPY', save=True)

# Drawdown analysis
print("Creating drawdown plot...")
max_dd = risk.calculate_maximum_drawdown()
viz.plot_drawdown(max_dd['Drawdown Series'], max_dd, 'SPY', save=True)

# Rolling metrics
print("Creating rolling metrics plot...")
viz.plot_rolling_metrics(returns['SPY'], window=60, save=True)

# Forecast comparison
print("Creating forecast comparison plot...")
viz.plot_forecast_comparison(
    test_data, 
    predictions,  # ARIMA
    actuals,      # LSTM (using actuals as placeholder)
    'SPY',
    save=True
)

# Interactive dashboard
print("Creating interactive dashboard...")
viz.create_interactive_dashboard(data['SPY'], 'SPY', save=True)

# Correlation matrix (if multiple tickers)
if len(tickers) > 1:
    print("Creating correlation matrix...")
    viz.plot_correlation_matrix(returns, save=True)

# ============================================================================
# EXAMPLE 6: Model Comparison
# ============================================================================

print_section_header("EXAMPLE 6: MODEL COMPARISON")

# Compare ARIMA vs LSTM
print("\nARIMA vs LSTM Performance:")
print("-" * 60)
print(f"{'Metric':<30} {'ARIMA':<15} {'LSTM':<15}")
print("-" * 60)

arima_metrics = metrics  # From ARIMA evaluation
lstm_metrics = metrics   # From LSTM evaluation

for metric in ['MAPE (%)', 'RMSE', 'Direction Accuracy (%)']:
    arima_val = arima_metrics.get(metric, 'N/A')
    lstm_val = lstm_metrics.get(metric, 'N/A')
    print(f"{metric:<30} {str(arima_val):<15} {str(lstm_val):<15}")

# ============================================================================
# EXAMPLE 7: Portfolio Analysis
# ============================================================================

print_section_header("EXAMPLE 7: PORTFOLIO ANALYSIS")

# Calculate portfolio metrics
portfolio_returns = returns.mean(axis=1)  # Equal-weighted portfolio
portfolio_risk = RiskMetrics(portfolio_returns)

print("\nPortfolio Risk Metrics:")
print(f"Sharpe Ratio: {portfolio_risk.calculate_sharpe_ratio():.4f}")
print(f"Volatility: {portfolio_risk.calculate_volatility()*100:.2f}%")
print(f"Max Drawdown: {portfolio_risk.calculate_maximum_drawdown()['Max Drawdown (%)']:.2f}%")

# Individual vs portfolio comparison
print("\nIndividual Stocks vs Portfolio:")
print("-" * 80)
print(f"{'Asset':<10} {'Ann. Return (%)':<20} {'Volatility (%)':<20} {'Sharpe':<10}")
print("-" * 80)

for ticker in tickers:
    prices = da.get_price_data(ticker, 'Close')
    r = RiskMetrics(returns[ticker], prices)
    ann_ret = ((1 + returns[ticker]).prod() ** (252/len(returns[ticker])) - 1) * 100
    vol = r.calculate_volatility() * 100
    sharpe = r.calculate_sharpe_ratio()
    print(f"{ticker:<10} {ann_ret:<20.2f} {vol:<20.2f} {sharpe:<10.4f}")

# Portfolio
port_ann_ret = ((1 + portfolio_returns).prod() ** (252/len(portfolio_returns)) - 1) * 100
port_vol = portfolio_risk.calculate_volatility() * 100
port_sharpe = portfolio_risk.calculate_sharpe_ratio()
print(f"{'Portfolio':<10} {port_ann_ret:<20.2f} {port_vol:<20.2f} {port_sharpe:<10.4f}")

# ============================================================================
# EXAMPLE 8: Advanced Risk Analysis
# ============================================================================

print_section_header("EXAMPLE 8: ADVANCED RISK ANALYSIS")

# VaR analysis at multiple confidence levels
print("\nValue at Risk Analysis:")
print("-" * 60)
confidence_levels = [0.90, 0.95, 0.99]
for conf in confidence_levels:
    var_hist = risk.calculate_var(conf, method='historical') * 100
    var_param = risk.calculate_var(conf, method='parametric') * 100
    cvar = risk.calculate_cvar(conf) * 100
    print(f"{conf*100:.0f}% VaR (Historical): {var_hist:.2f}%")
    print(f"{conf*100:.0f}% VaR (Parametric):  {var_param:.2f}%")
    print(f"{conf*100:.0f}% CVaR:              {cvar:.2f}%")
    print()

# Distribution analysis
print("Distribution Characteristics:")
print(f"Skewness: {risk.calculate_skewness():.4f}")
print(f"Excess Kurtosis: {risk.calculate_kurtosis():.4f}")
print(f"Best Day: {returns['SPY'].max()*100:.2f}%")
print(f"Worst Day: {returns['SPY'].min()*100:.2f}%")

# ============================================================================
# EXAMPLE 9: Save and Load Models
# ============================================================================

print_section_header("EXAMPLE 9: MODEL PERSISTENCE")

# Save ARIMA model
arima_path = arima.save_model('spy_arima_model.pkl')
print(f"ARIMA model saved to: {arima_path}")

# Load ARIMA model
loaded_arima = ARIMAForecaster.load_model('spy_arima_model.pkl')
print("ARIMA model loaded successfully")

# Save LSTM model
lstm_path = lstm.save_model('spy_lstm_model.h5')
print(f"LSTM model saved to: {lstm_path}")

# Load LSTM model
loaded_lstm = LSTMForecaster.load_model('spy_lstm_model.h5', prices_spy)
print("LSTM model loaded successfully")

# ============================================================================
# EXAMPLE 10: Export Results
# ============================================================================

print_section_header("EXAMPLE 10: EXPORT RESULTS")

from utils import save_results_to_excel, get_timestamp

# Prepare results
results = {
    'Summary Stats': da.get_summary_statistics('SPY').to_frame(),
    'Risk Metrics': risk.get_comprehensive_risk_report(),
    'Returns': returns['SPY'].to_frame('Daily Return'),
    'ARIMA Forecast': forecast,
}

# Save to Excel
timestamp = get_timestamp()
filename = f'analysis_results_{timestamp}.xlsx'
save_results_to_excel(results, filename)

print(f"\nAll examples completed successfully!")
print(f"Visualizations saved to: output/")
print(f"Reports saved to: output/reports/")
print(f"Models saved to: models/")
