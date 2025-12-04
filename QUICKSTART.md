# Quick Start Guide
# Market Risk Analytics System

## Installation
```powershell
# Navigate to project directory
cd "E:\Market Risk Analytics"

# Install dependencies
pip install -r requirements.txt
```

## Run Complete Analysis
```powershell
python main.py
```

## Individual Module Usage

### 1. Data Acquisition
```python
from data_acquisition import DataAcquisition

da = DataAcquisition(['SPY', 'AAPL'])
data = da.download_data()
returns = da.calculate_returns()
```

### 2. Risk Metrics
```python
from risk_metrics import RiskMetrics

risk = RiskMetrics(returns['SPY'], prices)
report = risk.get_comprehensive_risk_report()
```

### 3. ARIMA Forecasting
```python
from arima_forecasting import ARIMAForecaster

forecaster = ARIMAForecaster(prices)
forecaster.find_optimal_order()
forecaster.fit()
forecast = forecaster.forecast(steps=30)
```

### 4. LSTM Forecasting
```python
from lstm_forecasting import LSTMForecaster

lstm = LSTMForecaster(prices, lookback=60)
lstm.prepare_data()
lstm.build_model()
lstm.train(epochs=50)
forecast = lstm.forecast_future(steps=30)
```

### 5. Visualization
```python
from visualization import Visualizer

viz = Visualizer()
viz.plot_price_history(data, 'SPY', save=True)
viz.create_interactive_dashboard(data, 'SPY', save=True)
```

## Common Use Cases

### Analyze a Stock
```python
from main import MarketRiskAnalytics

analytics = MarketRiskAnalytics(['AAPL'])
analytics.run_full_analysis('AAPL')
```

### Compare Multiple Stocks
```python
analytics = MarketRiskAnalytics(['SPY', 'AAPL', 'MSFT', 'GS'])
comparison = analytics.compare_multiple_tickers()
```

### Custom Date Range
```python
analytics = MarketRiskAnalytics(
    tickers=['GS'],
    start_date='2020-01-01',
    end_date='2023-12-31'
)
```

## Output Locations
- Reports: `output/reports/`
- Visualizations: `output/`
- Models: `models/`
- Data: `data/`

## Troubleshooting

### Import Errors
```powershell
pip install --upgrade -r requirements.txt
```

### TensorFlow Issues (Windows)
```powershell
pip install tensorflow-cpu
```

### Data Download Issues
Check internet connection and Yahoo Finance API status

## Performance Tips
- Use saved data to avoid repeated downloads
- Reduce LSTM epochs for faster training
- Use test_size=0.1 for quicker evaluation

For detailed documentation, see README.md
