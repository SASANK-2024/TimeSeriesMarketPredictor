"""
ARIMA Forecasting Module
Time-series forecasting using ARIMA (AutoRegressive Integrated Moving Average) models
"""

import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pmdarima as pm
from config import FORECAST_HORIZON, MODELS_DIR
from utils import (mean_absolute_percentage_error, root_mean_squared_error, 
                  direction_accuracy)
import pickle
import os

warnings.filterwarnings('ignore')


class ARIMAForecaster:
    """Class for ARIMA time series forecasting"""
    
    def __init__(self, data, order=None):
        """
        Initialize ARIMA forecaster
        
        Parameters:
        -----------
        data : Series
            Time series data
        order : tuple
            ARIMA order (p, d, q). If None, will auto-select
        """
        self.data = data
        self.order = order
        self.model = None
        self.fitted_model = None
        self.forecast_result = None
        
    def check_stationarity(self):
        """
        Perform Augmented Dickey-Fuller test for stationarity
        
        Returns:
        --------
        dict : Test results
        """
        result = adfuller(self.data.dropna())
        
        return {
            'ADF Statistic': result[0],
            'p-value': result[1],
            'Critical Values': result[4],
            'Is Stationary': result[1] < 0.05
        }
    
    def difference_data(self, order=1):
        """
        Difference the data to achieve stationarity
        
        Parameters:
        -----------
        order : int
            Order of differencing
            
        Returns:
        --------
        Series : Differenced data
        """
        return self.data.diff(order).dropna()
    
    def find_optimal_order(self, seasonal=False, m=1, max_p=5, max_q=5, max_d=2):
        """
        Automatically find optimal ARIMA order using auto_arima
        
        Parameters:
        -----------
        seasonal : bool
            Whether to fit seasonal ARIMA
        m : int
            Seasonal period
        max_p : int
            Maximum AR order
        max_q : int
            Maximum MA order
        max_d : int
            Maximum differencing order
            
        Returns:
        --------
        tuple : Optimal (p, d, q) order
        """
        print("Finding optimal ARIMA parameters...")
        
        auto_model = pm.auto_arima(
            self.data,
            start_p=0, max_p=max_p,
            start_q=0, max_q=max_q,
            max_d=max_d,
            seasonal=seasonal,
            m=m,
            trace=True,
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True,
            n_jobs=-1
        )
        
        self.order = auto_model.order
        print(f"\nOptimal order found: {self.order}")
        print(f"AIC: {auto_model.aic():.2f}")
        
        return self.order
    
    def fit(self, order=None):
        """
        Fit ARIMA model
        
        Parameters:
        -----------
        order : tuple
            ARIMA order (p, d, q)
            
        Returns:
        --------
        ARIMAResults : Fitted model
        """
        if order:
            self.order = order
        
        if self.order is None:
            print("No order specified. Running auto_arima...")
            self.find_optimal_order()
        
        print(f"Fitting ARIMA{self.order} model...")
        
        self.model = ARIMA(self.data, order=self.order)
        self.fitted_model = self.model.fit()
        
        print("Model fitted successfully!")
        print(f"AIC: {self.fitted_model.aic:.2f}")
        print(f"BIC: {self.fitted_model.bic:.2f}")
        
        return self.fitted_model
    
    def forecast(self, steps=FORECAST_HORIZON):
        """
        Generate forecast
        
        Parameters:
        -----------
        steps : int
            Number of periods to forecast
            
        Returns:
        --------
        DataFrame : Forecast with confidence intervals
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before forecasting")
        
        # Generate forecast
        forecast_result = self.fitted_model.forecast(steps=steps)
        
        # Get confidence intervals
        forecast_df = self.fitted_model.get_forecast(steps=steps).summary_frame()
        
        self.forecast_result = forecast_df
        
        return forecast_df
    
    def predict_in_sample(self):
        """
        Generate in-sample predictions
        
        Returns:
        --------
        Series : In-sample predictions
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before prediction")
        
        return self.fitted_model.fittedvalues
    
    def evaluate_model(self, test_data=None, test_size=0.2):
        """
        Evaluate model performance
        
        Parameters:
        -----------
        test_data : Series
            Test data (if None, splits from training data)
        test_size : float
            Proportion of data to use for testing
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        if test_data is None:
            # Split data
            split_point = int(len(self.data) * (1 - test_size))
            train_data = self.data[:split_point]
            test_data = self.data[split_point:]
            
            # Refit model on training data
            temp_model = ARIMA(train_data, order=self.order)
            temp_fitted = temp_model.fit()
            
            # Forecast for test period
            predictions = temp_fitted.forecast(steps=len(test_data))
        else:
            predictions = self.forecast(steps=len(test_data))['mean']
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(test_data, predictions)
        rmse = root_mean_squared_error(test_data, predictions)
        mae = np.mean(np.abs(test_data - predictions))
        dir_acc = direction_accuracy(test_data, predictions)
        
        # Calculate residual statistics
        residuals = test_data - predictions
        
        metrics = {
            'MAPE (%)': mape,
            'RMSE': rmse,
            'MAE': mae,
            'Direction Accuracy (%)': dir_acc,
            'Mean Residual': residuals.mean(),
            'Std Residual': residuals.std(),
            'Test Samples': len(test_data)
        }
        
        return metrics, test_data, predictions
    
    def get_model_summary(self):
        """
        Get detailed model summary
        
        Returns:
        --------
        str : Model summary
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted first")
        
        return self.fitted_model.summary()
    
    def save_model(self, filename):
        """
        Save fitted model to disk
        
        Parameters:
        -----------
        filename : str
            Filename for saved model
        """
        if self.fitted_model is None:
            raise ValueError("No fitted model to save")
        
        filepath = os.path.join(MODELS_DIR, filename)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.fitted_model,
                'order': self.order,
                'data': self.data
            }, f)
        
        print(f"Model saved to: {filepath}")
        return filepath
    
    @classmethod
    def load_model(cls, filename):
        """
        Load model from disk
        
        Parameters:
        -----------
        filename : str
            Filename of saved model
            
        Returns:
        --------
        ARIMAForecaster : Loaded forecaster object
        """
        filepath = os.path.join(MODELS_DIR, filename)
        
        with open(filepath, 'rb') as f:
            saved_data = pickle.load(f)
        
        forecaster = cls(saved_data['data'], order=saved_data['order'])
        forecaster.fitted_model = saved_data['model']
        
        print(f"Model loaded from: {filepath}")
        return forecaster
    
    def rolling_forecast(self, test_size=30, refit_interval=5):
        """
        Perform rolling window forecast
        
        Parameters:
        -----------
        test_size : int
            Number of periods to forecast
        refit_interval : int
            Refit model every N periods
            
        Returns:
        --------
        DataFrame : Rolling forecasts and actuals
        """
        predictions = []
        actuals = []
        
        # Split data
        train_size = len(self.data) - test_size
        
        for i in range(test_size):
            # Get training data
            train_data = self.data[:train_size + i]
            
            # Refit model if needed
            if i % refit_interval == 0:
                temp_model = ARIMA(train_data, order=self.order)
                temp_fitted = temp_model.fit()
            
            # Forecast one step
            forecast = temp_fitted.forecast(steps=1)[0]
            actual = self.data.iloc[train_size + i]
            
            predictions.append(forecast)
            actuals.append(actual)
        
        result_df = pd.DataFrame({
            'Actual': actuals,
            'Predicted': predictions,
            'Error': np.array(actuals) - np.array(predictions)
        }, index=self.data.index[train_size:])
        
        return result_df


def compare_arima_models(data, orders_list):
    """
    Compare multiple ARIMA models with different orders
    
    Parameters:
    -----------
    data : Series
        Time series data
    orders_list : list
        List of (p, d, q) tuples to compare
        
    Returns:
    --------
    DataFrame : Comparison of models
    """
    results = []
    
    for order in orders_list:
        try:
            forecaster = ARIMAForecaster(data, order=order)
            forecaster.fit()
            
            metrics, _, _ = forecaster.evaluate_model()
            
            results.append({
                'Order': str(order),
                'AIC': forecaster.fitted_model.aic,
                'BIC': forecaster.fitted_model.bic,
                'MAPE (%)': metrics['MAPE (%)'],
                'RMSE': metrics['RMSE'],
                'Direction Accuracy (%)': metrics['Direction Accuracy (%)']
            })
        except Exception as e:
            print(f"Error fitting {order}: {str(e)}")
    
    return pd.DataFrame(results).sort_values('AIC')


if __name__ == "__main__":
    # Example usage
    from data_acquisition import DataAcquisition
    
    # Get sample data
    da = DataAcquisition(['SPY'])
    data = da.download_data()
    prices = da.get_price_data('SPY', 'Close')
    
    # Initialize and fit ARIMA model
    forecaster = ARIMAForecaster(prices)
    
    # Check stationarity
    print("\nStationarity Test:")
    print("-" * 40)
    stationarity = forecaster.check_stationarity()
    for key, value in stationarity.items():
        print(f"{key}: {value}")
    
    # Find optimal order
    forecaster.find_optimal_order()
    
    # Fit model
    forecaster.fit()
    
    # Print summary
    print("\n" + str(forecaster.get_model_summary()))
    
    # Evaluate model
    print("\nModel Evaluation:")
    print("-" * 40)
    metrics, test_data, predictions = forecaster.evaluate_model()
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")
    
    # Generate forecast
    print("\nGenerating 30-day forecast...")
    forecast = forecaster.forecast(steps=30)
    print(forecast.head(10))
