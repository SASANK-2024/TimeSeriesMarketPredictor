"""
LSTM Forecasting Module
Deep learning time-series forecasting using LSTM (Long Short-Term Memory) networks
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from config import (LSTM_LOOKBACK, LSTM_EPOCHS, LSTM_BATCH_SIZE, 
                   LSTM_VALIDATION_SPLIT, LSTM_UNITS, MODELS_DIR)
from utils import (mean_absolute_percentage_error, root_mean_squared_error,
                  direction_accuracy)
import os

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class LSTMForecaster:
    """Class for LSTM-based time series forecasting"""
    
    def __init__(self, data, lookback=LSTM_LOOKBACK, forecast_horizon=1):
        """
        Initialize LSTM forecaster
        
        Parameters:
        -----------
        data : Series or array
            Time series data
        lookback : int
            Number of past timesteps to use for prediction
        forecast_horizon : int
            Number of steps ahead to predict
        """
        self.data = np.array(data).reshape(-1, 1)
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.history = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        
    def prepare_data(self, test_size=0.2):
        """
        Prepare and scale data for LSTM training
        
        Parameters:
        -----------
        test_size : float
            Proportion of data for testing
            
        Returns:
        --------
        tuple : Prepared training and testing data
        """
        # Scale data
        scaled_data = self.scaler.fit_transform(self.data)
        
        # Create sequences
        X, y = [], []
        for i in range(self.lookback, len(scaled_data) - self.forecast_horizon + 1):
            X.append(scaled_data[i - self.lookback:i, 0])
            y.append(scaled_data[i + self.forecast_horizon - 1, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Reshape for LSTM [samples, timesteps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Split data
        split_point = int(len(X) * (1 - test_size))
        self.X_train = X[:split_point]
        self.y_train = y[:split_point]
        self.X_test = X[split_point:]
        self.y_test = y[split_point:]
        
        print(f"Training samples: {len(self.X_train)}")
        print(f"Testing samples: {len(self.X_test)}")
        
        return self.X_train, self.y_train, self.X_test, self.y_test
    
    def build_model(self, units=None, dropout=0.2, layers=2):
        """
        Build LSTM model architecture
        
        Parameters:
        -----------
        units : list
            Number of units in each LSTM layer
        dropout : float
            Dropout rate for regularization
        layers : int
            Number of LSTM layers
            
        Returns:
        --------
        Sequential : Compiled LSTM model
        """
        if units is None:
            units = LSTM_UNITS
        
        if isinstance(units, int):
            units = [units] * layers
        
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(units=units[0], return_sequences=len(units) > 1,
                      input_shape=(self.lookback, 1)))
        model.add(Dropout(dropout))
        
        # Additional LSTM layers
        for i in range(1, len(units)):
            return_seq = i < len(units) - 1
            model.add(LSTM(units=units[i], return_sequences=return_seq))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(units=1))
        
        # Compile model
        model.compile(optimizer='adam', loss='mean_squared_error', 
                     metrics=['mae'])
        
        self.model = model
        
        print("\nModel Architecture:")
        print("-" * 60)
        model.summary()
        
        return model
    
    def train(self, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH_SIZE, 
             validation_split=LSTM_VALIDATION_SPLIT, verbose=1):
        """
        Train LSTM model
        
        Parameters:
        -----------
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        validation_split : float
            Proportion of training data for validation
        verbose : int
            Verbosity mode
            
        Returns:
        --------
        History : Training history
        """
        if self.model is None:
            print("Building model with default architecture...")
            self.build_model()
        
        if self.X_train is None:
            print("Preparing data...")
            self.prepare_data()
        
        # Callbacks
        early_stop = EarlyStopping(monitor='val_loss', patience=10, 
                                  restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, 
                                     patience=5, min_lr=0.0001)
        
        print("\nTraining LSTM model...")
        print("-" * 60)
        
        # Train model
        self.history = self.model.fit(
            self.X_train, self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop, reduce_lr],
            verbose=verbose
        )
        
        print("\nTraining completed!")
        
        return self.history
    
    def predict(self, data=None):
        """
        Generate predictions
        
        Parameters:
        -----------
        data : array
            Input data for prediction (if None, uses test data)
            
        Returns:
        --------
        array : Predictions in original scale
        """
        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        if data is None:
            data = self.X_test
        
        # Make predictions
        predictions_scaled = self.model.predict(data, verbose=0)
        
        # Inverse transform to original scale
        predictions = self.scaler.inverse_transform(predictions_scaled)
        
        return predictions.flatten()
    
    def forecast_future(self, steps=30):
        """
        Forecast future values
        
        Parameters:
        -----------
        steps : int
            Number of future steps to predict
            
        Returns:
        --------
        array : Future predictions
        """
        if self.model is None:
            raise ValueError("Model must be trained before forecasting")
        
        # Start with last lookback period
        last_sequence = self.scaler.transform(self.data[-self.lookback:])
        current_sequence = last_sequence.reshape(1, self.lookback, 1)
        
        predictions = []
        
        for _ in range(steps):
            # Predict next value
            next_pred = self.model.predict(current_sequence, verbose=0)
            predictions.append(next_pred[0, 0])
            
            # Update sequence
            current_sequence = np.append(current_sequence[:, 1:, :], 
                                        next_pred.reshape(1, 1, 1), axis=1)
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        return predictions.flatten()
    
    def evaluate(self):
        """
        Evaluate model performance on test data
        
        Returns:
        --------
        dict : Evaluation metrics
        """
        if self.X_test is None or self.y_test is None:
            raise ValueError("Test data not available")
        
        # Get predictions
        predictions = self.predict(self.X_test)
        actuals = self.scaler.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(actuals, predictions)
        rmse = root_mean_squared_error(actuals, predictions)
        mae = np.mean(np.abs(actuals - predictions))
        dir_acc = direction_accuracy(actuals, predictions)
        
        # Training metrics
        train_loss = self.history.history['loss'][-1]
        val_loss = self.history.history['val_loss'][-1]
        
        metrics = {
            'MAPE (%)': mape,
            'RMSE': rmse,
            'MAE': mae,
            'Direction Accuracy (%)': dir_acc,
            'Final Training Loss': train_loss,
            'Final Validation Loss': val_loss,
            'Test Samples': len(actuals)
        }
        
        return metrics, actuals, predictions
    
    def save_model(self, filename):
        """
        Save trained model
        
        Parameters:
        -----------
        filename : str
            Filename for saved model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        filepath = os.path.join(MODELS_DIR, filename)
        self.model.save(filepath)
        
        # Save scaler
        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        import pickle
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"Model saved to: {filepath}")
        print(f"Scaler saved to: {scaler_path}")
        
        return filepath
    
    @classmethod
    def load_model(cls, filename, data):
        """
        Load trained model
        
        Parameters:
        -----------
        filename : str
            Filename of saved model
        data : Series or array
            Data for initialization
            
        Returns:
        --------
        LSTMForecaster : Loaded forecaster object
        """
        filepath = os.path.join(MODELS_DIR, filename)
        model = keras.models.load_model(filepath)
        
        # Load scaler
        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        import pickle
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        forecaster = cls(data)
        forecaster.model = model
        forecaster.scaler = scaler
        
        print(f"Model loaded from: {filepath}")
        return forecaster
    
    def plot_training_history(self):
        """
        Plot training history
        
        Returns:
        --------
        matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        if self.history is None:
            raise ValueError("No training history available")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss Over Epochs')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # MAE
        ax2.plot(self.history.history['mae'], label='Training MAE')
        ax2.plot(self.history.history['val_mae'], label='Validation MAE')
        ax2.set_title('Model MAE Over Epochs')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        return fig


def compare_lstm_architectures(data, configs):
    """
    Compare different LSTM architectures
    
    Parameters:
    -----------
    data : Series
        Time series data
    configs : list
        List of configuration dictionaries
        
    Returns:
    --------
    DataFrame : Comparison results
    """
    results = []
    
    for i, config in enumerate(configs):
        print(f"\nTraining configuration {i+1}/{len(configs)}...")
        print(f"Config: {config}")
        
        forecaster = LSTMForecaster(data, lookback=config.get('lookback', LSTM_LOOKBACK))
        forecaster.prepare_data(test_size=config.get('test_size', 0.2))
        forecaster.build_model(units=config.get('units', LSTM_UNITS),
                              dropout=config.get('dropout', 0.2))
        forecaster.train(epochs=config.get('epochs', LSTM_EPOCHS),
                        batch_size=config.get('batch_size', LSTM_BATCH_SIZE),
                        verbose=0)
        
        metrics, _, _ = forecaster.evaluate()
        
        results.append({
            'Config': str(config),
            'Lookback': config.get('lookback', LSTM_LOOKBACK),
            'Units': str(config.get('units', LSTM_UNITS)),
            'MAPE (%)': metrics['MAPE (%)'],
            'RMSE': metrics['RMSE'],
            'Direction Accuracy (%)': metrics['Direction Accuracy (%)']
        })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Example usage
    from data_acquisition import DataAcquisition
    
    # Get sample data
    da = DataAcquisition(['SPY'])
    data = da.download_data()
    prices = da.get_price_data('SPY', 'Close')
    
    # Initialize LSTM forecaster
    forecaster = LSTMForecaster(prices, lookback=60)
    
    # Prepare data
    forecaster.prepare_data(test_size=0.2)
    
    # Build and train model
    forecaster.build_model(units=[50, 50], dropout=0.2)
    forecaster.train(epochs=50, batch_size=32, verbose=1)
    
    # Evaluate model
    print("\nModel Evaluation:")
    print("-" * 60)
    metrics, actuals, predictions = forecaster.evaluate()
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")
    
    # Generate future forecast
    print("\nGenerating 30-day forecast...")
    future_forecast = forecaster.forecast_future(steps=30)
    print(f"Forecast shape: {future_forecast.shape}")
    print(f"First 10 predictions: {future_forecast[:10]}")
