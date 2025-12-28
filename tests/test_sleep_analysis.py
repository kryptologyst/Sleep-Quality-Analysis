"""Tests for sleep quality analysis project."""

import pytest
import numpy as np
import pandas as pd
import torch
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import SleepDataGenerator, SleepDataPreprocessor, prepare_data
from models import SleepModelFactory, SklearnModelWrapper
from training import SleepTrainer, EarlyStopping
from evaluation import SleepEvaluator
from utils import set_seed, get_device, Config, validate_config


class TestDataGeneration:
    """Test data generation functionality."""
    
    def test_sleep_data_generator(self):
        """Test sleep data generation."""
        generator = SleepDataGenerator(seed=42)
        df = generator.generate_sleep_data(100)
        
        assert len(df) == 100
        assert len(df.columns) == 6  # 5 features + 1 target
        
        # Check column names
        expected_cols = [
            "total_sleep_time", "deep_sleep_time", "number_of_awakenings",
            "snoring_intensity", "sleep_efficiency", "sleep_quality_score"
        ]
        assert all(col in df.columns for col in expected_cols)
        
        # Check value ranges
        assert df["total_sleep_time"].min() >= 3.0
        assert df["total_sleep_time"].max() <= 12.0
        assert df["sleep_quality_score"].min() >= 0
        assert df["sleep_quality_score"].max() <= 100
    
    def test_data_preprocessor(self):
        """Test data preprocessing."""
        preprocessor = SleepDataPreprocessor()
        
        # Create test data
        X = np.random.randn(100, 5)
        
        # Test fit_transform
        X_scaled = preprocessor.fit_transform(X)
        assert X_scaled.shape == X.shape
        assert preprocessor.is_fitted
        
        # Test transform
        X_new = np.random.randn(50, 5)
        X_new_scaled = preprocessor.transform(X_new)
        assert X_new_scaled.shape == X_new.shape
        
        # Test inverse_transform
        X_reconstructed = preprocessor.inverse_transform(X_scaled)
        assert X_reconstructed.shape == X_scaled.shape
    
    def test_prepare_data(self):
        """Test data preparation pipeline."""
        generator = SleepDataGenerator(seed=42)
        df = generator.generate_sleep_data(1000)
        
        X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
            df, test_size=0.2, val_size=0.2, random_seed=42
        )
        
        # Check shapes
        assert X_train.shape[0] + X_val.shape[0] + X_test.shape[0] == len(df)
        assert X_train.shape[1] == 5  # 5 features
        assert len(y_train) == X_train.shape[0]
        
        # Check that preprocessor is fitted
        assert preprocessor.is_fitted


class TestModels:
    """Test model implementations."""
    
    def test_sleep_cnn(self):
        """Test CNN model."""
        model = SleepModelFactory.create_model("cnn", {"input_dim": 5})
        
        # Test forward pass
        X = torch.randn(32, 5)
        output = model(X)
        
        assert output.shape == (32, 1)
    
    def test_sleep_lstm(self):
        """Test LSTM model."""
        model = SleepModelFactory.create_model("lstm", {"input_dim": 5})
        
        # Test forward pass
        X = torch.randn(32, 5)
        output = model(X)
        
        assert output.shape == (32, 1)
    
    def test_sleep_transformer(self):
        """Test Transformer model."""
        model = SleepModelFactory.create_model("transformer", {"input_dim": 5})
        
        # Test forward pass
        X = torch.randn(32, 5)
        output = model(X)
        
        assert output.shape == (32, 1)
    
    def test_sleep_ensemble(self):
        """Test Ensemble model."""
        model = SleepModelFactory.create_model("ensemble", {"input_dim": 5})
        
        # Test forward pass
        X = torch.randn(32, 5)
        output = model(X)
        
        assert output.shape == (32, 2)  # prediction + uncertainty
    
    def test_sklearn_wrapper(self):
        """Test sklearn model wrapper."""
        model = SklearnModelWrapper("linear")
        
        # Create test data
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        # Test fit and predict
        model.fit(X, y)
        predictions = model.predict(X[:10])
        
        assert len(predictions) == 10


class TestTraining:
    """Test training functionality."""
    
    def test_early_stopping(self):
        """Test early stopping mechanism."""
        early_stopping = EarlyStopping(patience=3)
        
        # Mock model
        model = Mock()
        model.state_dict.return_value = {"weight": torch.tensor([1.0])}
        
        # Test improvement
        assert not early_stopping(0.5, model)  # First call
        assert not early_stopping(0.4, model)  # Improvement
        assert not early_stopping(0.6, model)  # Worse
        assert not early_stopping(0.7, model)  # Worse
        assert early_stopping(0.8, model)     # Should stop
    
    def test_sleep_trainer(self):
        """Test trainer initialization."""
        model = SleepModelFactory.create_model("cnn", {"input_dim": 5})
        device = torch.device("cpu")
        config = {"learning_rate": 0.001, "early_stopping_patience": 5}
        
        trainer = SleepTrainer(model, device, config)
        
        assert trainer.model == model
        assert trainer.device == device
        assert trainer.config == config


class TestEvaluation:
    """Test evaluation functionality."""
    
    def test_sleep_evaluator(self):
        """Test evaluator initialization and metrics calculation."""
        evaluator = SleepEvaluator()
        
        # Create test data
        y_true = np.random.randn(100)
        y_pred = y_true + np.random.randn(100) * 0.1
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Check that all expected metrics are present
        expected_metrics = ["mae", "rmse", "r2", "mape", "correlation"]
        assert all(metric in metrics for metric in expected_metrics)
        
        # Check metric values are reasonable
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0
        assert metrics["r2"] <= 1


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Generate some random numbers
        np_rand1 = np.random.randn(10)
        torch_rand1 = torch.randn(10)
        
        # Reset seed and generate again
        set_seed(42)
        np_rand2 = np.random.randn(10)
        torch_rand2 = torch.randn(10)
        
        # Should be the same
        assert np.allclose(np_rand1, np_rand2)
        assert torch.allclose(torch_rand1, torch_rand2)
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("cpu")
        assert device.type == "cpu"
        
        device = get_device("auto")
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_config(self):
        """Test configuration management."""
        config_dict = {
            "model": {"name": "cnn", "hidden_dim": 64},
            "training": {"epochs": 100}
        }
        
        config = Config(config_dict)
        
        # Test get
        assert config.get("model.name") == "cnn"
        assert config.get("model.hidden_dim") == 64
        assert config.get("nonexistent", "default") == "default"
        
        # Test update
        config.update("model.name", "lstm")
        assert config.get("model.name") == "lstm"
    
    def test_validate_config(self):
        """Test configuration validation."""
        config_dict = {
            "model": {"name": "cnn"},
            "data": {"test_size": 0.2, "val_size": 0.2},
            "training": {"epochs": 100}
        }
        
        config = Config(config_dict)
        
        # Should not raise
        validate_config(config)
        
        # Test invalid model name
        config.update("model.name", "invalid")
        with pytest.raises(ValueError):
            validate_config(config)
        
        # Test invalid data splits
        config.update("model.name", "cnn")
        config.update("data.test_size", 0.6)
        config.update("data.val_size", 0.5)
        with pytest.raises(ValueError):
            validate_config(config)


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training pipeline."""
        # Generate data
        generator = SleepDataGenerator(seed=42)
        df = generator.generate_sleep_data(500)
        
        # Prepare data
        X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
            df, test_size=0.2, val_size=0.2, random_seed=42
        )
        
        # Create and train model
        model = SleepModelFactory.create_model("cnn", {"input_dim": 5})
        device = torch.device("cpu")
        config = {"learning_rate": 0.01, "batch_size": 32, "early_stopping_patience": 5}
        
        trainer = SleepTrainer(model, device, config)
        
        # Create data loaders
        from training import create_data_loaders
        train_loader, val_loader = create_data_loaders(
            X_train, y_train, X_val, y_val, batch_size=32
        )
        
        # Train for a few epochs
        history = trainer.train(train_loader, val_loader, epochs=5)
        
        # Check history
        assert len(history["train_losses"]) == 5
        assert len(history["val_losses"]) == 5
        
        # Evaluate model
        evaluator = SleepEvaluator()
        metrics = evaluator.evaluate_model(
            model, X_test, y_test, "cnn", is_pytorch=True
        )
        
        # Check metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics


if __name__ == "__main__":
    pytest.main([__file__])
