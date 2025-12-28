#!/usr/bin/env python3
"""Training script for sleep quality analysis models."""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import logging
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import SleepDataGenerator, prepare_data
from models import SleepModelFactory, SklearnModelWrapper
from training import SleepTrainer, create_data_loaders
from evaluation import SleepEvaluator
from utils import set_seed, get_device, Config, validate_config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Config: Configuration object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def train_model(config: Config) -> None:
    """Train sleep quality prediction model.
    
    Args:
        config: Configuration object
    """
    logger.info("Starting sleep quality model training")
    
    # Set random seed
    set_seed(config.get("data.random_seed", 42))
    
    # Generate data
    logger.info("Generating synthetic sleep data")
    generator = SleepDataGenerator(seed=config.get("data.random_seed", 42))
    df = generator.generate_sleep_data(config.get("data.n_samples", 1000))
    
    # Prepare data
    logger.info("Preparing data splits")
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
        df,
        test_size=config.get("data.test_size", 0.2),
        val_size=config.get("data.val_size", 0.2),
        random_seed=config.get("data.random_seed", 42)
    )
    
    # Get model configuration
    model_name = config.get("model.name", "ensemble")
    model_config = {
        "input_dim": X_train.shape[1],
        "hidden_dim": config.get("model.hidden_dim", 64),
        "num_layers": config.get("model.num_layers", 2),
        "dropout": config.get("model.dropout", 0.1),
        "learning_rate": config.get("model.learning_rate", 0.001),
        "batch_size": config.get("model.batch_size", 32),
        "early_stopping_patience": config.get("training.early_stopping_patience", 10)
    }
    
    # Train model
    if model_name in ["linear", "rf"]:
        logger.info(f"Training {model_name} model")
        
        # Sklearn models
        model = SklearnModelWrapper(model_name)
        model.fit(X_train, y_train)
        
        # Evaluate model
        evaluator = SleepEvaluator()
        metrics = evaluator.evaluate_model(
            model, X_test, y_test, model_name, is_pytorch=False
        )
        
        logger.info(f"Model evaluation completed:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        # Save model (using pickle for sklearn models)
        import pickle
        model_path = Path("models") / f"{model_name}_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"Model saved to {model_path}")
        
    else:
        logger.info(f"Training {model_name} model")
        
        # PyTorch models
        device = get_device(config.get("training.device", "auto"))
        
        # Create model
        model = SleepModelFactory.create_model(model_name, model_config)
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(
            X_train, y_train, X_val, y_val, model_config["batch_size"]
        )
        
        # Train model
        trainer = SleepTrainer(model, device, model_config)
        history = trainer.train(
            train_loader, val_loader, config.get("training.epochs", 100)
        )
        
        # Evaluate model
        evaluator = SleepEvaluator()
        metrics = evaluator.evaluate_model(
            model, X_test, y_test, model_name, is_pytorch=True
        )
        
        logger.info(f"Model evaluation completed:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        # Save model
        model_path = Path("models") / f"{model_name}_model.pth"
        trainer.save_model(str(model_path))
        
        # Save training history
        history_path = Path("models") / f"{model_name}_history.pkl"
        import pickle
        with open(history_path, 'wb') as f:
            pickle.dump(history, f)
        
        logger.info(f"Model and history saved to {model_path} and {history_path}")
    
    logger.info("Training completed successfully!")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train sleep quality prediction model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["linear", "rf", "cnn", "lstm", "transformer", "ensemble"],
        help="Override model name from config"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override number of epochs from config"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Override device from config"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model:
        config.update("model.name", args.model)
    if args.epochs:
        config.update("training.epochs", args.epochs)
    if args.device:
        config.update("training.device", args.device)
    
    # Validate configuration
    validate_config(config)
    
    # Train model
    train_model(config)


if __name__ == "__main__":
    main()
