#!/usr/bin/env python3
"""Evaluation script for sleep quality analysis models."""

import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import sys
import pickle

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import SleepDataGenerator, prepare_data
from models import SleepModelFactory, SklearnModelWrapper
from evaluation import SleepEvaluator
from utils import set_seed, get_device

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_model(model_path: str, model_name: str = None) -> None:
    """Evaluate a trained sleep quality model.
    
    Args:
        model_path: Path to saved model
        model_name: Name of the model (optional)
    """
    logger.info(f"Evaluating model from {model_path}")
    
    # Set random seed
    set_seed(42)
    
    # Generate test data
    logger.info("Generating test data")
    generator = SleepDataGenerator(seed=42)
    df = generator.generate_sleep_data(1000)
    
    # Prepare data
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
        df, test_size=0.2, val_size=0.2, random_seed=42
    )
    
    # Load model
    model_path = Path(model_path)
    
    if model_path.suffix == '.pkl':
        # Sklearn model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        is_pytorch = False
        
        # Infer model name if not provided
        if model_name is None:
            model_name = model_path.stem.replace('_model', '')
        
    elif model_path.suffix == '.pth':
        # PyTorch model
        device = get_device("auto")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Infer model name if not provided
        if model_name is None:
            model_name = model_path.stem.replace('_model', '')
        
        # Create model
        model_config = checkpoint.get("config", {})
        model = SleepModelFactory.create_model(model_name, model_config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        
        is_pytorch = True
        
    else:
        raise ValueError(f"Unsupported model file format: {model_path.suffix}")
    
    # Evaluate model
    evaluator = SleepEvaluator()
    metrics = evaluator.evaluate_model(
        model, X_test, y_test, model_name, is_pytorch
    )
    
    # Print results
    logger.info(f"Evaluation results for {model_name}:")
    logger.info("=" * 50)
    
    for metric, value in metrics.items():
        logger.info(f"{metric:20s}: {value:.4f}")
    
    logger.info("=" * 50)
    
    # Create leaderboard entry
    results_df = pd.DataFrame([metrics], index=[model_name])
    results_df = results_df.round(4)
    
    # Save results
    results_path = Path("assets") / f"{model_name}_results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path)
    
    logger.info(f"Results saved to {results_path}")


def compare_models(model_paths: list) -> None:
    """Compare multiple trained models.
    
    Args:
        model_paths: List of paths to saved models
    """
    logger.info("Comparing multiple models")
    
    all_results = {}
    
    for model_path in model_paths:
        try:
            # Extract model name from path
            model_name = Path(model_path).stem.replace('_model', '')
            
            # Evaluate model
            logger.info(f"Evaluating {model_name}")
            
            # Set random seed for consistent evaluation
            set_seed(42)
            
            # Generate test data
            generator = SleepDataGenerator(seed=42)
            df = generator.generate_sleep_data(1000)
            
            # Prepare data
            X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
                df, test_size=0.2, val_size=0.2, random_seed=42
            )
            
            # Load and evaluate model
            model_path_obj = Path(model_path)
            
            if model_path_obj.suffix == '.pkl':
                # Sklearn model
                with open(model_path_obj, 'rb') as f:
                    model = pickle.load(f)
                is_pytorch = False
                
            elif model_path_obj.suffix == '.pth':
                # PyTorch model
                device = get_device("auto")
                checkpoint = torch.load(model_path_obj, map_location=device)
                
                model_config = checkpoint.get("config", {})
                model = SleepModelFactory.create_model(model_name, model_config)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.to(device)
                
                is_pytorch = True
            
            # Evaluate
            evaluator = SleepEvaluator()
            metrics = evaluator.evaluate_model(
                model, X_test, y_test, model_name, is_pytorch
            )
            
            all_results[model_name] = metrics
            
        except Exception as e:
            logger.error(f"Failed to evaluate {model_path}: {str(e)}")
    
    # Create comparison
    if all_results:
        evaluator = SleepEvaluator()
        evaluator.create_leaderboard(all_results)
        
        logger.info("Model comparison completed!")
    else:
        logger.error("No models were successfully evaluated")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate sleep quality prediction model")
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to saved model"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        help="Name of the model"
    )
    parser.add_argument(
        "--compare",
        nargs='+',
        help="Compare multiple models (provide multiple model paths)"
    )
    
    args = parser.parse_args()
    
    if args.compare:
        compare_models(args.compare)
    elif args.model_path:
        evaluate_model(args.model_path, args.model_name)
    else:
        parser.error("Either --model_path or --compare must be specified")


if __name__ == "__main__":
    main()
