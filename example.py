#!/usr/bin/env python3
"""Example script demonstrating the modernized sleep quality analysis system."""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data import SleepDataGenerator, prepare_data
from models import SleepModelFactory, SklearnModelWrapper
from training import SleepTrainer, create_data_loaders
from evaluation import SleepEvaluator
from explainability import analyze_model_explainability
from utils import set_seed, get_device, Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main demonstration function."""
    print("=" * 80)
    print("SLEEP QUALITY ANALYSIS - RESEARCH DEMONSTRATION")
    print("=" * 80)
    print("⚠️  DISCLAIMER: This is for research/education only, NOT for clinical use!")
    print("=" * 80)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Generate synthetic sleep data
    logger.info("Generating synthetic sleep quality dataset...")
    generator = SleepDataGenerator(seed=42)
    df = generator.generate_sleep_data(1000)
    
    print(f"\nDataset Overview:")
    print(f"- Total samples: {len(df)}")
    print(f"- Features: {len(df.columns) - 1}")
    print(f"- Sleep quality range: {df['sleep_quality_score'].min():.1f} - {df['sleep_quality_score'].max():.1f}")
    print(f"- Average sleep quality: {df['sleep_quality_score'].mean():.1f}")
    
    # Prepare data
    logger.info("Preparing data splits...")
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
        df, test_size=0.2, val_size=0.2, random_seed=42
    )
    
    print(f"\nData Splits:")
    print(f"- Training: {X_train.shape[0]} samples")
    print(f"- Validation: {X_val.shape[0]} samples")
    print(f"- Test: {X_test.shape[0]} samples")
    
    # Train multiple models
    models_to_train = ["linear", "rf", "cnn", "lstm", "ensemble"]
    results = {}
    
    for model_name in models_to_train:
        print(f"\n{'='*50}")
        print(f"Training {model_name.upper()} model...")
        print(f"{'='*50}")
        
        try:
            if model_name in ["linear", "rf"]:
                # Sklearn models
                model = SklearnModelWrapper(model_name)
                model.fit(X_train, y_train)
                
                # Evaluate
                evaluator = SleepEvaluator()
                metrics = evaluator.evaluate_model(
                    model, X_test, y_test, model_name, is_pytorch=False
                )
                
                results[model_name] = metrics
                
            else:
                # PyTorch models
                device = get_device("auto")
                
                model_config = {
                    "input_dim": X_train.shape[1],
                    "hidden_dim": 64,
                    "num_layers": 2,
                    "dropout": 0.1,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "early_stopping_patience": 10
                }
                
                # Create model
                model = SleepModelFactory.create_model(model_name, model_config)
                
                # Create data loaders
                train_loader, val_loader = create_data_loaders(
                    X_train, y_train, X_val, y_val, batch_size=32
                )
                
                # Train model
                trainer = SleepTrainer(model, device, model_config)
                history = trainer.train(train_loader, val_loader, epochs=50)
                
                # Evaluate
                evaluator = SleepEvaluator()
                metrics = evaluator.evaluate_model(
                    model, X_test, y_test, model_name, is_pytorch=True
                )
                
                results[model_name] = metrics
                
                # Save model
                model_path = Path("models") / f"{model_name}_model.pth"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_model(str(model_path))
                
            print(f"\n{model_name.upper()} Results:")
            print(f"- MAE: {metrics['mae']:.3f}")
            print(f"- RMSE: {metrics['rmse']:.3f}")
            print(f"- R²: {metrics['r2']:.3f}")
            print(f"- Correlation: {metrics['correlation']:.3f}")
            
        except Exception as e:
            logger.error(f"Failed to train {model_name}: {str(e)}")
            continue
    
    # Create leaderboard
    if results:
        print(f"\n{'='*80}")
        print("MODEL COMPARISON LEADERBOARD")
        print(f"{'='*80}")
        
        evaluator = SleepEvaluator()
        evaluator.create_leaderboard(results)
        
        # Find best model
        best_model = min(results.keys(), key=lambda x: results[x]['mae'])
        print(f"\nBest Model: {best_model.upper()} (MAE: {results[best_model]['mae']:.3f})")
    
    # Demonstrate explainability for ensemble model
    if "ensemble" in results:
        print(f"\n{'='*80}")
        print("EXPLAINABILITY ANALYSIS (Ensemble Model)")
        print(f"{'='*80}")
        
        try:
            # Load the trained ensemble model
            device = get_device("auto")
            model_path = Path("models") / "ensemble_model.pth"
            
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location=device)
                model_config = checkpoint.get("config", {})
                model = SleepModelFactory.create_model("ensemble", model_config)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.to(device)
                
                # Feature names
                feature_names = [
                    "total_sleep_time", "deep_sleep_time", "number_of_awakenings",
                    "snoring_intensity", "sleep_efficiency"
                ]
                
                # Analyze explainability
                analyze_model_explainability(
                    model, X_test, y_test, preprocessor, feature_names,
                    model_name="Ensemble", save_dir="assets"
                )
                
                print("Explainability analysis completed! Check 'assets/' directory for plots.")
                
        except Exception as e:
            logger.error(f"Explainability analysis failed: {str(e)}")
    
    # Demonstrate prediction
    print(f"\n{'='*80}")
    print("SAMPLE PREDICTION")
    print(f"{'='*80}")
    
    # Create a sample input
    sample_input = {
        "total_sleep_time": 7.5,
        "deep_sleep_time": 1.6,
        "number_of_awakenings": 1,
        "snoring_intensity": 0.2,
        "sleep_efficiency": 92.0
    }
    
    print("Sample Sleep Parameters:")
    for key, value in sample_input.items():
        print(f"- {key}: {value}")
    
    # Make prediction with best model
    if results:
        try:
            import pandas as pd
            
            # Prepare input
            input_df = pd.DataFrame([sample_input])
            input_scaled = preprocessor.transform(input_df)
            
            if best_model in ["linear", "rf"]:
                # Load sklearn model
                import pickle
                model_path = Path("models") / f"{best_model}_model.pkl"
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                prediction = model.predict(input_scaled)[0]
                uncertainty = None
                
            else:
                # Load PyTorch model
                model_path = Path("models") / f"{best_model}_model.pth"
                checkpoint = torch.load(model_path, map_location=device)
                model_config = checkpoint.get("config", {})
                model = SleepModelFactory.create_model(best_model, model_config)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.to(device)
                
                model.eval()
                with torch.no_grad():
                    input_tensor = torch.FloatTensor(input_scaled)
                    output = model(input_tensor)
                    
                    if output.shape[1] > 1:
                        prediction = output[0, 0].item()
                        uncertainty = output[0, 1].item()
                    else:
                        prediction = output[0].item()
                        uncertainty = None
            
            print(f"\nPredicted Sleep Quality Score: {prediction:.1f}/100")
            
            if uncertainty is not None:
                print(f"Prediction Uncertainty: {uncertainty:.3f}")
            
            # Quality interpretation
            if prediction >= 80:
                quality = "Excellent"
            elif prediction >= 60:
                quality = "Good"
            elif prediction >= 40:
                quality = "Fair"
            else:
                quality = "Poor"
            
            print(f"Quality Rating: {quality}")
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
    
    print(f"\n{'='*80}")
    print("DEMONSTRATION COMPLETED")
    print("=" * 80)
    print("⚠️  Remember: This is for research/education only, NOT for clinical use!")
    print("=" * 80)


if __name__ == "__main__":
    main()
