"""Evaluation metrics and utilities for sleep quality analysis."""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class SleepEvaluator:
    """Comprehensive evaluator for sleep quality models."""
    
    def __init__(self, save_dir: str = "assets"):
        """Initialize evaluator.
        
        Args:
            save_dir: Directory to save evaluation plots
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_uncertainty: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            y_uncertainty: Uncertainty estimates (optional)
            
        Returns:
            Dict of metric names and values
        """
        metrics = {}
        
        # Basic regression metrics
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics["r2"] = r2_score(y_true, y_pred)
        metrics["mape"] = mean_absolute_percentage_error(y_true, y_pred)
        
        # Additional metrics
        metrics["correlation"] = np.corrcoef(y_true, y_pred)[0, 1]
        
        # Residual statistics
        residuals = y_true - y_pred
        metrics["residual_mean"] = np.mean(residuals)
        metrics["residual_std"] = np.std(residuals)
        
        # Calibration metrics
        metrics["calibration_error"] = self._calculate_calibration_error(y_true, y_pred)
        
        # Uncertainty metrics (if available)
        if y_uncertainty is not None:
            metrics["uncertainty_correlation"] = np.corrcoef(
                np.abs(residuals), y_uncertainty
            )[0, 1]
            metrics["coverage_80"] = self._calculate_coverage(
                y_true, y_pred, y_uncertainty, confidence=0.8
            )
            metrics["coverage_95"] = self._calculate_coverage(
                y_true, y_pred, y_uncertainty, confidence=0.95
            )
        
        return metrics
    
    def _calculate_calibration_error(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Calculate calibration error using binning.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            n_bins: Number of bins for calibration
            
        Returns:
            Calibration error
        """
        # Create bins based on predicted values
        bin_boundaries = np.linspace(y_pred.min(), y_pred.max(), n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        calibration_error = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = (y_pred > bin_lower) & (y_pred <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Calculate accuracy in this bin
                accuracy_in_bin = np.abs(y_true[in_bin] - y_pred[in_bin]).mean()
                avg_confidence_in_bin = np.abs(y_pred[in_bin]).mean()
                
                calibration_error += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
        
        return calibration_error
    
    def _calculate_coverage(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_uncertainty: np.ndarray,
        confidence: float = 0.95
    ) -> float:
        """Calculate prediction interval coverage.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            y_uncertainty: Uncertainty estimates
            confidence: Confidence level
            
        Returns:
            Coverage percentage
        """
        # Calculate prediction intervals
        alpha = 1 - confidence
        z_score = 1.96 if confidence == 0.95 else 1.28  # Approximate
        
        lower_bound = y_pred - z_score * y_uncertainty
        upper_bound = y_pred + z_score * y_uncertainty
        
        # Calculate coverage
        coverage = np.mean((y_true >= lower_bound) & (y_true <= upper_bound))
        
        return coverage
    
    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        save: bool = True
    ) -> None:
        """Plot predictions vs true values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            save: Whether to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        # Scatter plot
        plt.subplot(2, 2, 1)
        plt.scatter(y_true, y_pred, alpha=0.6)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('True Sleep Quality Score')
        plt.ylabel('Predicted Sleep Quality Score')
        plt.title(f'{model_name}: Predictions vs True Values')
        
        # Residuals plot
        plt.subplot(2, 2, 2)
        residuals = y_true - y_pred
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot')
        
        # Distribution comparison
        plt.subplot(2, 2, 3)
        plt.hist(y_true, alpha=0.7, label='True', bins=20)
        plt.hist(y_pred, alpha=0.7, label='Predicted', bins=20)
        plt.xlabel('Sleep Quality Score')
        plt.ylabel('Frequency')
        plt.title('Distribution Comparison')
        plt.legend()
        
        # Error distribution
        plt.subplot(2, 2, 4)
        plt.hist(residuals, bins=20, alpha=0.7)
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.save_dir / f"{model_name.lower()}_predictions.png", dpi=300, bbox_inches='tight')
            plt.savefig(self.save_dir / f"{model_name.lower()}_predictions.pdf", bbox_inches='tight')
        
        plt.show()
    
    def plot_calibration(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        n_bins: int = 10,
        save: bool = True
    ) -> None:
        """Plot calibration curve.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            n_bins: Number of bins
            save: Whether to save the plot
        """
        # Create bins
        bin_boundaries = np.linspace(y_pred.min(), y_pred.max(), n_bins + 1)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            # Find samples in this bin
            in_bin = (y_pred > bin_lower) & (y_pred <= bin_upper)
            
            if in_bin.sum() > 0:
                # Calculate accuracy (1 - normalized MAE) in this bin
                bin_mae = np.abs(y_true[in_bin] - y_pred[in_bin]).mean()
                bin_accuracy = 1 - (bin_mae / 100)  # Normalize by max possible error
                bin_confidence = np.abs(y_pred[in_bin]).mean() / 100  # Normalize by max score
                
                bin_accuracies.append(bin_accuracy)
                bin_confidences.append(bin_confidence)
                bin_counts.append(in_bin.sum())
            else:
                bin_accuracies.append(0)
                bin_confidences.append(0)
                bin_counts.append(0)
        
        # Plot calibration curve
        plt.figure(figsize=(8, 6))
        plt.plot(bin_confidences, bin_accuracies, 'o-', label=model_name)
        plt.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
        plt.xlabel('Confidence')
        plt.ylabel('Accuracy')
        plt.title(f'{model_name}: Calibration Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save:
            plt.savefig(self.save_dir / f"{model_name.lower()}_calibration.png", dpi=300, bbox_inches='tight')
            plt.savefig(self.save_dir / f"{model_name.lower()}_calibration.pdf", bbox_inches='tight')
        
        plt.show()
    
    def plot_uncertainty(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_uncertainty: np.ndarray,
        model_name: str = "Model",
        save: bool = True
    ) -> None:
        """Plot uncertainty analysis.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            y_uncertainty: Uncertainty estimates
            model_name: Name of the model
            save: Whether to save the plot
        """
        residuals = np.abs(y_true - y_pred)
        
        plt.figure(figsize=(12, 4))
        
        # Uncertainty vs residuals
        plt.subplot(1, 3, 1)
        plt.scatter(y_uncertainty, residuals, alpha=0.6)
        plt.xlabel('Uncertainty')
        plt.ylabel('Absolute Residuals')
        plt.title('Uncertainty vs Error')
        
        # Prediction intervals
        plt.subplot(1, 3, 2)
        sorted_indices = np.argsort(y_pred)
        y_pred_sorted = y_pred[sorted_indices]
        y_true_sorted = y_true[sorted_indices]
        y_uncertainty_sorted = y_uncertainty[sorted_indices]
        
        plt.plot(y_pred_sorted, 'b-', label='Predictions')
        plt.fill_between(
            range(len(y_pred_sorted)),
            y_pred_sorted - 1.96 * y_uncertainty_sorted,
            y_pred_sorted + 1.96 * y_uncertainty_sorted,
            alpha=0.3,
            label='95% Confidence Interval'
        )
        plt.scatter(range(len(y_true_sorted)), y_true_sorted, alpha=0.6, color='red', s=10)
        plt.xlabel('Sample Index')
        plt.ylabel('Sleep Quality Score')
        plt.title('Prediction Intervals')
        plt.legend()
        
        # Uncertainty distribution
        plt.subplot(1, 3, 3)
        plt.hist(y_uncertainty, bins=20, alpha=0.7)
        plt.xlabel('Uncertainty')
        plt.ylabel('Frequency')
        plt.title('Uncertainty Distribution')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.save_dir / f"{model_name.lower()}_uncertainty.png", dpi=300, bbox_inches='tight')
            plt.savefig(self.save_dir / f"{model_name.lower()}_uncertainty.pdf", bbox_inches='tight')
        
        plt.show()
    
    def create_leaderboard(
        self,
        results: Dict[str, Dict[str, float]],
        save: bool = True
    ) -> None:
        """Create a model comparison leaderboard.
        
        Args:
            results: Dictionary of model results
            save: Whether to save the leaderboard
        """
        # Convert to DataFrame for easier manipulation
        import pandas as pd
        
        df = pd.DataFrame(results).T
        df = df.round(4)
        
        # Sort by MAE (lower is better)
        df_sorted = df.sort_values('mae')
        
        print("\n" + "="*80)
        print("SLEEP QUALITY PREDICTION LEADERBOARD")
        print("="*80)
        print(df_sorted.to_string())
        print("="*80)
        
        if save:
            df_sorted.to_csv(self.save_dir / "leaderboard.csv")
            logger.info(f"Leaderboard saved to {self.save_dir / 'leaderboard.csv'}")
    
    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "Model",
        is_pytorch: bool = True
    ) -> Dict[str, float]:
        """Comprehensive model evaluation.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            is_pytorch: Whether the model is PyTorch or sklearn
            
        Returns:
            Dict of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}")
        
        # Make predictions
        if is_pytorch:
            model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test)
                outputs = model(X_test_tensor)
                
                if outputs.shape[1] > 1:
                    y_pred = outputs[:, 0].numpy()
                    y_uncertainty = outputs[:, 1].numpy()
                else:
                    y_pred = outputs.squeeze().numpy()
                    y_uncertainty = None
        else:
            y_pred = model.predict(X_test)
            y_uncertainty = None
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_uncertainty)
        
        # Create plots
        self.plot_predictions(y_test, y_pred, model_name)
        self.plot_calibration(y_test, y_pred, model_name)
        
        if y_uncertainty is not None:
            self.plot_uncertainty(y_test, y_pred, y_uncertainty, model_name)
        
        return metrics
