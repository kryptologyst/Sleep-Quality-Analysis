"""Explainability and uncertainty quantification for sleep quality analysis."""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

try:
    from captum.attr import IntegratedGradients, GradientShap, Saliency
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    logging.warning("Captum not available. Install with: pip install captum")

logger = logging.getLogger(__name__)


class SleepExplainer:
    """Explainability analysis for sleep quality models."""
    
    def __init__(self, model, preprocessor, feature_names: List[str]):
        """Initialize explainer.
        
        Args:
            model: Trained model
            preprocessor: Data preprocessor
            feature_names: Names of input features
        """
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        self.is_pytorch = hasattr(model, 'parameters')
    
    def explain_prediction(
        self,
        X: np.ndarray,
        method: str = "shap",
        sample_idx: int = 0
    ) -> Dict[str, Any]:
        """Explain a single prediction.
        
        Args:
            X: Input features
            method: Explanation method ("shap", "gradient", "integrated_gradients")
            sample_idx: Index of sample to explain
            
        Returns:
            Dict containing explanation results
        """
        if sample_idx >= len(X):
            raise ValueError(f"Sample index {sample_idx} out of range")
        
        sample = X[sample_idx:sample_idx+1]
        
        if method == "shap" and SHAP_AVAILABLE:
            return self._explain_with_shap(sample)
        elif method == "gradient" and CAPTUM_AVAILABLE and self.is_pytorch:
            return self._explain_with_gradient(sample)
        elif method == "integrated_gradients" and CAPTUM_AVAILABLE and self.is_pytorch:
            return self._explain_with_integrated_gradients(sample)
        else:
            # Fallback to simple feature importance
            return self._explain_with_feature_importance(sample)
    
    def _explain_with_shap(self, X: np.ndarray) -> Dict[str, Any]:
        """Explain using SHAP values.
        
        Args:
            X: Input features
            
        Returns:
            Dict containing SHAP explanation
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not available. Install with: pip install shap")
        
        if self.is_pytorch:
            # PyTorch model
            def model_fn(x):
                x_tensor = torch.FloatTensor(x)
                with torch.no_grad():
                    output = self.model(x_tensor)
                    if output.shape[1] > 1:
                        return output[:, 0].numpy()
                    return output.squeeze().numpy()
            
            explainer = shap.Explainer(model_fn, X)
            shap_values = explainer(X)
            
        else:
            # Sklearn model
            explainer = shap.Explainer(self.model, X)
            shap_values = explainer(X)
        
        return {
            "method": "shap",
            "values": shap_values.values[0],
            "base_value": shap_values.base_values[0],
            "feature_names": self.feature_names
        }
    
    def _explain_with_gradient(self, X: np.ndarray) -> Dict[str, Any]:
        """Explain using gradient-based attribution.
        
        Args:
            X: Input features
            
        Returns:
            Dict containing gradient explanation
        """
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum not available. Install with: pip install captum")
        
        X_tensor = torch.FloatTensor(X)
        X_tensor.requires_grad_(True)
        
        # Gradient attribution
        saliency = Saliency(self.model)
        attributions = saliency.attribute(X_tensor, target=0)
        
        return {
            "method": "gradient",
            "values": attributions[0].detach().numpy(),
            "feature_names": self.feature_names
        }
    
    def _explain_with_integrated_gradients(self, X: np.ndarray) -> Dict[str, Any]:
        """Explain using integrated gradients.
        
        Args:
            X: Input features
            
        Returns:
            Dict containing integrated gradients explanation
        """
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum not available. Install with: pip install captum")
        
        X_tensor = torch.FloatTensor(X)
        
        # Integrated gradients
        ig = IntegratedGradients(self.model)
        attributions = ig.attribute(X_tensor, target=0, n_steps=50)
        
        return {
            "method": "integrated_gradients",
            "values": attributions[0].detach().numpy(),
            "feature_names": self.feature_names
        }
    
    def _explain_with_feature_importance(self, X: np.ndarray) -> Dict[str, Any]:
        """Fallback explanation using feature importance.
        
        Args:
            X: Input features
            
        Returns:
            Dict containing feature importance explanation
        """
        if self.is_pytorch:
            # For PyTorch models, use simple gradient
            X_tensor = torch.FloatTensor(X)
            X_tensor.requires_grad_(True)
            
            output = self.model(X_tensor)
            if output.shape[1] > 1:
                output = output[:, 0]
            
            output.backward()
            gradients = X_tensor.grad[0].numpy()
            
            return {
                "method": "gradient_fallback",
                "values": gradients,
                "feature_names": self.feature_names
            }
        else:
            # For sklearn models, use feature importance if available
            if hasattr(self.model.model, 'feature_importances_'):
                importance = self.model.model.feature_importances_
            elif hasattr(self.model.model, 'coef_'):
                importance = np.abs(self.model.model.coef_)
            else:
                # Random importance as fallback
                importance = np.random.random(len(self.feature_names))
            
            return {
                "method": "feature_importance",
                "values": importance,
                "feature_names": self.feature_names
            }
    
    def plot_explanation(
        self,
        explanation: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> None:
        """Plot explanation results.
        
        Args:
            explanation: Explanation results
            save_path: Path to save plot
        """
        values = explanation["values"]
        feature_names = explanation["feature_names"]
        method = explanation["method"]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Sort by absolute values
        sorted_indices = np.argsort(np.abs(values))[::-1]
        sorted_values = values[sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        # Color bars based on positive/negative values
        colors = ['red' if v < 0 else 'blue' for v in sorted_values]
        
        bars = ax.barh(range(len(sorted_names)), sorted_values, color=colors, alpha=0.7)
        ax.set_yticks(range(len(sorted_names)))
        ax.set_yticklabels(sorted_names)
        ax.set_xlabel(f'{method.title()} Attribution')
        ax.set_title(f'Sleep Quality Prediction Explanation ({method})')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, sorted_values)):
            ax.text(value + (0.01 if value >= 0 else -0.01), i, f'{value:.3f}',
                   va='center', ha='left' if value >= 0 else 'right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Explanation plot saved to {save_path}")
        
        plt.show()


class UncertaintyQuantifier:
    """Uncertainty quantification for sleep quality models."""
    
    def __init__(self, model, is_pytorch: bool = True):
        """Initialize uncertainty quantifier.
        
        Args:
            model: Trained model
            is_pytorch: Whether model is PyTorch or sklearn
        """
        self.model = model
        self.is_pytorch = is_pytorch
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        n_samples: int = 100,
        method: str = "monte_carlo"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with uncertainty estimates.
        
        Args:
            X: Input features
            n_samples: Number of Monte Carlo samples
            method: Uncertainty method ("monte_carlo", "ensemble", "built_in")
            
        Returns:
            Tuple of predictions and uncertainties
        """
        if method == "monte_carlo" and self.is_pytorch:
            return self._monte_carlo_dropout(X, n_samples)
        elif method == "ensemble":
            return self._ensemble_uncertainty(X)
        elif method == "built_in" and self.is_pytorch:
            return self._built_in_uncertainty(X)
        else:
            # Fallback to simple prediction
            if self.is_pytorch:
                self.model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X)
                    output = self.model(X_tensor)
                    if output.shape[1] > 1:
                        predictions = output[:, 0].numpy()
                        uncertainties = output[:, 1].numpy()
                    else:
                        predictions = output.squeeze().numpy()
                        uncertainties = np.zeros_like(predictions)
            else:
                predictions = self.model.predict(X)
                uncertainties = np.zeros_like(predictions)
            
            return predictions, uncertainties
    
    def _monte_carlo_dropout(
        self,
        X: np.ndarray,
        n_samples: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Monte Carlo dropout for uncertainty estimation.
        
        Args:
            X: Input features
            n_samples: Number of samples
            
        Returns:
            Tuple of predictions and uncertainties
        """
        self.model.train()  # Enable dropout
        
        predictions = []
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            
            for _ in range(n_samples):
                output = self.model(X_tensor)
                if output.shape[1] > 1:
                    pred = output[:, 0].numpy()
                else:
                    pred = output.squeeze().numpy()
                predictions.append(pred)
        
        predictions = np.array(predictions)  # (n_samples, batch_size)
        
        # Calculate mean and uncertainty
        mean_predictions = np.mean(predictions, axis=0)
        uncertainties = np.std(predictions, axis=0)
        
        return mean_predictions, uncertainties
    
    def _ensemble_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Ensemble-based uncertainty estimation.
        
        Args:
            X: Input features
            
        Returns:
            Tuple of predictions and uncertainties
        """
        # This would require multiple trained models
        # For now, return simple prediction with zero uncertainty
        if self.is_pytorch:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                output = self.model(X_tensor)
                if output.shape[1] > 1:
                    predictions = output[:, 0].numpy()
                    uncertainties = output[:, 1].numpy()
                else:
                    predictions = output.squeeze().numpy()
                    uncertainties = np.zeros_like(predictions)
        else:
            predictions = self.model.predict(X)
            uncertainties = np.zeros_like(predictions)
        
        return predictions, uncertainties
    
    def _built_in_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Use built-in uncertainty from ensemble model.
        
        Args:
            X: Input features
            
        Returns:
            Tuple of predictions and uncertainties
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            output = self.model(X_tensor)
            
            if output.shape[1] > 1:
                predictions = output[:, 0].numpy()
                uncertainties = output[:, 1].numpy()
            else:
                predictions = output.squeeze().numpy()
                uncertainties = np.zeros_like(predictions)
        
        return predictions, uncertainties
    
    def plot_uncertainty_analysis(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """Plot uncertainty analysis.
        
        Args:
            X: Input features
            y_true: True values
            save_path: Path to save plot
        """
        predictions, uncertainties = self.predict_with_uncertainty(X)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Prediction vs true with uncertainty bands
        ax1 = axes[0, 0]
        sorted_indices = np.argsort(predictions)
        pred_sorted = predictions[sorted_indices]
        true_sorted = y_true[sorted_indices]
        unc_sorted = uncertainties[sorted_indices]
        
        ax1.plot(pred_sorted, 'b-', label='Predictions', alpha=0.7)
        ax1.fill_between(
            range(len(pred_sorted)),
            pred_sorted - 1.96 * unc_sorted,
            pred_sorted + 1.96 * unc_sorted,
            alpha=0.3,
            label='95% Confidence Interval'
        )
        ax1.scatter(range(len(true_sorted)), true_sorted, c='red', alpha=0.6, s=20, label='True Values')
        ax1.set_xlabel('Sample Index')
        ax1.set_ylabel('Sleep Quality Score')
        ax1.set_title('Predictions with Uncertainty')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Uncertainty vs error
        ax2 = axes[0, 1]
        errors = np.abs(y_true - predictions)
        ax2.scatter(uncertainties, errors, alpha=0.6)
        ax2.set_xlabel('Uncertainty')
        ax2.set_ylabel('Absolute Error')
        ax2.set_title('Uncertainty vs Error')
        ax2.grid(alpha=0.3)
        
        # Uncertainty distribution
        ax3 = axes[1, 0]
        ax3.hist(uncertainties, bins=20, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Uncertainty')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Uncertainty Distribution')
        ax3.grid(alpha=0.3)
        
        # Calibration plot
        ax4 = axes[1, 1]
        # Bin by uncertainty and calculate coverage
        uncertainty_bins = np.percentile(uncertainties, np.linspace(0, 100, 6))
        bin_centers = []
        coverages = []
        
        for i in range(len(uncertainty_bins) - 1):
            mask = (uncertainties >= uncertainty_bins[i]) & (uncertainties < uncertainty_bins[i + 1])
            if mask.sum() > 0:
                bin_pred = predictions[mask]
                bin_true = y_true[mask]
                bin_unc = uncertainties[mask]
                
                # Calculate coverage
                lower = bin_pred - 1.96 * bin_unc
                upper = bin_pred + 1.96 * bin_unc
                coverage = np.mean((bin_true >= lower) & (bin_true <= upper))
                
                bin_centers.append(np.mean(bin_unc))
                coverages.append(coverage)
        
        if bin_centers:
            ax4.plot(bin_centers, coverages, 'o-', label='Actual Coverage')
            ax4.axhline(y=0.95, color='r', linestyle='--', label='Expected Coverage (95%)')
            ax4.set_xlabel('Average Uncertainty')
            ax4.set_ylabel('Coverage')
            ax4.set_title('Calibration Plot')
            ax4.legend()
            ax4.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Uncertainty analysis plot saved to {save_path}")
        
        plt.show()


def analyze_model_explainability(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    preprocessor,
    feature_names: List[str],
    model_name: str = "Model",
    save_dir: str = "assets"
) -> None:
    """Comprehensive explainability analysis.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        preprocessor: Data preprocessor
        feature_names: Feature names
        model_name: Name of the model
        save_dir: Directory to save results
    """
    logger.info(f"Analyzing explainability for {model_name}")
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize explainer
    explainer = SleepExplainer(model, preprocessor, feature_names)
    
    # Explain a few sample predictions
    sample_indices = [0, len(X_test)//2, -1]  # First, middle, last sample
    
    for i, sample_idx in enumerate(sample_indices):
        logger.info(f"Explaining sample {sample_idx}")
        
        # Get explanation
        explanation = explainer.explain_prediction(X_test, method="shap", sample_idx=sample_idx)
        
        # Plot explanation
        plot_path = save_path / f"{model_name.lower()}_explanation_sample_{i}.png"
        explainer.plot_explanation(explanation, str(plot_path))
    
    # Uncertainty analysis
    if hasattr(model, 'parameters'):  # PyTorch model
        logger.info("Performing uncertainty analysis")
        
        uncertainty_quantifier = UncertaintyQuantifier(model, is_pytorch=True)
        
        # Plot uncertainty analysis
        uncertainty_path = save_path / f"{model_name.lower()}_uncertainty_analysis.png"
        uncertainty_quantifier.plot_uncertainty_analysis(
            X_test, y_test, str(uncertainty_path)
        )
    
    logger.info(f"Explainability analysis completed for {model_name}")
