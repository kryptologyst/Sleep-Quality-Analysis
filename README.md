# Sleep Quality Analysis - Healthcare AI Research Project

## DISCLAIMER

**THIS IS A RESEARCH DEMONSTRATION PROJECT ONLY**

- This project is for educational and research purposes
- NOT for clinical diagnosis or medical advice
- NOT FDA approved or validated for clinical use
- Results should not be used for medical decision-making
- Always consult qualified healthcare professionals for sleep-related concerns

## Overview

This project implements advanced machine learning models for sleep quality analysis using simulated wearable sensor data. It demonstrates modern approaches to time series analysis in healthcare, including:

- Multiple model architectures (Linear Regression, Random Forest, 1D CNN, LSTM, Transformer)
- Comprehensive evaluation metrics for sleep quality prediction
- Explainability and uncertainty quantification
- Interactive web demo for model exploration

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the training pipeline:**
   ```bash
   python scripts/train.py --config configs/default.yaml
   ```

3. **Launch the interactive demo:**
   ```bash
   streamlit run demo/app.py
   ```

4. **Run evaluation:**
   ```bash
   python scripts/evaluate.py --model_path models/best_model.pth
   ```

## Dataset

The project uses synthetic sleep data that simulates real wearable sensor measurements:

- **Total Sleep Time**: Hours of sleep per night
- **Deep Sleep Time**: Hours of deep sleep
- **Number of Awakenings**: Sleep interruptions
- **Snoring Intensity**: Continuous measure (0-1)
- **Sleep Efficiency**: Percentage of time asleep vs in bed
- **Sleep Quality Score**: Target variable (0-100)

## Models

- **Baseline**: Linear Regression, Random Forest
- **Deep Learning**: 1D CNN, LSTM, Transformer
- **Ensemble**: Multiple model combination

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- R² Score
- Calibration metrics
- Uncertainty quantification

## Repository Structure

```
├── src/                    # Source code
│   ├── models/            # Model implementations
│   ├── data/              # Data loading and preprocessing
│   ├── training/          # Training loops and utilities
│   ├── evaluation/        # Evaluation metrics and utilities
│   └── utils/             # General utilities
├── configs/               # Configuration files
├── scripts/               # Training and evaluation scripts
├── demo/                  # Streamlit demo application
├── tests/                 # Unit tests
├── assets/                # Generated plots and results
└── models/                # Saved model checkpoints
```

## Configuration

Models and training can be configured via YAML files in `configs/`. See `configs/default.yaml` for available options.

## Privacy and Ethics

- All data is synthetic and contains no real patient information
- No PHI/PII is logged or stored
- De-identification utilities are included for demonstration
- Bias and fairness analysis included in evaluation

## Contributing

This is a research demonstration project. For contributions:

1. Follow the coding standards (black, ruff)
2. Add type hints and docstrings
3. Include tests for new functionality
4. Update documentation as needed

## License

This project is for educational and research purposes only.
# Sleep-Quality-Analysis
