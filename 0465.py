#!/usr/bin/env python3
"""
Sleep Quality Analysis - Healthcare AI Research Project

⚠️ DISCLAIMER: This is for research/education only, NOT for clinical use!

This is the original simple implementation. For the full modernized system, see:
- example.py: Complete demonstration
- scripts/train.py: Training pipeline
- scripts/evaluate.py: Evaluation pipeline
- demo/app.py: Interactive Streamlit demo

Original simple implementation preserved for reference.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

print("=" * 80)
print("SLEEP QUALITY ANALYSIS - ORIGINAL SIMPLE IMPLEMENTATION")
print("=" * 80)
print("⚠️  DISCLAIMER: This is for research/education only, NOT for clinical use!")
print("=" * 80)

# 1. Simulated sleep dataset
np.random.seed(42)
data = {
    "total_sleep_time": np.random.normal(6.5, 1.0, 100),         # in hours
    "deep_sleep_time": np.random.normal(1.2, 0.4, 100),          # in hours
    "number_of_awakenings": np.random.randint(0, 6, 100),        
    "snoring_intensity": np.random.uniform(0, 1, 100),           
    "sleep_efficiency": np.random.normal(85, 10, 100),           # %
    "sleep_quality_score": np.random.normal(75, 10, 100)         # target score out of 100
}
df = pd.DataFrame(data)
 
# 2. Features and target
X = df.drop("sleep_quality_score", axis=1)
y = df["sleep_quality_score"]
 
# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
# 4. Train regression model
model = LinearRegression()
model.fit(X_train, y_train)
 
# 5. Evaluate model
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
print(f"Mean Absolute Error in Sleep Score Prediction: {mae:.2f}")
 
# 6. Predict on new input
new_sample = pd.DataFrame([{
    "total_sleep_time": 7.0,
    "deep_sleep_time": 1.4,
    "number_of_awakenings": 2,
    "snoring_intensity": 0.3,
    "sleep_efficiency": 90
}])
predicted_score = model.predict(new_sample)[0]
print(f"\nPredicted Sleep Quality Score: {predicted_score:.1f} / 100")

print("\n" + "=" * 80)
print("For the full modernized system with advanced models, see:")
print("- python example.py: Complete demonstration")
print("- python scripts/train.py: Training pipeline")
print("- streamlit run demo/app.py: Interactive demo")
print("=" * 80)
print("⚠️  Remember: This is for research/education only, NOT for clinical use!")
print("=" * 80)