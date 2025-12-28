"""Streamlit demo application for sleep quality analysis."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import SleepDataGenerator, SleepDataPreprocessor
from models import SleepModelFactory, SklearnModelWrapper
from training import SleepTrainer, create_data_loaders
from evaluation import SleepEvaluator
from utils import set_seed, get_device, Config

# Page configuration
st.set_page_config(
    page_title="Sleep Quality Analysis Demo",
    page_icon="😴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer banner
st.markdown("""
<div class="disclaimer">
    <h4>⚠️ DISCLAIMER</h4>
    <p><strong>THIS IS A RESEARCH DEMONSTRATION ONLY</strong></p>
    <ul>
        <li>NOT for clinical diagnosis or medical advice</li>
        <li>NOT FDA approved or validated for clinical use</li>
        <li>Results should not be used for medical decision-making</li>
        <li>Always consult qualified healthcare professionals for sleep-related concerns</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">😴 Sleep Quality Analysis Demo</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.header("Configuration")

# Model selection
model_name = st.sidebar.selectbox(
    "Select Model",
    ["linear", "rf", "cnn", "lstm", "transformer", "ensemble"],
    index=5
)

# Data parameters
st.sidebar.subheader("Data Parameters")
n_samples = st.sidebar.slider("Number of Samples", 100, 2000, 1000)
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)

# Training parameters
st.sidebar.subheader("Training Parameters")
epochs = st.sidebar.slider("Epochs", 10, 200, 100)
learning_rate = st.sidebar.selectbox("Learning Rate", [0.001, 0.01, 0.1], index=0)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)

# Initialize session state
if "data_generated" not in st.session_state:
    st.session_state.data_generated = False
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "results" not in st.session_state:
    st.session_state.results = {}

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🤖 Model Training", "📈 Evaluation", "🔮 Prediction"])

with tab1:
    st.header("Data Overview")
    
    if st.button("Generate Sleep Data", type="primary"):
        with st.spinner("Generating synthetic sleep data..."):
            # Set seed for reproducibility
            set_seed(42)
            
            # Generate data
            generator = SleepDataGenerator(seed=42)
            df = generator.generate_sleep_data(n_samples)
            
            # Store in session state
            st.session_state.df = df
            st.session_state.data_generated = True
            
            st.success(f"Generated {n_samples} sleep quality samples!")
    
    if st.session_state.data_generated:
        df = st.session_state.df
        
        # Data summary
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(df))
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            st.metric("Avg Sleep Quality", f"{df['sleep_quality_score'].mean():.1f}")
        with col4:
            st.metric("Quality Range", f"{df['sleep_quality_score'].min():.1f} - {df['sleep_quality_score'].max():.1f}")
        
        # Data visualization
        st.subheader("Data Distribution")
        
        # Feature distributions
        feature_cols = [col for col in df.columns if col != "sleep_quality_score"]
        
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=feature_cols + ["Sleep Quality Score"],
            specs=[[{"secondary_y": False}] * 3, [{"secondary_y": False}] * 3]
        )
        
        for i, col in enumerate(feature_cols + ["sleep_quality_score"]):
            row = i // 3 + 1
            col_idx = i % 3 + 1
            
            fig.add_trace(
                go.Histogram(x=df[col], name=col, showlegend=False),
                row=row, col=col_idx
            )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("Feature Correlations")
        corr_matrix = df.corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Sample data
        st.subheader("Sample Data")
        st.dataframe(df.head(10), use_container_width=True)

with tab2:
    st.header("Model Training")
    
    if not st.session_state.data_generated:
        st.warning("Please generate data first in the Data Overview tab.")
    else:
        df = st.session_state.df
        
        if st.button("Train Model", type="primary"):
            with st.spinner(f"Training {model_name} model..."):
                try:
                    # Prepare data
                    from data import prepare_data
                    
                    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
                        df, test_size=test_size, val_size=0.2, random_seed=42
                    )
                    
                    # Store test data
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.preprocessor = preprocessor
                    
                    # Train model
                    if model_name in ["linear", "rf"]:
                        # Sklearn models
                        model = SklearnModelWrapper(model_name)
                        model.fit(X_train, y_train)
                        
                        # Store model
                        st.session_state.model = model
                        st.session_state.model_name = model_name
                        st.session_state.is_pytorch = False
                        
                        st.success(f"{model_name.upper()} model trained successfully!")
                        
                    else:
                        # PyTorch models
                        device = get_device("auto")
                        
                        # Model configuration
                        model_config = {
                            "input_dim": X_train.shape[1],
                            "hidden_dim": 64,
                            "num_layers": 2,
                            "dropout": 0.1,
                            "learning_rate": learning_rate,
                            "batch_size": batch_size,
                            "early_stopping_patience": 10
                        }
                        
                        # Create model
                        model = SleepModelFactory.create_model(model_name, model_config)
                        
                        # Create data loaders
                        train_loader, val_loader = create_data_loaders(
                            X_train, y_train, X_val, y_val, batch_size
                        )
                        
                        # Train model
                        trainer = SleepTrainer(model, device, model_config)
                        history = trainer.train(train_loader, val_loader, epochs)
                        
                        # Store model and history
                        st.session_state.model = model
                        st.session_state.trainer = trainer
                        st.session_state.history = history
                        st.session_state.model_name = model_name
                        st.session_state.is_pytorch = True
                        
                        st.success(f"{model_name.upper()} model trained successfully!")
                    
                    st.session_state.model_trained = True
                    
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
        
        if st.session_state.model_trained and st.session_state.is_pytorch:
            # Training history visualization
            history = st.session_state.history
            
            st.subheader("Training History")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Loss plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=history["train_losses"],
                    mode='lines',
                    name='Training Loss',
                    line=dict(color='blue')
                ))
                fig.add_trace(go.Scatter(
                    y=history["val_losses"],
                    mode='lines',
                    name='Validation Loss',
                    line=dict(color='red')
                ))
                fig.update_layout(
                    title="Training and Validation Loss",
                    xaxis_title="Epoch",
                    yaxis_title="Loss"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Metrics plot
                val_mae = [m["mae"] for m in history["val_metrics"]]
                val_r2 = [m["r2"] for m in history["val_metrics"]]
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=val_mae,
                    mode='lines',
                    name='Validation MAE',
                    line=dict(color='green')
                ))
                fig.add_trace(go.Scatter(
                    y=val_r2,
                    mode='lines',
                    name='Validation R²',
                    line=dict(color='orange'),
                    yaxis='y2'
                ))
                fig.update_layout(
                    title="Validation Metrics",
                    xaxis_title="Epoch",
                    yaxis=dict(title="MAE", side="left"),
                    yaxis2=dict(title="R²", side="right", overlaying="y")
                )
                st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Model Evaluation")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first in the Model Training tab.")
    else:
        if st.button("Evaluate Model", type="primary"):
            with st.spinner("Evaluating model..."):
                try:
                    # Get test data
                    X_test = st.session_state.X_test
                    y_test = st.session_state.y_test
                    
                    # Evaluate model
                    evaluator = SleepEvaluator()
                    metrics = evaluator.evaluate_model(
                        st.session_state.model,
                        X_test,
                        y_test,
                        st.session_state.model_name,
                        st.session_state.is_pytorch
                    )
                    
                    # Store results
                    st.session_state.results[st.session_state.model_name] = metrics
                    
                    # Display metrics
                    st.subheader("Evaluation Results")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("MAE", f"{metrics['mae']:.3f}")
                    with col2:
                        st.metric("RMSE", f"{metrics['rmse']:.3f}")
                    with col3:
                        st.metric("R²", f"{metrics['r2']:.3f}")
                    with col4:
                        st.metric("Correlation", f"{metrics['correlation']:.3f}")
                    
                    # Additional metrics
                    st.subheader("Additional Metrics")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("MAPE", f"{metrics['mape']:.1f}%")
                    with col2:
                        st.metric("Calibration Error", f"{metrics['calibration_error']:.3f}")
                    with col3:
                        st.metric("Residual Std", f"{metrics['residual_std']:.3f}")
                    
                    st.success("Model evaluation completed!")
                    
                except Exception as e:
                    st.error(f"Evaluation failed: {str(e)}")
        
        # Model comparison
        if len(st.session_state.results) > 1:
            st.subheader("Model Comparison")
            
            # Create comparison table
            results_df = pd.DataFrame(st.session_state.results).T
            results_df = results_df.round(4)
            
            # Sort by MAE
            results_df_sorted = results_df.sort_values('mae')
            
            st.dataframe(results_df_sorted, use_container_width=True)
            
            # Comparison plot
            metrics_to_plot = ['mae', 'rmse', 'r2']
            
            fig = go.Figure()
            
            for metric in metrics_to_plot:
                fig.add_trace(go.Bar(
                    name=metric.upper(),
                    x=results_df_sorted.index,
                    y=results_df_sorted[metric]
                ))
            
            fig.update_layout(
                title="Model Comparison",
                xaxis_title="Model",
                yaxis_title="Metric Value",
                barmode='group'
            )
            
            st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Sleep Quality Prediction")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first in the Model Training tab.")
    else:
        st.subheader("Input Sleep Parameters")
        
        # Input form
        col1, col2 = st.columns(2)
        
        with col1:
            total_sleep_time = st.slider(
                "Total Sleep Time (hours)",
                min_value=3.0,
                max_value=12.0,
                value=7.0,
                step=0.1
            )
            
            deep_sleep_time = st.slider(
                "Deep Sleep Time (hours)",
                min_value=0.5,
                max_value=3.0,
                value=1.4,
                step=0.1
            )
            
            number_of_awakenings = st.slider(
                "Number of Awakenings",
                min_value=0,
                max_value=8,
                value=2
            )
        
        with col2:
            snoring_intensity = st.slider(
                "Snoring Intensity",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.1
            )
            
            sleep_efficiency = st.slider(
                "Sleep Efficiency (%)",
                min_value=50.0,
                max_value=100.0,
                value=85.0,
                step=1.0
            )
        
        # Create input data
        input_data = {
            "total_sleep_time": total_sleep_time,
            "deep_sleep_time": deep_sleep_time,
            "number_of_awakenings": number_of_awakenings,
            "snoring_intensity": snoring_intensity,
            "sleep_efficiency": sleep_efficiency
        }
        
        if st.button("Predict Sleep Quality", type="primary"):
            try:
                # Prepare input
                input_df = pd.DataFrame([input_data])
                input_scaled = st.session_state.preprocessor.transform(input_df)
                
                # Make prediction
                if st.session_state.is_pytorch:
                    model = st.session_state.model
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
                else:
                    model = st.session_state.model
                    prediction = model.predict(input_scaled)[0]
                    uncertainty = None
                
                # Display results
                st.subheader("Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Predicted Sleep Quality",
                        f"{prediction:.1f}/100",
                        delta=None
                    )
                
                with col2:
                    # Quality interpretation
                    if prediction >= 80:
                        quality_text = "Excellent"
                        quality_color = "green"
                    elif prediction >= 60:
                        quality_text = "Good"
                        quality_color = "blue"
                    elif prediction >= 40:
                        quality_text = "Fair"
                        quality_color = "orange"
                    else:
                        quality_text = "Poor"
                        quality_color = "red"
                    
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Quality Rating</h4>
                        <p style="color: {quality_color}; font-size: 1.5rem; font-weight: bold;">
                            {quality_text}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    if uncertainty is not None:
                        st.metric(
                            "Prediction Uncertainty",
                            f"{uncertainty:.3f}",
                            delta=None
                        )
                
                # Recommendations
                st.subheader("Recommendations")
                
                recommendations = []
                
                if total_sleep_time < 7:
                    recommendations.append("Consider increasing total sleep time to 7-9 hours")
                
                if deep_sleep_time < 1.2:
                    recommendations.append("Try to improve deep sleep quality through better sleep hygiene")
                
                if number_of_awakenings > 3:
                    recommendations.append("Minimize sleep disruptions by creating a quiet, dark environment")
                
                if snoring_intensity > 0.5:
                    recommendations.append("Consider consulting a healthcare provider about snoring")
                
                if sleep_efficiency < 85:
                    recommendations.append("Improve sleep efficiency by reducing time spent awake in bed")
                
                if not recommendations:
                    recommendations.append("Your sleep parameters look good! Keep up the healthy sleep habits.")
                
                for i, rec in enumerate(recommendations, 1):
                    st.write(f"{i}. {rec}")
                
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>Sleep Quality Analysis Demo - Research Demonstration Only</p>
    <p>Not for clinical use. Always consult healthcare professionals for medical advice.</p>
</div>
""", unsafe_allow_html=True)
