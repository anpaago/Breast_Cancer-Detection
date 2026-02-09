
import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with enhanced styling and drag effects
st.markdown("""
<style>
    .prediction-benign {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 30px;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    .prediction-malignant {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 30px;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.3);
    }
    .scale-container {
        background-color: #f3f4f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .category-header {
        background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
        font-weight: bold;
        cursor: pointer;
        transition: all 0.3s ease;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .category-header:hover {
        background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%);
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    .feature-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 10px;
        border-left: 4px solid #0ea5e9;
        transition: all 0.3s ease;
        cursor: grab;
    }
    .feature-card:hover {
        box-shadow: 0 4px 12px rgba(6, 182, 212, 0.3);
        transform: translateY(-2px);
    }
    .feature-card:active {
        cursor: grabbing;
    }
    .arrow-icon {
        display: inline-block;
        transition: transform 0.3s ease;
    }
    .arrow-icon.rotated {
        transform: rotate(90deg);
    }
    .feature-viz-card {
        background: linear-gradient(135deg, #f3e8ff 0%, #ede9fe 100%);
        padding: 15px;
        border-radius: 10px;
        border: 2px solid #a78bfa;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model_cached():
    return load_model('best_mlp.keras')

@st.cache_resource
def load_scaler_cached():
    return joblib.load('scaler.joblib')

model = load_model_cached()
scaler = load_scaler_cached()

# Feature names
feature_names = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness',
    'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error',
    'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
    'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

feature_categories = {
    'Mean Features': feature_names[:10],
    'Error Features': feature_names[10:20],
    'Worst Features': feature_names[20:30]
}

def predict_sample(input_dict):
    """Make prediction for a single sample"""
    user_input_df = pd.DataFrame([input_dict])
    user_input_scaled = scaler.transform(user_input_df[feature_names])
    prediction_proba = model.predict(user_input_scaled, verbose=0)[0][0]
    return prediction_proba

def draw_prediction_scale(benign_prob, malignant_prob):
    """Draw a horizontal scale for prediction"""
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=['Prediction'],
        x=[malignant_prob],
        orientation='h',
        name='Malignant',
        marker=dict(color='#ef4444'),
        hovertemplate='Malignant: %{x:.2f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Bar(
        y=['Prediction'],
        x=[benign_prob],
        orientation='h',
        name='Benign',
        marker=dict(color='#10b981'),
        hovertemplate='Benign: %{x:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        barmode='stack',
        showlegend=True,
        height=120,
        margin=dict(l=100, r=50, t=20, b=20),
        xaxis=dict(range=[0, 100], title='Probability %'),
        yaxis=dict(showticklabels=False),
        hovermode='x unified'
    )
    
    return fig

def draw_feature_comparison(input_dict, category_name):
    """Draw feature visualization for a category"""
    fig = go.Figure(data=[
        go.Bar(
            y=list(input_dict.keys()),
            x=list(input_dict.values()),
            orientation='h',
            marker=dict(
                color=list(input_dict.values()),
                colorscale='Viridis',
                showscale=False
            ),
            hovertemplate='%{y}: %{x:.4f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=f'{category_name} Values',
        xaxis_title='Feature Value',
        yaxis_title='Feature Name',
        height=300,
        showlegend=False,
        margin=dict(l=150, r=20, t=40, b=20)
    )
    
    return fig

# Sidebar Navigation
st.sidebar.title("🏥 Navigation")
page = st.sidebar.radio("Select Mode:", ["Home", "Single Prediction", "Batch Prediction", "About"])

# HOME PAGE
if page == "Home":
    st.title("🏥 Breast Cancer Prediction System")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Features", "30", "Cell Nuclei Characteristics")
    with col2:
        st.metric("Model", "Deep Neural Network", "TensorFlow/Keras")
    with col3:
        st.metric("Mode", "Ready", "✅ Active")
    
    st.markdown("---")
    st.subheader("📋 Available Prediction Modes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔬 Single Prediction
        - Enter values for individual tissue sample
        - Get instant prediction with confidence score
        - Visual line scale for easy interpretation
        - Interactive feature visualization
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Batch Prediction
        - Upload CSV file with multiple samples
        - Process all samples at once
        - Download results as CSV
        - Compare multiple predictions
        """)
    
    st.markdown("---")
    st.subheader("🎯 Feature Categories (30 Total)")
    
    # Display expandable feature categories
    for category_name, features in feature_categories.items():
        with st.expander(f"➡️ {category_name} ({len(features)} features)", expanded=False):
            cols = st.columns(2)
            for i, feat in enumerate(features):
                with cols[i % 2]:
                    st.caption(f"• {feat.title()}")
    
    st.markdown("---")
    st.info("👉 Go to 'Single Prediction' to analyze a tissue sample or 'Batch Prediction' to process multiple samples!")

# SINGLE PREDICTION PAGE
elif page == "Single Prediction":
    st.title("🔬 Single Sample Prediction")
    st.markdown("Enter the cell nuclei characteristics below to get a prediction")
    st.markdown("---")
    
    input_data = {}
    category_data = {}
    
    # Create expandable sections for each feature category
    for category_name, features in feature_categories.items():
        with st.expander(f"➡️ {category_name} ({len(features)} values)", expanded=True):
            cols = st.columns(2)
            category_values = {}
            for i, feature in enumerate(features):
                with cols[i % 2]:
                    category_values[feature] = st.number_input(
                        f"{feature.title()}",
                        value=0.0,
                        step=0.1,
                        format="%.4f",
                        key=f"{category_name}_{i}"
                    )
            category_data[category_name] = category_values
            input_data.update(category_values)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("🎯 Predict", use_container_width=True, type="primary")
    
    if predict_btn:
        benign_prob_raw = predict_sample(input_data)
        malignant_prob_raw = 1 - benign_prob_raw
        
        benign_prob = benign_prob_raw * 100
        malignant_prob = malignant_prob_raw * 100
        
        st.markdown("---")
        st.subheader("📊 Prediction Result")
        
        # Prediction scale
        st.markdown("<div class='scale-container'>", unsafe_allow_html=True)
        st.write("**Probability Scale:**")
        fig_scale = draw_prediction_scale(benign_prob, malignant_prob)
        st.plotly_chart(fig_scale, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Main prediction box
        if benign_prob > malignant_prob:
            st.markdown(f"""
            <div class='prediction-benign'>
                <h2>✅ BENIGN</h2>
                <h3>{benign_prob:.2f}% Confidence</h3>
                <p>The tissue sample is likely benign based on the provided features.</p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f"""
            <div class='prediction-malignant'>
                <h2>⚠️ MALIGNANT</h2>
                <h3>{malignant_prob:.2f}% Confidence</h3>
                <p>The tissue sample may be malignant. Please consult a medical professional.</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Feature visualization for each category
        st.subheader("📈 Feature Visualizations by Category")
        
        viz_cols = st.columns(len(category_data))
        for idx, (category_name, cat_values) in enumerate(category_data.items()):
            with viz_cols[idx]:
                st.markdown(f"<div class='feature-viz-card'>", unsafe_allow_html=True)
                fig_cat = draw_feature_comparison(cat_values, category_name)
                st.plotly_chart(fig_cat, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

# BATCH PREDICTION PAGE
elif page == "Batch Prediction":
    st.title("📊 Batch Prediction")
    st.markdown("Upload a CSV file with multiple samples for batch prediction.")
    st.markdown("---")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file is not None:
        # Read the CSV
        df_input = pd.read_csv(uploaded_file)
        
        st.subheader("📤 Input Data Preview")
        st.dataframe(df_input.head(10), use_container_width=True)
        
        if st.button("🚀 Process Batch", type="primary"):
            with st.spinner("Processing samples..."):
                # Check if all features are present
                missing_features = set(feature_names) - set(df_input.columns)
                
                if missing_features:
                    st.error(f"❌ Missing features: {missing_features}")
                else:
                    # Make predictions
                    df_input_scaled = scaler.transform(df_input[feature_names])
                    predictions_raw = model.predict(df_input_scaled, verbose=0)
                    
                    # Create results dataframe
                    results_df = df_input.copy()
                    results_df['Benign_Probability'] = predictions_raw[:, 0] * 100
                    results_df['Malignant_Probability'] = (1 - predictions_raw[:, 0]) * 100
                    results_df['Prediction'] = results_df['Benign_Probability'].apply(
                        lambda x: 'Benign' if x > 50 else 'Malignant'
                    )
                    results_df['Confidence'] = results_df[['Benign_Probability', 'Malignant_Probability']].max(axis=1)
                    
                    st.markdown("---")
                    st.subheader("✅ Batch Results")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    benign_count = (results_df['Prediction'] == 'Benign').sum()
                    malignant_count = (results_df['Prediction'] == 'Malignant').sum()
                    avg_confidence = results_df['Confidence'].mean()
                    
                    with col1:
                        st.metric("Total Samples", len(results_df))
                    with col2:
                        st.metric("Benign", benign_count)
                    with col3:
                        st.metric("Malignant", malignant_count)
                    with col4:
                        st.metric("Avg Confidence", f"{avg_confidence:.2f}%")
                    
                    st.markdown("---")
                    
                    # Prediction distribution chart
                    st.subheader("📊 Prediction Distribution")
                    
                    fig_dist = go.Figure(data=[
                        go.Bar(
                            x=['Benign', 'Malignant'],
                            y=[benign_count, malignant_count],
                            marker=dict(color=['#10b981', '#ef4444']),
                            text=[benign_count, malignant_count],
                            textposition='outside'
                        )
                    ])
                    
                    fig_dist.update_layout(
                        title='Prediction Distribution',
                        xaxis_title='Prediction',
                        yaxis_title='Count',
                        height=400,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig_dist, use_container_width=True)
                    
                    # Confidence distribution
                    st.subheader("📈 Confidence Distribution")
                    
                    fig_conf = go.Figure(data=[
                        go.Histogram(
                            x=results_df['Confidence'],
                            nbinsx=20,
                            marker=dict(color='#3b82f6'),
                            hovertemplate='Confidence: %{x:.2f}%<br>Count: %{y}<extra></extra>'
                        )
                    ])
                    
                    fig_conf.update_layout(
                        title='Confidence Score Distribution',
                        xaxis_title='Confidence (%)',
                        yaxis_title='Number of Samples',
                        height=400
                    )
                    
                    st.plotly_chart(fig_conf, use_container_width=True)
                    
                    # Download results
                    st.markdown("---")
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="prediction_results.csv",
                        mime="text/csv",
                        type="primary"
                    )
    else:
        st.info("📁 Please upload a CSV file to begin batch prediction.")
        
        with st.expander("📋 CSV Format Requirements", expanded=True):
            st.markdown("""
            Your CSV file should contain the following 30 columns (in any order):
            
            **Mean Features (10):**  
            mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean compactness, 
            mean concavity, mean concave points, mean symmetry, mean fractal dimension
            
            **Error Features (10):**  
            radius error, texture error, perimeter error, area error, smoothness error,
            compactness error, concavity error, concave points error, symmetry error, fractal dimension error
            
            **Worst Features (10):**  
            worst radius, worst texture, worst perimeter, worst area, worst smoothness,
            worst compactness, worst concavity, worst concave points, worst symmetry, worst fractal dimension
            """)

# ABOUT PAGE
elif page == "About":
    st.title("ℹ️ About This Application")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🤖 Model Information")
        st.markdown("""
        **Model Type:** Deep Neural Network (Multi-Layer Perceptron)  
        **Framework:** TensorFlow/Keras  
        **Input Features:** 30 cellular characteristics  
        **Output:** Binary Classification (Benign/Malignant)  
        **Preprocessing:** StandardScaler normalization
        """)
        
        st.subheader("📊 Feature Categories")
        
        # Display feature categories with expanders
        for category_name, features in feature_categories.items():
            with st.expander(f"➡️ {category_name}", expanded=False):
                for feat in features:
                    st.caption(f"• {feat.title()}")
    
    with col2:
        st.metric("Model Status", "Ready", "✅")
        st.metric("Prediction Modes", "2", "Single & Batch")
        st.metric("Features", "30", "Analyzed")
    
    st.markdown("---")
    
    st.subheader("⚠️ Important Disclaimer")
    st.warning("""
    **This application is for educational and research purposes only.**
    
    ❌ **DO NOT** use this for clinical diagnosis  
    ⚠️ **ALWAYS** consult qualified medical professionals  
    📋 **Machine learning models** have limitations and can make errors  
    🏥 **Professional medical evaluation** is necessary for diagnosis and treatment
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 11px; padding: 20px;'>
    <p>🏥 Breast Cancer Prediction System | Built with Streamlit & TensorFlow</p>
    <p>For Educational Purposes Only | February 2026</p>
</div>
""", unsafe_allow_html=True)
