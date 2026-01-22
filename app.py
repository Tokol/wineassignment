import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             r2_score, mean_squared_error, mean_absolute_error,
                             mean_absolute_percentage_error)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')
import json
import base64
import time
import io

# ==========================
# PAGE CONFIGURATION
# ==========================
st.set_page_config(
    page_title="Wine ML Assignment - Complete Solution",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================
# CUSTOM CSS
# ==========================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem !important;
        font-weight: bold;
        color: #722F37;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .highlight-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #722F37;
    }
</style>
""", unsafe_allow_html=True)

# ==========================
# HELPER FUNCTIONS
# ==========================
@st.cache_data
def load_data(file):
    """Load and preprocess data"""
    df = pd.read_csv(file)
    df.columns = [c.strip().replace('"', '').replace("'", "") for c in df.columns]
    return df

def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    """Plot confusion matrix with heatmap"""
    fig = px.imshow(cm, text_auto=True, aspect="auto",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=class_names,
                    y=class_names,
                    title=title,
                    color_continuous_scale='Blues')
    fig.update_layout(height=400)
    return fig

def plot_feature_importance(model, feature_names, title="Feature Importance"):
    """Plot feature importance for Random Forest"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[feature_names[i] for i in indices],
            y=importances[indices],
            marker_color='coral',
            text=np.round(importances[indices], 4),
            textposition='auto'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Features",
            yaxis_title="Importance",
            height=400,
            xaxis_tickangle=-45,
            showlegend=False
        )
        return fig, indices, importances
    return None, None, None

def plot_learning_curves(estimator, X, y, title="Learning Curves", cv=5):
    """Generate learning curve plot"""
    train_sizes = np.linspace(0.1, 1.0, 5)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, train_sizes=train_sizes, scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    fig = go.Figure()
    
    # Training scores
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean,
        mode='lines+markers',
        name='Training Score',
        line=dict(color='blue', width=3),
        marker=dict(size=8)
    ))
    
    # Validation scores
    fig.add_trace(go.Scatter(
        x=train_sizes, y=test_mean,
        mode='lines+markers',
        name='Validation Score',
        line=dict(color='green', width=3),
        marker=dict(size=8, symbol='diamond')
    ))
    
    # Add confidence bands
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=train_mean + train_std,
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=train_mean - train_std,
        mode='lines',
        line=dict(width=0),
        fillcolor='rgba(0, 0, 255, 0.2)',
        fill='tonexty',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=test_mean + test_std,
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=test_mean - test_std,
        mode='lines',
        line=dict(width=0),
        fillcolor='rgba(0, 255, 0, 0.2)',
        fill='tonexty',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Training Examples",
        yaxis_title="Score",
        hovermode='x unified',
        height=400
    )
    
    return fig

def create_improvement_comparison(baseline_metrics, tuned_metrics, metric_name="accuracy"):
    """Create improvement comparison visualization"""
    models = list(baseline_metrics.keys())
    
    baseline_values = [baseline_metrics[model].get(metric_name, 0) for model in models]
    tuned_values = [tuned_metrics[model].get(metric_name, 0) for model in models]
    improvements = [tuned - base for tuned, base in zip(tuned_values, baseline_values)]
    
    fig = go.Figure()
    
    # Baseline bars
    fig.add_trace(go.Bar(
        x=models,
        y=baseline_values,
        name='Baseline',
        marker_color='#1f77b4',
        text=[f'{v:.3f}' for v in baseline_values],
        textposition='auto'
    ))
    
    # Tuned bars
    fig.add_trace(go.Bar(
        x=models,
        y=tuned_values,
        name='Tuned',
        marker_color='#ff7f0e',
        text=[f'{v:.3f}' for v in tuned_values],
        textposition='auto'
    ))
    
    # Improvement annotations
    for i, (model, imp) in enumerate(zip(models, improvements)):
        fig.add_annotation(
            x=model,
            y=max(baseline_values[i], tuned_values[i]) + 0.02,
            text=f"+{imp:.3f}" if imp > 0 else f"{imp:.3f}",
            showarrow=False,
            font=dict(color='green' if imp > 0 else 'red', size=12)
        )
    
    fig.update_layout(
        title=f"Baseline vs Tuned: {metric_name.title()} Comparison",
        xaxis_title="Model",
        yaxis_title=metric_name.title(),
        barmode='group',
        height=400
    )
    
    return fig

def plot_regression_performance(y_true, y_pred, model_name):
    """Create comprehensive regression performance plots"""
    residuals = y_true - y_pred
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Actual vs Predicted', 'Residual Plot',
                       'Residual Distribution', 'Q-Q Plot'),
        horizontal_spacing=0.15,
        vertical_spacing=0.2
    )
    
    # 1. Actual vs Predicted
    fig.add_trace(
        go.Scatter(x=y_true, y=y_pred, mode='markers', name='Predictions',
                  marker=dict(size=6, opacity=0.6)),
        row=1, col=1
    )
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    fig.add_trace(
        go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                  mode='lines', name='Perfect Fit', line=dict(dash='dash', color='red')),
        row=1, col=1
    )
    
    # 2. Residual Plot
    fig.add_trace(
        go.Scatter(x=y_pred, y=residuals, mode='markers', name='Residuals',
                  marker=dict(size=6, opacity=0.6)),
        row=1, col=2
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=2)
    
    # 3. Residual Distribution
    fig.add_trace(
        go.Histogram(x=residuals, nbinsx=30, name='Residuals',
                    marker_color='#636efa'),
        row=2, col=1
    )
    
    # 4. Q-Q Plot
    from scipy import stats
    qq = stats.probplot(residuals, dist="norm")
    fig.add_trace(
        go.Scatter(x=qq[0][0], y=qq[0][1], mode='markers', name='Q-Q Plot',
                  marker=dict(size=6, opacity=0.6)),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=qq[0][0], y=qq[1][0] + qq[1][1] * qq[0][0],
                  mode='lines', name='Reference', line=dict(dash='dash', color='red')),
        row=2, col=2
    )
    
    fig.update_layout(
        title=f"{model_name}: Regression Diagnostics",
        height=600,
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Actual", row=1, col=1)
    fig.update_yaxes(title_text="Predicted", row=1, col=1)
    fig.update_xaxes(title_text="Predicted", row=1, col=2)
    fig.update_yaxes(title_text="Residuals", row=1, col=2)
    fig.update_xaxes(title_text="Residuals", row=2, col=1)
    fig.update_yaxes(title_text="Count", row=2, col=1)
    fig.update_xaxes(title_text="Theoretical Quantiles", row=2, col=2)
    fig.update_yaxes(title_text="Sample Quantiles", row=2, col=2)
    
    return fig

# ==========================
# SIDEBAR & DATA LOADING
# ==========================
st.sidebar.title("🍷 Wine ML Assignment Controls")

# File Upload
uploaded_file = st.sidebar.file_uploader("Upload winequality-red.csv", type=["csv"])

if uploaded_file:
    df = load_data(uploaded_file)
    st.sidebar.success("✅ Data loaded successfully!")
else:
    st.sidebar.info("📁 Please upload the CSV file to begin.")
    try:
        df = pd.read_csv("winequality-red.csv")
        st.sidebar.info("📊 Using sample dataset for demo")
    except:
        st.error("Please upload the winequality-red.csv file")
        st.stop()

# Global Settings
st.sidebar.markdown("### ⚙️ Global Settings")
test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100
random_state = st.sidebar.number_input("Random Seed", 0, 1000, 42)
normalize_features = st.sidebar.checkbox("Normalize Features (Scaling)", value=True)

# ==========================
# MAIN APP
# ==========================
st.markdown('<p class="main-header">🍷 Wine Quality ML Assignment</p>', unsafe_allow_html=True)
st.markdown("### *Complete Classification & Regression Analysis*")

# Show assignment description
with st.expander("📋 Assignment Requirements (Click to View)", expanded=False):
    st.markdown("""
    ## **Machine Learning Methods: Classification and Regression Tasks**
    
    ### **Classification Tasks:**
    1. Classify wines using variables 1-11 as features and quality as response
    2. Split dataset into training and test sets
    3. Use kNN, Random Forests, and Neural Networks
    4. Compare performance using accuracy, precision, recall, F1-score, confusion matrix
    5. Tune hyperparameters systematically
    6. Summarize classification results
    
    ### **Regression Tasks:**
    7. Predict alcohol content using variables 1-10 as features
    8. Split dataset into training and test sets
    9. Use Linear Regression, Random Forests, and Neural Networks
    10. Compare performance using R², RMSE, prediction and residual plots
    11. Tune hyperparameters systematically
    12. Summarize regression results
    
    **Additional:** Explore feature importance with Random Forests
    """)

tab1, tab2, tab3, tab4 = st.tabs(["📊 1. Data Analysis", "🎯 2. Classification", "📈 3. Regression", "💾 4. Export"])

# ==========================
# TAB 1: DATA ANALYSIS
# ==========================
with tab1:
    st.header("📊 Exploratory Data Analysis (EDA)")
    
    # Dataset Overview
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", df.shape[1] - 1)
    with col3:
        st.metric("Quality Range", f"{df['quality'].min()} - {df['quality'].max()}")
    with col4:
        st.metric("Unique Qualities", df['quality'].nunique())
    
    # Data Preview
    st.subheader("📋 Data Preview")
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df.head(10), use_container_width=True)
    with col2:
        st.dataframe(df.describe().round(3), use_container_width=True)
    
    # Target Distribution
    st.subheader("🎯 Target Variable: Quality Distribution")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_quality = px.histogram(df, x="quality", nbins=10, text_auto=True,
                                  title="Distribution of Wine Quality Scores",
                                  color_discrete_sequence=['#722F37'])
        st.plotly_chart(fig_quality, use_container_width=True)
    
    with col2:
        quality_counts = df['quality'].value_counts().sort_index()
        fig_pie = px.pie(values=quality_counts.values, names=quality_counts.index,
                        title="Quality Distribution (%)", hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    st.info("""
    **Observation:** The data shows imbalance with most wines rated 5-6. 
    For classification, we'll group into 3 classes: Low(3-4), Medium(5-6), High(7-8).
    """)
    
    # Feature Analysis
    st.subheader("📈 Feature Distributions & Skewness")
    
    feature_cols = [col for col in df.columns if col != 'quality']
    selected_feature = st.selectbox("Select feature to examine:", feature_cols)
    
    col1, col2 = st.columns(2)
    with col1:
        fig_hist = px.histogram(df, x=selected_feature, marginal="box",
                               title=f"Distribution of {selected_feature}")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        skewness = df[selected_feature].skew()
        fig_box = px.box(df, y=selected_feature, title=f"Box Plot of {selected_feature}")
        fig_box.add_annotation(x=0.5, y=0.95, xref="paper", yref="paper",
                             text=f"Skewness: {skewness:.3f}",
                             showarrow=False, bgcolor="white")
        st.plotly_chart(fig_box, use_container_width=True)
    
    # Correlation Analysis
    st.subheader("🔗 Correlation Analysis")
    corr = df.corr(numeric_only=True)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", 
                           color_continuous_scale='RdBu_r',
                           title="Feature Correlation Matrix",
                           height=600)
        st.plotly_chart(fig_corr, use_container_width=True)
    
    with col2:
        st.markdown("### Top Correlations with Quality")
        corr_with_quality = corr['quality'].sort_values(ascending=False)
        for idx, (feature, value) in enumerate(list(corr_with_quality.items())[:6]):
            if feature != 'quality':
                color = "green" if value > 0 else "red"
                st.markdown(f"<span style='color:{color}'>{feature}: {value:.3f}</span>", 
                          unsafe_allow_html=True)

# ==========================
# TAB 2: CLASSIFICATION
# ==========================
with tab2:
    st.header("🎯 Task 1: Wine Quality Classification")
    
    # Setup
    col1, col2 = st.columns(2)
    with col1:
        grouping_method = st.radio(
            "Quality Grouping Method:",
            ["3 Classes (Low/Medium/High)", "Original (6 Classes)"]
        )
    
    with col2:
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5, key="cls_cv")
    
    # Prepare data
    df_cls = df.copy()
    if grouping_method == "3 Classes (Low/Medium/High)":
        bins = [0, 4, 6, 10]
        labels = ['Low (3-4)', 'Medium (5-6)', 'High (7-8)']
        df_cls['quality_group'] = pd.cut(df_cls['quality'], bins=bins, labels=labels)
        y_cls = df_cls['quality_group']
        class_names = labels
    else:
        y_cls = df_cls['quality']
        class_names = sorted(y_cls.unique())
    
    X_cls = df.drop(columns=['quality'])
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(
        X_cls, y_cls, test_size=test_size, random_state=random_state, stratify=y_cls
    )
    
    if normalize_features:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train.values
        X_test_scaled = X_test.values
    
    # Initialize session state
    if 'cls_baseline' not in st.session_state:
        st.session_state.cls_baseline = None
    if 'cls_tuned' not in st.session_state:
        st.session_state.cls_tuned = None
    
    # Classification Tabs
    cls_tab1, cls_tab2, cls_tab3, cls_tab4, cls_tab5 = st.tabs([
        "📊 1. Baseline Models", 
        "⚙️ 2. Hyperparameter Tuning",
        "🔍 3. Tuned Models Analysis", 
        "📈 4. Baseline vs Tuned",
        "📋 5. Detailed Reports"
    ])
    
    # ============================================
    # TAB 1: BASELINE MODELS
    # ============================================
    with cls_tab1:
        st.subheader("📊 Baseline Models (Default Parameters)")
        
        # SECTION 1: Configuration Summary
        st.markdown("### ⚙️ Configuration Summary")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Data split card
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; border-left: 4px solid #722F37;'>
            <h4 style='margin-top: 0;'>📊 Data Split</h4>
            <p><strong>Total samples:</strong> {len(df)}</p>
            <p><strong>Training:</strong> {len(X_train)} ({100*(1-test_size):.0f}%)</p>
            <p><strong>Testing:</strong> {len(X_test)} ({100*test_size:.0f}%)</p>
            <p><strong>Random seed:</strong> {random_state}</p>
            <p><strong>Stratified:</strong> Yes</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Baseline parameters card - kNN
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; border-left: 4px solid #4CAF50;'>
            <h4 style='margin-top: 0;'>🧮 k-Nearest Neighbors</h4>
            <p><strong>n_neighbors:</strong> 5 (default)</p>
            <p><strong>Metric:</strong> Euclidean</p>
            <p><strong>Weights:</strong> Uniform</p>
            <p><strong>Algorithm:</strong> Auto</p>
            <small>Default sklearn parameters</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            # Quick visualization of split
            split_df = pd.DataFrame({
                'Set': ['Training', 'Testing'],
                'Samples': [len(X_train), len(X_test)],
                'Percentage': [100*(1-test_size), 100*test_size]
            })
            
            fig_split = px.pie(split_df, values='Samples', names='Set', 
                              title=f"Train/Test Split: {100*(1-test_size):.0f}/{100*test_size:.0f}",
                              color='Set', color_discrete_map={'Training': '#2E7D32', 'Testing': '#C62828'},
                              hole=0.4)
            fig_split.update_layout(height=250, showlegend=True)
            st.plotly_chart(fig_split, use_container_width=True)
        
        # Additional parameter cards in expander
        with st.expander("📋 View All Baseline Model Parameters", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                # Random Forest parameters
                st.markdown("""
                <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px;'>
                <h5 style='margin-top: 0;'>🌲 Random Forest</h5>
                <p><strong>n_estimators:</strong> 100 (default)</p>
                <p><strong>max_depth:</strong> None (unlimited)</p>
                <p><strong>min_samples_split:</strong> 2</p>
                <p><strong>min_samples_leaf:</strong> 1</p>
                <p><strong>random_state:</strong> """ + str(random_state) + """</p>
                <small>Will tune n_estimators, max_depth, min_samples_split</small>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Neural Network parameters
                st.markdown(f"""
                <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px;'>
                <h5 style='margin-top: 0;'>🧠 Neural Network</h5>
                <p><strong>hidden_layer_sizes:</strong> (100,)</p>
                <p><strong>activation:</strong> ReLU</p>
                <p><strong>solver:</strong> Adam</p>
                <p><strong>alpha:</strong> 0.0001 (L2 regularization)</p>
                <p><strong>max_iter:</strong> 1000</p>
                <p><strong>random_state:</strong> {random_state}</p>
                <small>Will tune hidden layers, alpha, learning rate</small>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 🚀 Run Baseline Models")
        st.info("""
        **Note:** Baseline models use sklearn's default parameters. 
        After running, we'll tune hyperparameters to improve performance.
        """)
        
        if st.button("🚀 Run Baseline Classification", key="run_cls_baseline"):
            with st.spinner("Training baseline models..."):
                start_time = time.time()
                
                models = {
                    'k-Nearest Neighbors (kNN)': KNeighborsClassifier(n_neighbors=5),
                    'Random Forest (RF)': RandomForestClassifier(n_estimators=100, random_state=random_state),
                    'Neural Network (NN)': MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, 
                                                       random_state=random_state)
                }
                
                results = {}
                training_times = {}
                
                for model_name, model in models.items():
                    model_start = time.time()
                    model.fit(X_train_scaled, y_train)
                    training_times[model_name] = time.time() - model_start
                    
                    y_pred = model.predict(X_test_scaled)
                    
                    # Metrics
                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, average='weighted')
                    rec = recall_score(y_test, y_pred, average='weighted')
                    f1 = f1_score(y_test, y_pred, average='weighted')
                    cm = confusion_matrix(y_test, y_pred)
                    
                    results[model_name] = {
                        'model': model,
                        'accuracy': acc,
                        'precision': prec,
                        'recall': rec,
                        'f1': f1,
                        'confusion_matrix': cm,
                        'predictions': y_pred,
                        'training_time': training_times[model_name]
                    }
                
                st.session_state.cls_baseline = results
                total_time = time.time() - start_time
                st.success(f"✅ Baseline models trained in {total_time:.2f} seconds!")
        
        if st.session_state.cls_baseline:
            results = st.session_state.cls_baseline
            
            # Performance Summary
            st.markdown("### 📈 Performance Summary")
            summary_data = []
            for model_name, metrics in results.items():
                summary_data.append({
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1'],
                    'Training Time (s)': f"{metrics['training_time']:.3f}"
                })
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
            
            # Visualizations
            col1, col2 = st.columns(2)
            with col1:
                fig_acc = px.bar(summary_df, x='Model', y='Accuracy',
                               title="Baseline Models: Accuracy Comparison",
                               text_auto='.3f', color='Accuracy',
                               color_continuous_scale='RdYlGn')
                st.plotly_chart(fig_acc, use_container_width=True)
            
            with col2:
                metrics_melted = summary_df.melt(id_vars=['Model'], 
                                               value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                                               var_name='Metric', value_name='Score')
                metrics_melted['Score'] = metrics_melted['Score'].astype(float)
                
                fig_metrics = px.bar(metrics_melted, x='Model', y='Score', color='Metric',
                                    barmode='group', title="Multi-Metric Comparison",
                                    text_auto='.3f')
                st.plotly_chart(fig_metrics, use_container_width=True)
            
            # Confusion Matrices
            st.markdown("### 🧩 Confusion Matrices")
            cols = st.columns(3)
            for idx, (model_name, metrics) in enumerate(results.items()):
                with cols[idx]:
                    st.markdown(f"**{model_name}**")
                    fig_cm = plot_confusion_matrix(metrics['confusion_matrix'], 
                                                  class_names, 
                                                  f"{model_name} Confusion Matrix")
                    st.plotly_chart(fig_cm, use_container_width=True)
            
            # Feature Importance (Random Forest)
            st.markdown("### 🔍 Feature Importance (Random Forest - Baseline)")
            rf_model = results['Random Forest (RF)']['model']
            fig_fi, _, _ = plot_feature_importance(rf_model, X_cls.columns,
                                                 "Random Forest Feature Importance (Baseline)")
            if fig_fi:
                st.plotly_chart(fig_fi, use_container_width=True)
    
    # ============================================
    # TAB 2: HYPERPARAMETER TUNING
    # ============================================
    with cls_tab2:
        st.subheader("⚙️ Hyperparameter Tuning Analysis")
        
        if st.button("🔧 Run Hyperparameter Tuning", key="run_cls_tuning"):
            with st.spinner("Performing hyperparameter tuning..."):
                start_time = time.time()
                
                tuned_results = {}
                
                # kNN Tuning
                with st.expander("k-Nearest Neighbors (kNN) Tuning", expanded=True):
                    param_grid_knn = {'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]}
                    grid_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, 
                                           cv=cv_folds, scoring='accuracy', n_jobs=-1)
                    grid_knn.fit(X_train_scaled, y_train)
                    
                    st.success(f"**Best k:** {grid_knn.best_params_['n_neighbors']} | "
                              f"**CV Accuracy:** {grid_knn.best_score_:.3f}")
                    
                    # k vs Accuracy plot
                    results_df = pd.DataFrame(grid_knn.cv_results_)
                    fig_knn = px.line(results_df, x='param_n_neighbors', y='mean_test_score',
                                     error_y='std_test_score',
                                     title="kNN: Accuracy vs Number of Neighbors",
                                     markers=True)
                    fig_knn.add_vline(x=grid_knn.best_params_['n_neighbors'], line_dash="dash",
                                    annotation_text=f"Optimal k={grid_knn.best_params_['n_neighbors']}")
                    st.plotly_chart(fig_knn, use_container_width=True)
                    
                    # Evaluate best model
                    best_knn = grid_knn.best_estimator_
                    y_pred = best_knn.predict(X_test_scaled)
                    
                    tuned_results['k-Nearest Neighbors (kNN)'] = {
                        'model': best_knn,
                        'best_params': grid_knn.best_params_,
                        'cv_score': grid_knn.best_score_,
                        'accuracy': accuracy_score(y_test, y_pred),
                        'precision': precision_score(y_test, y_pred, average='weighted'),
                        'recall': recall_score(y_test, y_pred, average='weighted'),
                        'f1': f1_score(y_test, y_pred, average='weighted'),
                        'confusion_matrix': confusion_matrix(y_test, y_pred)
                    }
                
                # Random Forest Tuning
                with st.expander("Random Forest (RF) Tuning", expanded=True):
                    param_grid_rf = {
                        'n_estimators': [50, 100, 150, 200, 250],
                        'max_depth': [5, 10, 15, 20, None],
                        'min_samples_split': [2, 5, 10]
                    }
                    grid_rf = GridSearchCV(RandomForestClassifier(random_state=random_state),
                                          param_grid_rf, cv=cv_folds, scoring='accuracy',
                                          n_jobs=-1, verbose=0)
                    grid_rf.fit(X_train_scaled, y_train)
                    
                    st.success(f"**Best Parameters:** {grid_rf.best_params_} | "
                              f"**CV Accuracy:** {grid_rf.best_score_:.3f}")
                    
                    # n_estimators vs Accuracy plot
                    results_df = pd.DataFrame(grid_rf.cv_results_)
                    rf_trees_data = results_df[results_df['param_max_depth'].isnull()]
                    
                    fig_rf_trees = px.line(rf_trees_data, x='param_n_estimators', y='mean_test_score',
                                          title="Random Forest: Accuracy vs Number of Trees",
                                          markers=True)
                    fig_rf_trees.add_vline(x=grid_rf.best_params_['n_estimators'], line_dash="dash",
                                         annotation_text=f"Optimal: {grid_rf.best_params_['n_estimators']} trees")
                    st.plotly_chart(fig_rf_trees, use_container_width=True)
                    
                    # Hyperparameter heatmap
                    simple_data = results_df[results_df['param_min_samples_split'] == 2]
                    pivot_data = simple_data.pivot_table(values='mean_test_score',
                                                        index='param_max_depth',
                                                        columns='param_n_estimators')
                    
                    fig_rf_heatmap = px.imshow(pivot_data.values,
                                              x=[str(col) for col in pivot_data.columns],
                                              y=[str(idx) for idx in pivot_data.index],
                                              title="Hyperparameter Heatmap: Max Depth vs n_estimators",
                                              color_continuous_scale='RdYlGn',
                                              text_auto='.3f')
                    fig_rf_heatmap.update_layout(height=400)
                    st.plotly_chart(fig_rf_heatmap, use_container_width=True)
                    
                    # Feature importance
                    best_rf = grid_rf.best_estimator_
                    fig_rf_fi, _, _ = plot_feature_importance(best_rf, X_cls.columns,
                                                            "Random Forest Feature Importance (Tuned)")
                    st.plotly_chart(fig_rf_fi, use_container_width=True)
                    
                    # Evaluate best model
                    y_pred = best_rf.predict(X_test_scaled)
                    
                    tuned_results['Random Forest (RF)'] = {
                        'model': best_rf,
                        'best_params': grid_rf.best_params_,
                        'cv_score': grid_rf.best_score_,
                        'accuracy': accuracy_score(y_test, y_pred),
                        'precision': precision_score(y_test, y_pred, average='weighted'),
                        'recall': recall_score(y_test, y_pred, average='weighted'),
                        'f1': f1_score(y_test, y_pred, average='weighted'),
                        'confusion_matrix': confusion_matrix(y_test, y_pred)
                    }
                
                # Neural Network Tuning
                with st.expander("Neural Network (NN) Tuning", expanded=True):
                    param_grid_nn = {
                        'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (50, 25)],
                        'alpha': [0.0001, 0.001, 0.01, 0.1],
                        'learning_rate_init': [0.001, 0.01, 0.1]
                    }
                    grid_nn = GridSearchCV(MLPClassifier(max_iter=1000, random_state=random_state),
                                          param_grid_nn, cv=cv_folds, scoring='accuracy',
                                          n_jobs=-1, verbose=0)
                    grid_nn.fit(X_train_scaled, y_train)
                    
                    st.success(f"**Best Parameters:** {grid_nn.best_params_} | "
                              f"**CV Accuracy:** {grid_nn.best_score_:.3f}")
                    
                    # Architecture vs Accuracy plot
                    results_df = pd.DataFrame(grid_nn.cv_results_)
                    simple_data = results_df[results_df['param_alpha'] == 0.001]
                    simple_data = simple_data[simple_data['param_learning_rate_init'] == 0.01]
                    
                    fig_nn_arch = px.bar(simple_data, x='param_hidden_layer_sizes', y='mean_test_score',
                                        title="Neural Network: Architecture vs Accuracy",
                                        labels={'param_hidden_layer_sizes': 'Hidden Layers', 
                                                'mean_test_score': 'Accuracy'})
                    st.plotly_chart(fig_nn_arch, use_container_width=True)
                    
                    # Learning curves
                    best_nn = grid_nn.best_estimator_
                    fig_nn_lc = plot_learning_curves(best_nn, X_train_scaled, y_train,
                                                    "Neural Network Learning Curves")
                    st.plotly_chart(fig_nn_lc, use_container_width=True)
                    
                    # Evaluate best model
                    y_pred = best_nn.predict(X_test_scaled)
                    
                    tuned_results['Neural Network (NN)'] = {
                        'model': best_nn,
                        'best_params': grid_nn.best_params_,
                        'cv_score': grid_nn.best_score_,
                        'accuracy': accuracy_score(y_test, y_pred),
                        'precision': precision_score(y_test, y_pred, average='weighted'),
                        'recall': recall_score(y_test, y_pred, average='weighted'),
                        'f1': f1_score(y_test, y_pred, average='weighted'),
                        'confusion_matrix': confusion_matrix(y_test, y_pred)
                    }
                
                st.session_state.cls_tuned = tuned_results
                tuning_time = time.time() - start_time
                st.success(f"✅ Hyperparameter tuning completed in {tuning_time:.2f} seconds!")
    
    # ============================================
    # TAB 3: TUNED MODELS ANALYSIS
    # ============================================
    with cls_tab3:
        st.subheader("🔍 Tuned Models Analysis")
        
        if st.session_state.cls_tuned:
            tuned_results = st.session_state.cls_tuned
            
            # Best Parameters Summary
            st.markdown("### 🏆 Best Parameters Found")
            params_data = []
            for model_name, metrics in tuned_results.items():
                params_data.append({
                    'Model': model_name,
                    'Best Parameters': str(metrics['best_params']),
                    'CV Accuracy': f"{metrics['cv_score']:.3f}",
                    'Test Accuracy': f"{metrics['accuracy']:.3f}"
                })
            
            params_df = pd.DataFrame(params_data)
            st.dataframe(params_df, use_container_width=True)
            
            # Tuned Models Performance
            st.markdown("### 📈 Tuned Models Performance")
            
            perf_data = []
            for model_name, metrics in tuned_results.items():
                perf_data.append({
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1']
                })
            
            perf_df = pd.DataFrame(perf_data)
            
            col1, col2 = st.columns(2)
            with col1:
                fig_tuned_acc = px.bar(perf_df, x='Model', y='Accuracy',
                                      title="Tuned Models: Accuracy Comparison",
                                      text_auto='.3f', color='Accuracy',
                                      color_continuous_scale='RdYlGn')
                st.plotly_chart(fig_tuned_acc, use_container_width=True)
            
            with col2:
                metrics_melted = perf_df.melt(id_vars=['Model'], 
                                            value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                                            var_name='Metric', value_name='Score')
                fig_tuned_metrics = px.bar(metrics_melted, x='Model', y='Score', color='Metric',
                                          barmode='group', title="Tuned Models: Multi-Metric Comparison",
                                          text_auto='.3f')
                st.plotly_chart(fig_tuned_metrics, use_container_width=True)
            
            # Tuned Confusion Matrices
            st.markdown("### 🧩 Tuned Models: Confusion Matrices")
            cols = st.columns(3)
            for idx, (model_name, metrics) in enumerate(tuned_results.items()):
                with cols[idx]:
                    st.markdown(f"**{model_name}**")
                    fig_tuned_cm = plot_confusion_matrix(metrics['confusion_matrix'], 
                                                        class_names, 
                                                        f"{model_name} (Tuned) Confusion Matrix")
                    st.plotly_chart(fig_tuned_cm, use_container_width=True)
            
            # Feature Importance Comparison (RF)
            if st.session_state.cls_baseline and 'Random Forest (RF)' in tuned_results:
                st.markdown("### 🔄 Feature Importance: Baseline vs Tuned (Random Forest)")
                
                baseline_rf = st.session_state.cls_baseline['Random Forest (RF)']['model']
                tuned_rf = tuned_results['Random Forest (RF)']['model']
                
                # Get feature importances
                baseline_imp = baseline_rf.feature_importances_
                tuned_imp = tuned_rf.feature_importances_
                
                # Create comparison dataframe
                fi_comparison = pd.DataFrame({
                    'Feature': X_cls.columns,
                    'Baseline': baseline_imp,
                    'Tuned': tuned_imp,
                    'Difference': tuned_imp - baseline_imp
                }).sort_values('Tuned', ascending=False)
                
                # Plot comparison
                fig_fi_comp = go.Figure()
                fig_fi_comp.add_trace(go.Bar(
                    x=fi_comparison['Feature'],
                    y=fi_comparison['Baseline'],
                    name='Baseline',
                    marker_color='#1f77b4'
                ))
                fig_fi_comp.add_trace(go.Bar(
                    x=fi_comparison['Feature'],
                    y=fi_comparison['Tuned'],
                    name='Tuned',
                    marker_color='#ff7f0e'
                ))
                
                fig_fi_comp.update_layout(
                    title="Feature Importance: Baseline vs Tuned (Random Forest)",
                    xaxis_title="Features",
                    yaxis_title="Importance",
                    height=400,
                    xaxis_tickangle=-45,
                    barmode='group'
                )
                
                st.plotly_chart(fig_fi_comp, use_container_width=True)
    
    # ============================================
    # TAB 4: BASELINE VS TUNED COMPARISON
    # ============================================
    with cls_tab4:
        st.subheader("📈 Baseline vs Tuned Comparison")
        
        if st.session_state.cls_baseline and st.session_state.cls_tuned:
            baseline = st.session_state.cls_baseline
            tuned = st.session_state.cls_tuned
            
            # Accuracy Improvement
            st.markdown("### 📊 Accuracy Improvement")
            
            models = ['k-Nearest Neighbors (kNN)', 'Random Forest (RF)', 'Neural Network (NN)']
            baseline_acc = [baseline[model]['accuracy'] for model in models]
            tuned_acc = [tuned[model]['accuracy'] for model in models]
            improvements = [tuned_acc[i] - baseline_acc[i] for i in range(len(models))]
            
            fig_improve = go.Figure()
            fig_improve.add_trace(go.Bar(
                x=models,
                y=baseline_acc,
                name='Baseline',
                marker_color='#1f77b4',
                text=[f'{v:.3f}' for v in baseline_acc],
                textposition='auto'
            ))
            fig_improve.add_trace(go.Bar(
                x=models,
                y=tuned_acc,
                name='Tuned',
                marker_color='#ff7f0e',
                text=[f'{v:.3f}' for v in tuned_acc],
                textposition='auto'
            ))
            
            for i, (model, imp) in enumerate(zip(models, improvements)):
                fig_improve.add_annotation(
                    x=model,
                    y=max(baseline_acc[i], tuned_acc[i]) + 0.02,
                    text=f"+{imp:.3f}" if imp > 0 else f"{imp:.3f}",
                    showarrow=False,
                    font=dict(color='green' if imp > 0 else 'red', size=12)
                )
            
            fig_improve.update_layout(
                title="Accuracy: Baseline vs Tuned Comparison",
                xaxis_title="Model",
                yaxis_title="Accuracy",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig_improve, use_container_width=True)
            
            # Multi-Metric Improvement Dashboard
            st.markdown("### 📈 Multi-Metric Improvement Analysis")
            
            metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1']
            
            fig_comparison_grid = make_subplots(
                rows=2, cols=2,
                subplot_titles=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                horizontal_spacing=0.15,
                vertical_spacing=0.2
            )
            
            for idx, metric in enumerate(metrics_to_compare, 1):
                row = (idx-1)//2 + 1
                col = (idx-1)%2 + 1
                
                baseline_vals = [baseline[model][metric] for model in models]
                tuned_vals = [tuned[model][metric] for model in models]
                
                fig_comparison_grid.add_trace(
                    go.Bar(
                        x=models,
                        y=baseline_vals,
                        name='Baseline' if idx == 1 else '',
                        marker_color='#1f77b4',
                        showlegend=idx == 1
                    ),
                    row=row, col=col
                )
                fig_comparison_grid.add_trace(
                    go.Bar(
                        x=models,
                        y=tuned_vals,
                        name='Tuned' if idx == 1 else '',
                        marker_color='#ff7f0e',
                        showlegend=idx == 1
                    ),
                    row=row, col=col
                )
                
                for i, (model, baseline_val, tuned_val) in enumerate(zip(models, baseline_vals, tuned_vals)):
                    improvement = tuned_val - baseline_val
                    fig_comparison_grid.add_annotation(
                        x=model,
                        y=max(baseline_val, tuned_val) + 0.02,
                        text=f"+{improvement:.3f}" if improvement > 0 else f"{improvement:.3f}",
                        showarrow=False,
                        font=dict(color='green' if improvement > 0 else 'red', size=10),
                        row=row, col=col
                    )
            
            fig_comparison_grid.update_layout(
                title="Multi-Metric Comparison: Baseline vs Tuned",
                height=600,
                showlegend=True,
                barmode='group'
            )
            
            st.plotly_chart(fig_comparison_grid, use_container_width=True)
            
            # Confusion Matrix Comparison for ALL Models
            st.markdown("### 🧩 Confusion Matrix Comparison")
            
            for model_name in models:
                if model_name in baseline and model_name in tuned:
                    st.markdown(f"#### {model_name}")
                    
                    baseline_cm = baseline[model_name]['confusion_matrix']
                    tuned_cm = tuned[model_name]['confusion_matrix']
                    
                    col1, col2, col3 = st.columns([1, 1, 1.2])
                    
                    with col1:
                        st.markdown("**Baseline**")
                        fig_base_cm = plot_confusion_matrix(baseline_cm, class_names,
                                                           f"Baseline Confusion Matrix")
                        st.plotly_chart(fig_base_cm, use_container_width=True)
                        baseline_acc = baseline[model_name]['accuracy']
                        st.caption(f"Accuracy: {baseline_acc:.3f}")
                    
                    with col2:
                        st.markdown("**Tuned**")
                        fig_tuned_cm = plot_confusion_matrix(tuned_cm, class_names,
                                                            f"Tuned Confusion Matrix")
                        st.plotly_chart(fig_tuned_cm, use_container_width=True)
                        tuned_acc = tuned[model_name]['accuracy']
                        st.caption(f"Accuracy: {tuned_acc:.3f}")
                    
                    with col3:
                        st.markdown("**Improvement**")
                        cm_diff = tuned_cm - baseline_cm
                        
                        fig_diff = px.imshow(cm_diff, text_auto=True, aspect="auto",
                                            labels=dict(x="Predicted", y="Actual", color="Change"),
                                            x=class_names, y=class_names,
                                            color_continuous_scale='RdBu',
                                            title=f"Changes (Tuned - Baseline)")
                        
                        acc_improvement = tuned_acc - baseline_acc
                        fig_diff.add_annotation(
                            x=0.5, y=1.1, xref="paper", yref="paper",
                            text=f"Accuracy Change: {acc_improvement:+.3f}",
                            showarrow=False,
                            font=dict(color='green' if acc_improvement > 0 else 'red', size=14),
                            bgcolor="white"
                        )
                        
                        fig_diff.update_layout(height=400)
                        st.plotly_chart(fig_diff, use_container_width=True)
            
            # Comprehensive Improvement Summary Table
            st.markdown("### 📊 Comprehensive Improvement Summary")
            
            summary_data = []
            for model_name in models:
                if model_name in baseline and model_name in tuned:
                    baseline_metrics = baseline[model_name]
                    tuned_metrics = tuned[model_name]
                    
                    summary_data.append({
                        'Model': model_name,
                        'Baseline Accuracy': f"{baseline_metrics['accuracy']:.3f}",
                        'Tuned Accuracy': f"{tuned_metrics['accuracy']:.3f}",
                        'Accuracy Δ': f"{(tuned_metrics['accuracy'] - baseline_metrics['accuracy']):+.3f}",
                        'Baseline Precision': f"{baseline_metrics['precision']:.3f}",
                        'Tuned Precision': f"{tuned_metrics['precision']:.3f}",
                        'Precision Δ': f"{(tuned_metrics['precision'] - baseline_metrics['precision']):+.3f}",
                        'Baseline Recall': f"{baseline_metrics['recall']:.3f}",
                        'Tuned Recall': f"{tuned_metrics['recall']:.3f}",
                        'Recall Δ': f"{(tuned_metrics['recall'] - baseline_metrics['recall']):+.3f}",
                        'Baseline F1': f"{baseline_metrics['f1']:.3f}",
                        'Tuned F1': f"{tuned_metrics['f1']:.3f}",
                        'F1 Δ': f"{(tuned_metrics['f1'] - baseline_metrics['f1']):+.3f}"
                    })
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)
                
                st.markdown("#### 📈 Overall Improvement Visualization")
                
                models_list = [row['Model'] for row in summary_data]
                acc_improvements = [float(row['Accuracy Δ']) for row in summary_data]
                prec_improvements = [float(row['Precision Δ']) for row in summary_data]
                rec_improvements = [float(row['Recall Δ']) for row in summary_data]
                f1_improvements = [float(row['F1 Δ']) for row in summary_data]
                
                fig_radar = go.Figure()
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=acc_improvements + [acc_improvements[0]],
                    theta=models_list + [models_list[0]],
                    fill='toself',
                    name='Accuracy Improvement',
                    line_color='blue'
                ))
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=prec_improvements + [prec_improvements[0]],
                    theta=models_list + [models_list[0]],
                    fill='toself',
                    name='Precision Improvement',
                    line_color='green'
                ))
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=rec_improvements + [rec_improvements[0]],
                    theta=models_list + [models_list[0]],
                    fill='toself',
                    name='Recall Improvement',
                    line_color='orange'
                ))
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=f1_improvements + [f1_improvements[0]],
                    theta=models_list + [models_list[0]],
                    fill='toself',
                    name='F1-Score Improvement',
                    line_color='red'
                ))
                
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[min(min(acc_improvements), min(prec_improvements), 
                                      min(rec_improvements), min(f1_improvements)) - 0.05,
                                   max(max(acc_improvements), max(prec_improvements), 
                                       max(rec_improvements), max(f1_improvements)) + 0.05]
                        )),
                    showlegend=True,
                    title="Improvement Radar Chart (Positive values indicate improvement)"
                )
                
                st.plotly_chart(fig_radar, use_container_width=True)
    # ============================================
    # TAB 5: DETAILED REPORTS
    # ============================================
    with cls_tab5:
        st.subheader("📋 Detailed Classification Reports")
        
        if st.session_state.cls_baseline:
            baseline = st.session_state.cls_baseline
            
            for model_name in ['k-Nearest Neighbors (kNN)', 'Random Forest (RF)', 'Neural Network (NN)']:
                if model_name in baseline:
                    with st.expander(f"{model_name} Detailed Report", expanded=False):
                        metrics = baseline[model_name]
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                        with col2:
                            st.metric("Precision", f"{metrics['precision']:.3f}")
                        with col3:
                            st.metric("Recall", f"{metrics['recall']:.3f}")
                        with col4:
                            st.metric("F1-Score", f"{metrics['f1']:.3f}")
                        
                        # Classification report
                        y_pred = metrics['predictions']
                        report = classification_report(y_test, y_pred, output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        
                        st.markdown("#### 📊 Classification Report")
                        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
                        
                        # Error analysis
                        st.markdown("#### 📈 Error Analysis")
                        error_indices = y_test != y_pred
                        if sum(error_indices) > 0:
                            error_df = pd.DataFrame({
                                'True Label': y_test[error_indices],
                                'Predicted Label': y_pred[error_indices]
                            }).value_counts().reset_index()
                            error_df.columns = ['True Label', 'Predicted Label', 'Count']
                            
                            fig_errors = px.bar(error_df, x='True Label', y='Count', color='Predicted Label',
                                              title="Error Distribution by True Label",
                                              barmode='stack')
                            st.plotly_chart(fig_errors, use_container_width=True)

# ==========================
# TAB 3: REGRESSION
# ==========================
with tab3:
    st.header("📈 Task 2: Alcohol Content Regression")
    
    # Setup
    cv_folds_reg = st.slider("Cross-Validation Folds", 3, 10, 5, key="reg_cv")
    
    # Prepare data
    y_reg = df['alcohol']
    X_reg = df.drop(columns=['alcohol', 'quality'])
    
    # Split and scale
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=test_size, random_state=random_state
    )
    
    if normalize_features:
        scaler_r = StandardScaler()
        X_train_r_scaled = scaler_r.fit_transform(X_train_r)
        X_test_r_scaled = scaler_r.transform(X_test_r)
    else:
        X_train_r_scaled = X_train_r.values
        X_test_r_scaled = X_test_r.values
    
    # Initialize session state
    if 'reg_baseline' not in st.session_state:
        st.session_state.reg_baseline = None
    if 'reg_tuned' not in st.session_state:
        st.session_state.reg_tuned = None
    
    # Regression Tabs
    reg_tab1, reg_tab2, reg_tab3, reg_tab4, reg_tab5 = st.tabs([
        "📊 1. Baseline Models", 
        "⚙️ 2. Hyperparameter Tuning",
        "🔍 3. Model Diagnostics", 
        "📈 4. Baseline vs Tuned",
        "📋 5. Detailed Reports"
    ])
    
    # ============================================
    # TAB 1: BASELINE REGRESSION MODELS
    # ============================================
    with reg_tab1:
        st.subheader("📊 Baseline Regression Models")
        
        # SECTION 1: Configuration Summary
        st.markdown("### ⚙️ Configuration Summary")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Data split card
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; border-left: 4px solid #1565C0;'>
            <h4 style='margin-top: 0;'>📊 Data Split</h4>
            <p><strong>Total samples:</strong> {len(df)}</p>
            <p><strong>Training:</strong> {len(X_train_r)} ({100*(1-test_size):.0f}%)</p>
            <p><strong>Testing:</strong> {len(X_test_r)} ({100*test_size:.0f}%)</p>
            <p><strong>Random seed:</strong> {random_state}</p>
            <p><strong>Target:</strong> Alcohol content</p>
            <p><strong>Features:</strong> 1-10 (all except alcohol & quality)</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Baseline parameters card - Linear Regression
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; border-left: 4px solid #FF9800;'>
            <h4 style='margin-top: 0;'>📈 Linear Regression</h4>
            <p><strong>Fit intercept:</strong> Yes</p>
            <p><strong>Normalize:</strong> {normalize_features}</p>
            <p><strong>Algorithm:</strong> Ordinary Least Squares</p>
            <p><strong>No hyperparameters to tune</strong></p>
            <small>Serves as simple baseline</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            # Quick visualization of split
            split_df = pd.DataFrame({
                'Set': ['Training', 'Testing'],
                'Samples': [len(X_train_r), len(X_test_r)],
                'Percentage': [100*(1-test_size), 100*test_size]
            })
            
            fig_split = px.pie(split_df, values='Samples', names='Set', 
                              title=f"Train/Test Split: {100*(1-test_size):.0f}/{100*test_size:.0f}",
                              color='Set', color_discrete_map={'Training': '#1565C0', 'Testing': '#D32F2F'},
                              hole=0.4)
            fig_split.update_layout(height=250, showlegend=True)
            st.plotly_chart(fig_split, use_container_width=True)
        
        # Additional parameter cards in expander
        with st.expander("📋 View All Baseline Model Parameters", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                # Random Forest Regressor parameters
                st.markdown(f"""
                <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px;'>
                <h5 style='margin-top: 0;'>🌲 Random Forest Regressor</h5>
                <p><strong>n_estimators:</strong> 100 (default)</p>
                <p><strong>max_depth:</strong> None (unlimited)</p>
                <p><strong>min_samples_split:</strong> 2</p>
                <p><strong>min_samples_leaf:</strong> 1</p>
                <p><strong>random_state:</strong> {random_state}</p>
                <small>Will tune n_estimators, max_depth, min_samples_split</small>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Neural Network Regressor parameters
                st.markdown(f"""
                <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px;'>
                <h5 style='margin-top: 0;'>🧠 Neural Network Regressor</h5>
                <p><strong>hidden_layer_sizes:</strong> (100,)</p>
                <p><strong>activation:</strong> ReLU</p>
                <p><strong>solver:</strong> Adam</p>
                <p><strong>alpha:</strong> 0.0001 (L2 regularization)</p>
                <p><strong>max_iter:</strong> 1000</p>
                <p><strong>random_state:</strong> {random_state}</p>
                <small>Will tune hidden layers, alpha, learning rate</small>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 🚀 Run Baseline Regression Models")
        st.info("""
        **Note:** 
        - Linear Regression has no hyperparameters (simple baseline)
        - Random Forest & Neural Network use default sklearn parameters
        - After baseline, we'll tune RF and NN hyperparameters
        """)
        
        if st.button("🚀 Run Baseline Regression", key="run_reg_baseline"):
            with st.spinner("Training baseline regression models..."):
                start_time = time.time()
                
                models = {
                    'Linear Regression': LinearRegression(),
                    'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=random_state),
                    'Neural Network Regressor': MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000, 
                                                           random_state=random_state)
                }
                
                results = {}
                training_times = {}
                
                for model_name, model in models.items():
                    model_start = time.time()
                    model.fit(X_train_r_scaled, y_train_r)
                    training_times[model_name] = time.time() - model_start
                    
                    y_pred = model.predict(X_test_r_scaled)
                    y_pred_train = model.predict(X_train_r_scaled)
                    
                    # Metrics
                    r2_test = r2_score(y_test_r, y_pred)
                    r2_train = r2_score(y_train_r, y_pred_train)
                    mse = mean_squared_error(y_test_r, y_pred)
                    rmse = np.sqrt(mse)
                    mae = mean_absolute_error(y_test_r, y_pred)
                    mape = mean_absolute_percentage_error(y_test_r, y_pred)
                    
                    results[model_name] = {
                        'model': model,
                        'r2_test': r2_test,
                        'r2_train': r2_train,
                        'mse': mse,
                        'rmse': rmse,
                        'mae': mae,
                        'mape': mape,
                        'predictions': y_pred,
                        'residuals': y_test_r - y_pred,
                        'training_time': training_times[model_name]
                    }
                
                st.session_state.reg_baseline = results
                total_time = time.time() - start_time
                st.success(f"✅ Baseline regression models trained in {total_time:.2f} seconds!")
        
        if st.session_state.reg_baseline:
            results = st.session_state.reg_baseline
            
            # Performance Summary
            st.markdown("### 📈 Performance Summary")
            summary_data = []
            for model_name, metrics in results.items():
                summary_data.append({
                    'Model': model_name,
                    'R² (Test)': metrics['r2_test'],
                    'R² (Train)': metrics['r2_train'],
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'MAPE (%)': metrics['mape'] * 100,
                    'Training Time (s)': f"{metrics['training_time']:.3f}"
                })
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
            
            # Visualizations
            col1, col2 = st.columns(2)
            with col1:
                fig_r2 = px.bar(summary_df, x='Model', y='R² (Test)',
                              title="Baseline Models: R² Score Comparison",
                              text_auto='.3f', color='R² (Test)',
                              color_continuous_scale='RdYlGn')
                st.plotly_chart(fig_r2, use_container_width=True)
            
            with col2:
                fig_rmse = px.bar(summary_df, x='Model', y='RMSE',
                                title="Baseline Models: RMSE Comparison",
                                text_auto='.3f', color='RMSE',
                                color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig_rmse, use_container_width=True)
            
            # Quick Prediction Plots
            st.markdown("### 📊 Quick Prediction Visualization")
            
            for model_name, metrics in results.items():
                with st.expander(f"{model_name} Predictions", expanded=False):
                    fig = plot_regression_performance(y_test_r, metrics['predictions'], model_name)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Feature Importance (Random Forest)
            st.markdown("### 🔍 Feature Importance (Random Forest - Baseline)")
            rf_model = results['Random Forest Regressor']['model']
            fig_fi, _, _ = plot_feature_importance(rf_model, X_reg.columns,
                                                 "Random Forest Feature Importance (Baseline)")
            if fig_fi:
                st.plotly_chart(fig_fi, use_container_width=True)
    
    # ============================================
    # TAB 2: HYPERPARAMETER TUNING
    # ============================================
    with reg_tab2:
        st.subheader("⚙️ Regression Hyperparameter Tuning")
        
        if st.button("🔧 Tune Regression Models", key="run_reg_tuning"):
            with st.spinner("Tuning regression models..."):
                start_time = time.time()
                
                tuned_results = {}
                
                # Random Forest Regressor Tuning
                with st.expander("Random Forest Regressor Tuning", expanded=True):
                    param_grid_rf = {
                        'n_estimators': [50, 100, 150, 200, 250],
                        'max_depth': [5, 10, 15, 20, None],
                        'min_samples_split': [2, 5, 10]
                    }
                    grid_rf = GridSearchCV(RandomForestRegressor(random_state=random_state),
                                          param_grid_rf, cv=cv_folds_reg,
                                          scoring='neg_mean_squared_error',
                                          n_jobs=-1, verbose=0)
                    grid_rf.fit(X_train_r_scaled, y_train_r)
                    
                    best_rmse = np.sqrt(-grid_rf.best_score_)
                    st.success(f"**Best Parameters:** {grid_rf.best_params_} | "
                              f"**Best RMSE:** {best_rmse:.3f}")
                    
                    # n_estimators vs RMSE plot
                    results_df = pd.DataFrame(grid_rf.cv_results_)
                    results_df['rmse'] = np.sqrt(-results_df['mean_test_score'])
                    
                    simple_data = results_df[results_df['param_min_samples_split'] == 2]
                    rf_trees_data = simple_data.groupby('param_n_estimators')['rmse'].mean().reset_index()
                    
                    fig_rf_trees = px.line(rf_trees_data, x='param_n_estimators', y='rmse',
                                          title="Random Forest: RMSE vs Number of Trees",
                                          markers=True)
                    fig_rf_trees.add_vline(x=grid_rf.best_params_['n_estimators'], line_dash="dash",
                                         annotation_text=f"Optimal: {grid_rf.best_params_['n_estimators']} trees")
                    st.plotly_chart(fig_rf_trees, use_container_width=True)
                    
                    # Hyperparameter heatmap
                    pivot_data = simple_data.pivot_table(values='rmse',
                                                        index='param_max_depth',
                                                        columns='param_n_estimators')
                    
                    fig_rf_heatmap = px.imshow(pivot_data.values,
                                              x=[str(col) for col in pivot_data.columns],
                                              y=[str(idx) for idx in pivot_data.index],
                                              title="Hyperparameter Heatmap: Max Depth vs n_estimators",
                                              color_continuous_scale='RdYlGn_r',
                                              text_auto='.3f')
                    fig_rf_heatmap.update_layout(height=400)
                    st.plotly_chart(fig_rf_heatmap, use_container_width=True)
                    
                    # Feature importance
                    best_rf = grid_rf.best_estimator_
                    fig_rf_fi, _, _ = plot_feature_importance(best_rf, X_reg.columns,
                                                            "Random Forest Feature Importance (Tuned)")
                    st.plotly_chart(fig_rf_fi, use_container_width=True)
                    
                    # Evaluate best model
                    y_pred = best_rf.predict(X_test_r_scaled)
                    
                    tuned_results['Random Forest Regressor'] = {
                        'model': best_rf,
                        'best_params': grid_rf.best_params_,
                        'best_rmse': best_rmse,
                        'r2_test': r2_score(y_test_r, y_pred),
                        'rmse': np.sqrt(mean_squared_error(y_test_r, y_pred)),
                        'mae': mean_absolute_error(y_test_r, y_pred),
                        'mape': mean_absolute_percentage_error(y_test_r, y_pred),
                        'predictions': y_pred,
                        'residuals': y_test_r - y_pred
                    }
                
                # Neural Network Regressor Tuning
                with st.expander("Neural Network Regressor Tuning", expanded=True):
                    param_grid_nn = {
                        'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (50, 25)],
                        'alpha': [0.0001, 0.001, 0.01, 0.1],
                        'learning_rate_init': [0.001, 0.01, 0.1]
                    }
                    grid_nn = GridSearchCV(MLPRegressor(max_iter=1000, random_state=random_state),
                                          param_grid_nn, cv=cv_folds_reg,
                                          scoring='neg_mean_squared_error',
                                          n_jobs=-1, verbose=0)
                    grid_nn.fit(X_train_r_scaled, y_train_r)
                    
                    best_rmse = np.sqrt(-grid_nn.best_score_)
                    st.success(f"**Best Parameters:** {grid_nn.best_params_} | "
                              f"**Best RMSE:** {best_rmse:.3f}")
                    
                    # Architecture vs RMSE plot
                    results_df = pd.DataFrame(grid_nn.cv_results_)
                    results_df['rmse'] = np.sqrt(-results_df['mean_test_score'])
                    
                    simple_data = results_df[results_df['param_alpha'] == 0.001]
                    simple_data = simple_data[simple_data['param_learning_rate_init'] == 0.01]
                    
                    fig_nn_arch = px.bar(simple_data, x='param_hidden_layer_sizes', y='rmse',
                                        title="Neural Network: Architecture vs RMSE",
                                        labels={'param_hidden_layer_sizes': 'Hidden Layers', 
                                                'rmse': 'RMSE'})
                    st.plotly_chart(fig_nn_arch, use_container_width=True)
                    
                    # Learning curves
                    best_nn = grid_nn.best_estimator_
                    
                    # Create learning curves manually for regression
                    train_sizes = np.linspace(0.1, 1.0, 5)
                    train_scores = []
                    test_scores = []
                    
                    for train_size in train_sizes:
                        n_samples = int(len(X_train_r_scaled) * train_size)
                        X_subset = X_train_r_scaled[:n_samples]
                        y_subset = y_train_r[:n_samples]
                        
                        best_nn.fit(X_subset, y_subset)
                        train_pred = best_nn.predict(X_subset)
                        test_pred = best_nn.predict(X_test_r_scaled)
                        
                        train_scores.append(r2_score(y_subset, train_pred))
                        test_scores.append(r2_score(y_test_r, test_pred))
                    
                    fig_nn_lc = go.Figure()
                    fig_nn_lc.add_trace(go.Scatter(
                        x=train_sizes * len(X_train_r_scaled),
                        y=train_scores,
                        mode='lines+markers',
                        name='Training R²',
                        line=dict(color='blue', width=3)
                    ))
                    fig_nn_lc.add_trace(go.Scatter(
                        x=train_sizes * len(X_train_r_scaled),
                        y=test_scores,
                        mode='lines+markers',
                        name='Validation R²',
                        line=dict(color='green', width=3)
                    ))
                    
                    fig_nn_lc.update_layout(
                        title="Neural Network Learning Curves",
                        xaxis_title="Training Examples",
                        yaxis_title="R² Score",
                        height=400
                    )
                    
                    st.plotly_chart(fig_nn_lc, use_container_width=True)
                    
                    # Evaluate best model
                    y_pred = best_nn.predict(X_test_r_scaled)
                    
                    tuned_results['Neural Network Regressor'] = {
                        'model': best_nn,
                        'best_params': grid_nn.best_params_,
                        'best_rmse': best_rmse,
                        'r2_test': r2_score(y_test_r, y_pred),
                        'rmse': np.sqrt(mean_squared_error(y_test_r, y_pred)),
                        'mae': mean_absolute_error(y_test_r, y_pred),
                        'mape': mean_absolute_percentage_error(y_test_r, y_pred),
                        'predictions': y_pred,
                        'residuals': y_test_r - y_pred
                    }
                
                st.session_state.reg_tuned = tuned_results
                tuning_time = time.time() - start_time
                st.success(f"✅ Regression hyperparameter tuning completed in {tuning_time:.2f} seconds!")
    
    # ============================================
    # TAB 3: MODEL DIAGNOSTICS
    # ============================================
    with reg_tab3:
        st.subheader("🔍 Regression Model Diagnostics")
        
        if st.session_state.reg_tuned:
            tuned_results = st.session_state.reg_tuned
            
            # Comprehensive Diagnostics for Tuned Models Only
            # Linear Regression has no tuned version, so only show RF and NN
            st.markdown("### 📊 Tuned Models Diagnostics")
            st.info("Note: Linear Regression has no hyperparameters to tune, so diagnostics shown only for Random Forest and Neural Network")
            
            for model_name in ['Random Forest Regressor', 'Neural Network Regressor']:
                if model_name in tuned_results:
                    with st.expander(f"{model_name} Diagnostics", expanded=True):
                        metrics = tuned_results[model_name]
                        
                        # Create comprehensive diagnostics plot
                        fig = plot_regression_performance(y_test_r, metrics['predictions'], model_name)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Error Statistics
                        st.markdown("#### 📊 Error Statistics")
                        
                        error_stats = pd.DataFrame({
                            'Statistic': ['Mean Error', 'Std Error', 'Min Error', 'Max Error', 
                                         'MSE', 'RMSE', 'MAE', 'MAPE (%)', 'R²'],
                            'Value': [
                                metrics['residuals'].mean(),
                                metrics['residuals'].std(),
                                metrics['residuals'].min(),
                                metrics['residuals'].max(),
                                metrics['rmse']**2,
                                metrics['rmse'],
                                metrics['mae'],
                                metrics['mape'] * 100,
                                metrics['r2_test']
                            ]
                        })
                        
                        st.dataframe(error_stats.style.format({'Value': '{:.4f}'}), use_container_width=True)
                        
                        # Normality test
                        from scipy import stats
                        shapiro_test = stats.shapiro(metrics['residuals'])
                        st.markdown(f"**Shapiro-Wilk Normality Test:** p-value = {shapiro_test.pvalue:.4f}")
                        if shapiro_test.pvalue > 0.05:
                            st.success("✅ Residuals appear normally distributed")
                        else:
                            st.warning("⚠️ Residuals may not be normally distributed")
            
            # Show Linear Regression baseline diagnostics separately
            if st.session_state.reg_baseline and 'Linear Regression' in st.session_state.reg_baseline:
                st.markdown("---")
                st.markdown("### 📈 Linear Regression (Baseline) Diagnostics")
                st.info("Linear Regression has no hyperparameters to tune, showing baseline diagnostics")
                
                with st.expander("Linear Regression Diagnostics", expanded=False):
                    metrics = st.session_state.reg_baseline['Linear Regression']
                    
                    # Create diagnostics plot
                    fig_lr = plot_regression_performance(y_test_r, metrics['predictions'], 'Linear Regression (Baseline)')
                    st.plotly_chart(fig_lr, use_container_width=True)
                    
                    # Error Statistics
                    error_stats_lr = pd.DataFrame({
                        'Statistic': ['Mean Error', 'Std Error', 'Min Error', 'Max Error', 
                                     'MSE', 'RMSE', 'MAE', 'MAPE (%)', 'R²'],
                        'Value': [
                            metrics['residuals'].mean(),
                            metrics['residuals'].std(),
                            metrics['residuals'].min(),
                            metrics['residuals'].max(),
                            metrics['rmse']**2,
                            metrics['rmse'],
                            metrics['mae'],
                            metrics['mape'] * 100,
                            metrics['r2_test']
                        ]
                    })
                    
                    st.dataframe(error_stats_lr.style.format({'Value': '{:.4f}'}), use_container_width=True)
    
    # ============================================
    # TAB 4: BASELINE VS TUNED COMPARISON
    # ============================================
    with reg_tab4:
        st.subheader("📈 Regression: Baseline vs Tuned Comparison")
        
        if st.session_state.reg_baseline and st.session_state.reg_tuned:
            baseline = st.session_state.reg_baseline
            tuned = st.session_state.reg_tuned
            
            # Show note about Linear Regression
            st.info("""
            **Note on Linear Regression:** 
            Linear Regression has no hyperparameters to tune in sklearn's implementation. 
            Therefore, only Random Forest and Neural Network are shown in the comparison below.
            """)
            
            # R² Improvement for tunable models
            st.markdown("### 📊 R² Score Improvement (Tunable Models)")
            
            models_to_compare = ['Random Forest Regressor', 'Neural Network Regressor']
            
            baseline_r2 = [baseline[model]['r2_test'] for model in models_to_compare]
            tuned_r2 = [tuned[model]['r2_test'] for model in models_to_compare]
            improvements_r2 = [tuned_r2[i] - baseline_r2[i] for i in range(len(models_to_compare))]
            
            fig_r2_improve = go.Figure()
            fig_r2_improve.add_trace(go.Bar(
                x=models_to_compare,
                y=baseline_r2,
                name='Baseline',
                marker_color='#1f77b4',
                text=[f'{v:.3f}' for v in baseline_r2],
                textposition='auto'
            ))
            fig_r2_improve.add_trace(go.Bar(
                x=models_to_compare,
                y=tuned_r2,
                name='Tuned',
                marker_color='#ff7f0e',
                text=[f'{v:.3f}' for v in tuned_r2],
                textposition='auto'
            ))
            
            for i, (model, imp) in enumerate(zip(models_to_compare, improvements_r2)):
                fig_r2_improve.add_annotation(
                    x=model,
                    y=max(baseline_r2[i], tuned_r2[i]) + 0.02,
                    text=f"+{imp:.3f}" if imp > 0 else f"{imp:.3f}",
                    showarrow=False,
                    font=dict(color='green' if imp > 0 else 'red', size=12)
                )
            
            fig_r2_improve.update_layout(
                title="R² Score: Baseline vs Tuned Comparison",
                xaxis_title="Model",
                yaxis_title="R² Score",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig_r2_improve, use_container_width=True)
            
            # RMSE Improvement
            st.markdown("### 📉 RMSE Improvement (Tunable Models)")
            
            baseline_rmse = [baseline[model]['rmse'] for model in models_to_compare]
            tuned_rmse = [tuned[model]['rmse'] for model in models_to_compare]
            improvements_rmse = [baseline_rmse[i] - tuned_rmse[i] for i in range(len(models_to_compare))]
            
            fig_rmse_improve = go.Figure()
            fig_rmse_improve.add_trace(go.Bar(
                x=models_to_compare,
                y=baseline_rmse,
                name='Baseline',
                marker_color='#1f77b4',
                text=[f'{v:.3f}' for v in baseline_rmse],
                textposition='auto'
            ))
            fig_rmse_improve.add_trace(go.Bar(
                x=models_to_compare,
                y=tuned_rmse,
                name='Tuned',
                marker_color='#ff7f0e',
                text=[f'{v:.3f}' for v in tuned_rmse],
                textposition='auto'
            ))
            
            for i, (model, imp) in enumerate(zip(models_to_compare, improvements_rmse)):
                fig_rmse_improve.add_annotation(
                    x=model,
                    y=max(baseline_rmse[i], tuned_rmse[i]) + 0.02,
                    text=f"-{imp:.3f}" if imp > 0 else f"{imp:.3f}",
                    showarrow=False,
                    font=dict(color='green' if imp > 0 else 'red', size=12)
                )
            
            fig_rmse_improve.update_layout(
                title="RMSE: Baseline vs Tuned Comparison (Lower is Better)",
                xaxis_title="Model",
                yaxis_title="RMSE",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig_rmse_improve, use_container_width=True)
            
            # Show Linear Regression baseline separately
            st.markdown("---")
            st.markdown("### 📊 Linear Regression (Baseline Only)")
            
            if 'Linear Regression' in baseline:
                lr_metrics = baseline['Linear Regression']
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("R²", f"{lr_metrics['r2_test']:.3f}")
                with col2:
                    st.metric("RMSE", f"{lr_metrics['rmse']:.3f}")
                with col3:
                    st.metric("MAE", f"{lr_metrics['mae']:.3f}")
                with col4:
                    st.metric("Training Time", f"{lr_metrics['training_time']:.3f}s")
                
                st.info("Linear Regression serves as a simple baseline model with no hyperparameters to tune.")
            
            # Feature Importance Comparison (Random Forest)
            if 'Random Forest Regressor' in baseline and 'Random Forest Regressor' in tuned:
                st.markdown("### 🔄 Feature Importance: Baseline vs Tuned (Random Forest)")
                
                baseline_rf = baseline['Random Forest Regressor']['model']
                tuned_rf = tuned['Random Forest Regressor']['model']
                
                # Get feature importances
                baseline_imp = baseline_rf.feature_importances_
                tuned_imp = tuned_rf.feature_importances_
                
                # Create comparison dataframe
                fi_comparison = pd.DataFrame({
                    'Feature': X_reg.columns,
                    'Baseline': baseline_imp,
                    'Tuned': tuned_imp,
                    'Difference': tuned_imp - baseline_imp
                }).sort_values('Tuned', ascending=False)
                
                # Plot comparison
                fig_fi_comp = go.Figure()
                fig_fi_comp.add_trace(go.Bar(
                    x=fi_comparison['Feature'],
                    y=fi_comparison['Baseline'],
                    name='Baseline',
                    marker_color='#1f77b4'
                ))
                fig_fi_comp.add_trace(go.Bar(
                    x=fi_comparison['Feature'],
                    y=fi_comparison['Tuned'],
                    name='Tuned',
                    marker_color='#ff7f0e'
                ))
                
                fig_fi_comp.update_layout(
                    title="Feature Importance: Baseline vs Tuned (Random Forest)",
                    xaxis_title="Features",
                    yaxis_title="Importance",
                    height=400,
                    xaxis_tickangle=-45,
                    barmode='group'
                )
                
                st.plotly_chart(fig_fi_comp, use_container_width=True)
                
                # Comprehensive Comparison Summary
                st.markdown("### 📋 Comparison Summary")
                
                summary_data = []
                for model_name in models_to_compare:
                    if model_name in baseline and model_name in tuned:
                        summary_data.append({
                            'Model': model_name,
                            'Baseline R²': f"{baseline[model_name]['r2_test']:.3f}",
                            'Tuned R²': f"{tuned[model_name]['r2_test']:.3f}",
                            'R² Improvement': f"{(tuned[model_name]['r2_test'] - baseline[model_name]['r2_test']):+.3f}",
                            'Baseline RMSE': f"{baseline[model_name]['rmse']:.3f}",
                            'Tuned RMSE': f"{tuned[model_name]['rmse']:.3f}",
                            'RMSE Reduction': f"{(baseline[model_name]['rmse'] - tuned[model_name]['rmse']):+.3f}",
                            'Best Parameters': str(tuned[model_name]['best_params'])
                        })
                
                if summary_data:
                    summary_df = pd.DataFrame(summary_data)
                    st.dataframe(summary_df, use_container_width=True)
    
    # ============================================
    # TAB 5: DETAILED REGRESSION REPORTS
    # ============================================
    with reg_tab5:
        st.subheader("📋 Detailed Regression Reports")
        
        if st.session_state.reg_baseline:
            baseline = st.session_state.reg_baseline
            
            for model_name in ['Linear Regression', 'Random Forest Regressor', 'Neural Network Regressor']:
                if model_name in baseline:
                    with st.expander(f"{model_name} Detailed Report", expanded=False):
                        metrics = baseline[model_name]
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("R² (Test)", f"{metrics['r2_test']:.3f}")
                        with col2:
                            st.metric("RMSE", f"{metrics['rmse']:.3f}")
                        with col3:
                            st.metric("MAE", f"{metrics['mae']:.3f}")
                        with col4:
                            st.metric("MAPE", f"{metrics['mape']*100:.2f}%")
                        
                        # Prediction statistics
                        st.markdown("#### 📊 Prediction Statistics")
                        
                        pred_stats = pd.DataFrame({
                            'Statistic': ['Mean Prediction', 'Std Prediction', 'Min Prediction', 'Max Prediction',
                                         'Mean Actual', 'Std Actual', 'Min Actual', 'Max Actual'],
                            'Value': [
                                metrics['predictions'].mean(),
                                metrics['predictions'].std(),
                                metrics['predictions'].min(),
                                metrics['predictions'].max(),
                                y_test_r.mean(),
                                y_test_r.std(),
                                y_test_r.min(),
                                y_test_r.max()
                            ]
                        })
                        
                        st.dataframe(pred_stats.style.format({'Value': '{:.3f}'}), use_container_width=True)

# ==========================
# TAB 4: EXPORT RESULTS
# ==========================
with tab4:
    st.header("💾 Export Results for Report")
    
    st.markdown("""
    ## 📋 Report Generation
    
    Use this section to export all results for your assignment report.
    The report should include:
    1. Problem description
    2. Methods used (kNN, Random Forest, Neural Networks for both classification and regression)
    3. Results with visualizations
    4. Discussion and conclusions
    """)
    
    # Generate comprehensive report
    if st.button("📄 Generate Complete Report", key="generate_report"):
        report_data = {
            'assignment_info': {
                'title': 'Wine Quality ML Assignment',
                'description': 'Classification and Regression Analysis',
                'date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'test_size': test_size,
                'random_state': random_state,
                'normalize_features': normalize_features
            },
            'dataset_info': {
                'shape': df.shape,
                'features': list(df.columns),
                'target_variables': ['quality', 'alcohol'],
                'quality_distribution': dict(df['quality'].value_counts().sort_index())
            },
            'classification_results': {},
            'regression_results': {},
            'feature_importance': {},
            'conclusions': {}
        }
        
        # Add classification results
        if st.session_state.cls_baseline:
            baseline = st.session_state.cls_baseline
            report_data['classification_results']['baseline'] = {}
            
            for model_name, metrics in baseline.items():
                report_data['classification_results']['baseline'][model_name] = {
                    'accuracy': float(metrics['accuracy']),
                    'precision': float(metrics['precision']),
                    'recall': float(metrics['recall']),
                    'f1': float(metrics['f1']),
                    'training_time': float(metrics['training_time'])
                }
        
        if st.session_state.cls_tuned:
            tuned = st.session_state.cls_tuned
            report_data['classification_results']['tuned'] = {}
            
            for model_name, metrics in tuned.items():
                report_data['classification_results']['tuned'][model_name] = {
                    'best_params': str(metrics['best_params']),
                    'cv_score': float(metrics['cv_score']),
                    'accuracy': float(metrics['accuracy']),
                    'precision': float(metrics['precision']),
                    'recall': float(metrics['recall']),
                    'f1': float(metrics['f1'])
                }
        
        # Add regression results
        if st.session_state.reg_baseline:
            baseline = st.session_state.reg_baseline
            report_data['regression_results']['baseline'] = {}
            
            for model_name, metrics in baseline.items():
                report_data['regression_results']['baseline'][model_name] = {
                    'r2_test': float(metrics['r2_test']),
                    'r2_train': float(metrics['r2_train']),
                    'rmse': float(metrics['rmse']),
                    'mae': float(metrics['mae']),
                    'mape': float(metrics['mape']),
                    'training_time': float(metrics['training_time'])
                }
        
        if st.session_state.reg_tuned:
            tuned = st.session_state.reg_tuned
            report_data['regression_results']['tuned'] = {}
            
            for model_name, metrics in tuned.items():
                report_data['regression_results']['tuned'][model_name] = {
                    'best_params': str(metrics['best_params']),
                    'best_rmse': float(metrics['best_rmse']),
                    'r2_test': float(metrics['r2_test']),
                    'rmse': float(metrics['rmse']),
                    'mae': float(metrics['mae']),
                    'mape': float(metrics['mape'])
                }
        
        # Convert to JSON
        report_json = json.dumps(report_data, indent=2, default=str)
        
        # Download buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.download_button(
                label="📥 Download Report (JSON)",
                data=report_json,
                file_name="wine_ml_assignment_report.json",
                mime="application/json"
            )
        
        with col2:
            # Create summary CSV
            summary_data = []
            
            # Classification summary
            if 'classification_results' in report_data:
                for version, models in report_data['classification_results'].items():
                    for model_name, metrics in models.items():
                        summary_data.append({
                            'Task': 'Classification',
                            'Model': model_name,
                            'Version': version,
                            'Accuracy': metrics.get('accuracy', 'N/A'),
                            'Precision': metrics.get('precision', 'N/A'),
                            'Recall': metrics.get('recall', 'N/A'),
                            'F1-Score': metrics.get('f1', 'N/A'),
                            'CV_Score': metrics.get('cv_score', 'N/A'),
                            'Parameters': str(metrics.get('best_params', 'default'))
                        })
            
            # Regression summary
            if 'regression_results' in report_data:
                for version, models in report_data['regression_results'].items():
                    for model_name, metrics in models.items():
                        summary_data.append({
                            'Task': 'Regression',
                            'Model': model_name,
                            'Version': version,
                            'R2': metrics.get('r2_test', 'N/A'),
                            'RMSE': metrics.get('rmse', 'N/A'),
                            'MAE': metrics.get('mae', 'N/A'),
                            'Best_RMSE': metrics.get('best_rmse', 'N/A'),
                            'Parameters': str(metrics.get('best_params', 'default'))
                        })
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                csv_data = summary_df.to_csv(index=False)
                
                st.download_button(
                    label="📊 Download Summary (CSV)",
                    data=csv_data,
                    file_name="ml_results_summary.csv",
                    mime="text/csv"
                )
        
        with col3:
            # Create markdown report
            markdown_report = f"""
# Wine Quality ML Assignment Report

## 1. Dataset Overview
- Total samples: {df.shape[0]}
- Features: {df.shape[1] - 2} (1-10 for regression, 1-11 for classification)
- Target variables: Quality (classification), Alcohol (regression)
- Test size: {test_size*100}%
- Random seed: {random_state}

## 2. Classification Results
"""
            
            if 'classification_results' in report_data:
                for version, models in report_data['classification_results'].items():
                    markdown_report += f"\n### {version.title()} Models\n"
                    for model_name, metrics in models.items():
                        if version == 'baseline':
                            markdown_report += f"- **{model_name}**: Accuracy = {metrics.get('accuracy', 'N/A'):.3f}, "
                            markdown_report += f"Precision = {metrics.get('precision', 'N/A'):.3f}, "
                            markdown_report += f"Recall = {metrics.get('recall', 'N/A'):.3f}, "
                            markdown_report += f"F1-Score = {metrics.get('f1', 'N/A'):.3f}\n"
                        else:
                            markdown_report += f"- **{model_name}**: Best Parameters = {metrics.get('best_params', 'N/A')}, "
                            markdown_report += f"CV Accuracy = {metrics.get('cv_score', 'N/A'):.3f}, "
                            markdown_report += f"Test Accuracy = {metrics.get('accuracy', 'N/A'):.3f}\n"
            
            markdown_report += "\n## 3. Regression Results\n"
            
            if 'regression_results' in report_data:
                for version, models in report_data['regression_results'].items():
                    markdown_report += f"\n### {version.title()} Models\n"
                    for model_name, metrics in models.items():
                        if version == 'baseline':
                            markdown_report += f"- **{model_name}**: R² = {metrics.get('r2_test', 'N/A'):.3f}, "
                            markdown_report += f"RMSE = {metrics.get('rmse', 'N/A'):.3f}, "
                            markdown_report += f"MAE = {metrics.get('mae', 'N/A'):.3f}\n"
                        else:
                            markdown_report += f"- **{model_name}**: Best Parameters = {metrics.get('best_params', 'N/A')}, "
                            markdown_report += f"Best RMSE = {metrics.get('best_rmse', 'N/A'):.3f}, "
                            markdown_report += f"Test R² = {metrics.get('r2_test', 'N/A'):.3f}\n"
            
            markdown_report += f"""
## 4. Conclusions

### Key Findings:
1. **Classification**: [Based on results, describe which model performed best]
2. **Regression**: [Based on results, describe which model performed best]
3. **Hyperparameter Tuning**: [Describe improvements from tuning]
4. **Feature Importance**: [Describe most important features]

### Recommendations:
- For wine quality classification: [Recommend best model based on accuracy and other metrics]
- For alcohol content prediction: [Recommend best model based on R² and RMSE]
- Most important features for quality prediction: [List top features from Random Forest]
- Most important features for alcohol prediction: [List top features from Random Forest]

---
*Report generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
            
            st.download_button(
                label="📝 Download Report (Markdown)",
                data=markdown_report,
                file_name="wine_ml_report.md",
                mime="text/markdown"
            )
        
        st.success("✅ Report generation complete! Download the files for your assignment submission.")
    
    # Assignment Checklist
    st.markdown("---")
    st.markdown("""
    ### 📚 Assignment Requirements Checklist
    
    ✅ **Classification Tasks:**
    1. Classify wines using variables 1-11 ✓
    2. Split dataset into training/test sets ✓
    3. Use kNN, Random Forests, Neural Networks ✓
    4. Compare performance with metrics ✓
    5. Tune hyperparameters systematically ✓
    6. Summarize classification results ✓
    
    ✅ **Regression Tasks:**
    7. Predict alcohol using variables 1-10 ✓
    8. Split dataset into training/test sets ✓
    9. Use Linear Regression, Random Forests, Neural Networks ✓
    10. Compare performance with metrics ✓
    11. Tune hyperparameters systematically ✓
    12. Summarize regression results ✓
    
    ✅ **Additional:**
    13. Explore feature importance with Random Forests ✓
    14. Generate comprehensive report ✓
    
    **All assignment requirements are fully covered in this application!**
    """)

# ==========================
# FOOTER
# ==========================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em; padding: 1rem;'>
    <p>🍷 <b>Wine Quality ML Assignment</b> | Complete Classification & Regression Analysis</p>
    <p>📚 Covers all assignment requirements: kNN, Random Forest, Neural Networks for both classification and regression</p>
    <p>📊 Includes hyperparameter tuning, feature importance, and comprehensive visualizations</p>
</div>
""", unsafe_allow_html=True)
