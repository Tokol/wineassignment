# data_loader.py
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go


class DataLoader:
    def __init__(self):
        self.df = None
        self.features = None
        self.target = None
        self.scaler = StandardScaler()

    def load_sample_data(self, path):
        """Load sample wine dataset"""
        try:
            self.df = pd.read_csv(path)
            st.session_state['df'] = self.df
            return self.df
        except Exception as e:
            st.error(f"Error loading sample data: {e}")
            return None

    def load_custom_data(self, uploaded_file):
        """Load user-uploaded CSV"""
        try:
            self.df = pd.read_csv(uploaded_file)
            st.session_state['df'] = self.df
            return self.df
        except Exception as e:
            st.error(f"Error loading uploaded data: {e}")
            return None

    def validate_data(self, df):
        """Validate wine dataset structure"""
        if df is None:
            return False

        # Check for required columns
        required_cols = ['fixed acidity', 'volatile acidity', 'citric acid',
                         'residual sugar', 'chlorides', 'free sulfur dioxide',
                         'total sulfur dioxide', 'density', 'pH', 'sulphates',
                         'alcohol', 'quality']

        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            st.warning(f"Missing columns: {missing_cols}")
            return False

        # Check data types
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < len(required_cols):
            st.warning("Some columns may not be numeric")

        return True

    def preprocess_for_classification(self, df, group_classes=True):
        """Prepare data for classification"""
        if df is None:
            return None, None, None, None

        # Group quality into 3 classes if requested
        if group_classes:
            df = df.copy()
            df['quality_group'] = pd.cut(
                df['quality'],
                bins=[0, 4, 6, 10],
                labels=['Low', 'Medium', 'High']
            )
            target = 'quality_group'
        else:
            target = 'quality'

        # Features and target
        feature_cols = [col for col in df.columns if col not in ['quality', 'quality_group']]
        X = df[feature_cols]
        y = df[target]

        return X, y, feature_cols, target

    def preprocess_for_regression(self, df):
        """Prepare data for regression (predict alcohol)"""
        if df is None:
            return None, None, None, None

        # Features: everything except alcohol and quality
        feature_cols = [col for col in df.columns if col not in ['alcohol', 'quality']]
        X = df[feature_cols]
        y = df['alcohol']  # Predict alcohol content

        return X, y, feature_cols, 'alcohol'

    def create_train_test_split(self, X, y, test_size=0.2, random_state=42):
        """Create train/test split"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if y.dtype == 'object' else None
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def get_data_stats(self, df):
        """Get basic statistics about the dataset"""
        stats = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "quality_distribution": df['quality'].value_counts().sort_index().to_dict(),
            "alcohol_stats": {
                "mean": df['alcohol'].mean(),
                "std": df['alcohol'].std(),
                "min": df['alcohol'].min(),
                "max": df['alcohol'].max()
            }
        }
        return stats

    def create_data_visualizations(self, df):
        """Create initial data visualizations"""
        plots = {}

        # Quality distribution histogram
        fig1 = px.histogram(
            df, x='quality',
            title='Distribution of Wine Quality Scores',
            labels={'quality': 'Quality Score', 'count': 'Number of Wines'},
            color_discrete_sequence=['#3B82F6']
        )
        plots['quality_dist'] = fig1

        # Alcohol vs Quality scatter
        fig2 = px.scatter(
            df, x='alcohol', y='quality',
            title='Alcohol Content vs Quality Score',
            labels={'alcohol': 'Alcohol (%)', 'quality': 'Quality Score'},
            trendline='ols',
            color_discrete_sequence=['#10B981']
        )
        plots['alcohol_vs_quality'] = fig2

        # Correlation heatmap
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()

        fig3 = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmin=-1,
            zmax=1,
            text=corr_matrix.round(2).values,
            texttemplate='%{text}',
            hoverongaps=False
        ))

        fig3.update_layout(
            title='Feature Correlation Heatmap',
            height=600
        )
        plots['correlation'] = fig3

        return plots