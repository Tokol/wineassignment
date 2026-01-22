# visualization.py
import plotly.graph_objects as go
import plotly.express as px
import plotly.subplots as sp
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.decomposition import PCA


class Visualization:
    def __init__(self):
        self.color_discrete_map = {
            'Low': '#EF4444',  # Red
            'Medium': '#F59E0B',  # Orange
            'High': '#10B981',  # Green
            'K-Nearest Neighbors': '#3B82F6',
            'Random Forest': '#10B981',
            'Neural Network': '#8B5CF6'
        }

    def create_hyperparameter_explorer(self, model_name, param_name, param_range, scores):
        """Create interactive hyperparameter exploration visualization"""
        fig = go.Figure()

        param_values = list(param_range)

        fig.add_trace(go.Scatter(
            x=param_values,
            y=scores,
            mode='lines+markers',
            line=dict(color='#3B82F6', width=3),
            marker=dict(size=8, color='white', line=dict(width=2, color='#3B82F6')),
            name='Accuracy'
        ))

        # Find best parameter
        best_idx = np.argmax(scores)
        best_param = param_values[best_idx]
        best_score = scores[best_idx]

        # Add best point annotation
        fig.add_trace(go.Scatter(
            x=[best_param],
            y=[best_score],
            mode='markers',
            marker=dict(size=15, color='#10B981', symbol='star'),
            name=f'Best: {best_param}'
        ))

        fig.update_layout(
            title=f'Hyperparameter Tuning: {param_name}',
            xaxis_title=param_name,
            yaxis_title='Accuracy',
            hovermode='x unified',
            height=400,
            annotations=[
                dict(
                    x=best_param,
                    y=best_score,
                    xref="x",
                    yref="y",
                    text=f"Best: {best_score:.3f}",
                    showarrow=True,
                    arrowhead=7,
                    ax=0,
                    ay=-40
                )
            ]
        )

        return fig

    def create_decision_boundary(self, X, y, model, feature1_idx, feature2_idx, feature_names):
        """Create 2D decision boundary visualization"""
        # Reduce to 2 features
        X_2d = X[:, [feature1_idx, feature2_idx]]

        # Create mesh grid
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                             np.arange(y_min, y_max, 0.1))

        # Predict on mesh grid
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model.predict(mesh_points)
        Z = Z.reshape(xx.shape)

        # Create plot
        fig = go.Figure()

        # Add contour
        fig.add_trace(go.Contour(
            x=np.arange(x_min, x_max, 0.1),
            y=np.arange(y_min, y_max, 0.1),
            z=Z,
            colorscale=['#EF4444', '#F59E0B', '#10B981'],
            opacity=0.3,
            showscale=False,
            contours=dict(
                coloring='fill',
                showlabels=True
            )
        ))

        # Add scatter points
        unique_classes = np.unique(y)
        for i, cls in enumerate(unique_classes):
            mask = y == cls
            fig.add_trace(go.Scatter(
                x=X_2d[mask, 0],
                y=X_2d[mask, 1],
                mode='markers',
                marker=dict(
                    size=8,
                    color=self.color_discrete_map.get(cls, f'hsl({i * 120}, 70%, 50%)'),
                    line=dict(width=1, color='white')
                ),
                name=str(cls),
                text=[
                    f'Class: {cls}<br>{feature_names[feature1_idx]}: {x:.2f}<br>{feature_names[feature2_idx]}: {y:.2f}'
                    for x, y in X_2d[mask]],
                hoverinfo='text'
            ))

        fig.update_layout(
            title=f'Decision Boundary: {feature_names[feature1_idx]} vs {feature_names[feature2_idx]}',
            xaxis_title=feature_names[feature1_idx],
            yaxis_title=feature_names[feature2_idx],
            height=500,
            showlegend=True
        )

        return fig

    def create_feature_effect_plot(self, model, feature_idx, feature_name, X_train, feature_range=None):
        """Create feature effect plot (how changing a feature affects prediction)"""
        if feature_range is None:
            feature_range = np.linspace(X_train[:, feature_idx].min(),
                                        X_train[:, feature_idx].max(), 50)

        # Create synthetic data
        synthetic_data = np.repeat(X_train.mean(axis=0).reshape(1, -1), len(feature_range), axis=0)
        synthetic_data[:, feature_idx] = feature_range

        # Get predictions
        predictions = model.predict(synthetic_data)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=feature_range,
            y=predictions,
            mode='lines',
            line=dict(color='#3B82F6', width=3),
            name='Prediction'
        ))

        # Add confidence interval if available
        if hasattr(model, 'predict_proba'):
            probas = model.predict_proba(synthetic_data)
            confidence = probas.max(axis=1)

            fig.add_trace(go.Scatter(
                x=feature_range,
                y=predictions + confidence,
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))

            fig.add_trace(go.Scatter(
                x=feature_range,
                y=predictions - confidence,
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(59, 130, 246, 0.2)',
                name='Confidence'
            ))

        fig.update_layout(
            title=f'Effect of {feature_name} on Prediction',
            xaxis_title=feature_name,
            yaxis_title='Predicted Value',
            hovermode='x unified',
            height=400
        )

        return fig

    def create_model_comparison_radar(self, classification_results, regression_results):
        """Create radar chart comparing model performance across metrics"""

        metrics = ['Accuracy/R²', 'Precision/RMSE', 'Recall/MAE', 'Speed', 'Interpretability']

        # Normalize scores to 0-1 scale
        def normalize_scores(scores):
            min_val, max_val = min(scores), max(scores)
            if max_val == min_val:
                return [0.5] * len(scores)
            return [(s - min_val) / (max_val - min_val) for s in scores]

        fig = go.Figure()

        # Add traces for each model
        model_data = {}

        # Classification models
        for model_name, result in classification_results.items():
            if model_name in ['knn', 'random_forest', 'neural_network']:
                display_name = model_name.replace('_', ' ').title()
                scores = [
                    result['metrics']['accuracy'],
                    result['metrics']['precision'],
                    result['metrics']['recall'],
                    1 - result['metrics']['training_time'] / 10,  # Speed (inverse of time)
                    0.7 if model_name == 'knn' else 0.5 if model_name == 'random_forest' else 0.3  # Interpretability
                ]
                model_data[display_name] = normalize_scores(scores)

        # Regression models
        for model_name, result in regression_results.items():
            if model_name in ['linear_regression', 'random_forest', 'neural_network']:
                display_name = model_name.replace('_', ' ').title() + ' (Reg)'
                scores = [
                    result['metrics']['r2_score'],
                    1 - result['metrics']['rmse'] / 5,  # Normalize RMSE
                    1 - result['metrics']['mae'] / 3,  # Normalize MAE
                    1 - result['metrics']['training_time'] / 10,
                    0.8 if 'linear' in model_name else 0.5 if 'forest' in model_name else 0.3
                ]
                model_data[display_name] = normalize_scores(scores)

        # Plot each model
        colors = ['#3B82F6', '#10B981', '#8B5CF6', '#EF4444', '#F59E0B', '#6366F1']

        for i, (model_name, scores) in enumerate(model_data.items()):
            fig.add_trace(go.Scatterpolar(
                r=scores + [scores[0]],  # Close the polygon
                theta=metrics + [metrics[0]],
                fill='toself',
                name=model_name,
                line=dict(color=colors[i % len(colors)], width=2),
                opacity=0.7
            ))

        fig.update_layout(
            title='Model Comparison Radar Chart',
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            showlegend=True,
            height=500
        )

        return fig

    def create_learning_curve_viz(self, train_sizes, train_scores, test_scores, model_name):
        """Create learning curve visualization"""
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)

        fig = go.Figure()

        # Training scores
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=train_mean,
            mode='lines+markers',
            line=dict(color='#3B82F6', width=3),
            name='Training Score',
            error_y=dict(
                type='data',
                array=train_std,
                visible=True,
                color='#3B82F6',
                thickness=1.5,
                width=3
            )
        ))

        # Test scores
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=test_mean,
            mode='lines+markers',
            line=dict(color='#10B981', width=3),
            name='Cross-validation Score',
            error_y=dict(
                type='data',
                array=test_std,
                visible=True,
                color='#10B981',
                thickness=1.5,
                width=3
            )
        ))

        fig.update_layout(
            title=f'Learning Curve - {model_name}',
            xaxis_title='Training Examples',
            yaxis_title='Score',
            hovermode='x unified',
            height=400,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )

        return fig

    def create_bias_variance_tradeoff(self, model_complexities, train_errors, test_errors):
        """Create bias-variance tradeoff visualization"""
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=model_complexities,
            y=train_errors,
            mode='lines+markers',
            line=dict(color='#3B82F6', width=3),
            name='Training Error (Bias)',
            hovertemplate='Complexity: %{x}<br>Error: %{y:.3f}<extra></extra>'
        ))

        fig.add_trace(go.Scatter(
            x=model_complexities,
            y=test_errors,
            mode='lines+markers',
            line=dict(color='#10B981', width=3),
            name='Test Error (Variance)',
            hovertemplate='Complexity: %{x}<br>Error: %{y:.3f}<extra></extra>'
        ))

        # Find optimal complexity
        optimal_idx = np.argmin(test_errors)
        optimal_complexity = model_complexities[optimal_idx]
        optimal_error = test_errors[optimal_idx]

        fig.add_vline(
            x=optimal_complexity,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Optimal: {optimal_complexity}",
            annotation_position="top right"
        )

        # Add regions
        fig.add_vrect(
            x0=model_complexities[0],
            x1=optimal_complexity * 0.8,
            fillcolor="red",
            opacity=0.1,
            layer="below",
            line_width=0,
            annotation_text="Underfitting",
            annotation_position="top left"
        )

        fig.add_vrect(
            x0=optimal_complexity * 1.2,
            x1=model_complexities[-1],
            fillcolor="blue",
            opacity=0.1,
            layer="below",
            line_width=0,
            annotation_text="Overfitting",
            annotation_position="top right"
        )

        fig.update_layout(
            title='Bias-Variance Tradeoff',
            xaxis_title='Model Complexity',
            yaxis_title='Error',
            hovermode='x unified',
            height=400,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )

        return fig
