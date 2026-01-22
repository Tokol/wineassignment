# regression_module.py
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import plotly.graph_objects as go
import plotly.express as px
import time
from joblib import dump, load


class RegressionModule:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None

    def train_linear_regression(self, X_train, X_test, y_train, y_test, fit_intercept=True, normalize=False):
        """Train Linear Regression model"""
        start_time = time.time()

        # Train model
        model = LinearRegression(fit_intercept=fit_intercept)
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        metrics = self._calculate_regression_metrics(y_test, y_pred)
        metrics['training_time'] = time.time() - start_time

        # Coefficients
        coefficients = dict(zip(
            st.session_state.get('feature_names', [f'Feature_{i}' for i in range(X_train.shape[1])]),
            model.coef_
        ))
        metrics['coefficients'] = coefficients
        metrics['intercept'] = model.intercept_

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_values': y_test,
            'coefficients': coefficients,
            'params': {'fit_intercept': fit_intercept, 'normalize': normalize}
        }

        self.models['linear_regression'] = model
        self.results['linear_regression'] = result

        return result

    def train_random_forest_regressor(self, X_train, X_test, y_train, y_test, n_estimators=100, max_depth=None,
                                      min_samples_split=2):
        """Train Random Forest regressor"""
        start_time = time.time()

        # Train model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        metrics = self._calculate_regression_metrics(y_test, y_pred)
        metrics['training_time'] = time.time() - start_time

        # Feature importance
        feature_importance = dict(zip(
            st.session_state.get('feature_names', [f'Feature_{i}' for i in range(X_train.shape[1])]),
            model.feature_importances_
        ))
        metrics['feature_importance'] = feature_importance

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_values': y_test,
            'feature_importance': feature_importance,
            'params': {'n_estimators': n_estimators, 'max_depth': max_depth, 'min_samples_split': min_samples_split}
        }

        self.models['random_forest'] = model
        self.results['random_forest'] = result

        return result

    def train_neural_network_regressor(self, X_train, X_test, y_train, y_test, hidden_layer_sizes=(100,),
                                       activation='relu', learning_rate='constant'):
        """Train Neural Network regressor"""
        start_time = time.time()

        # Train model
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            learning_rate=learning_rate,
            max_iter=500,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        metrics = self._calculate_regression_metrics(y_test, y_pred)
        metrics['training_time'] = time.time() - start_time
        metrics['loss_curve'] = model.loss_curve_

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_values': y_test,
            'params': {'hidden_layer_sizes': hidden_layer_sizes, 'activation': activation,
                       'learning_rate': learning_rate}
        }

        self.models['neural_network'] = model
        self.results['neural_network'] = result

        return result

    def _calculate_regression_metrics(self, y_true, y_pred):
        """Calculate regression metrics"""
        metrics = {
            'r2_score': r2_score(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'residuals': y_true - y_pred
        }
        return metrics

    def compare_models(self):
        """Compare all trained regression models"""
        comparison_data = []

        for model_name, result in self.results.items():
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'R² Score': f"{result['metrics']['r2_score']:.3f}",
                'RMSE': f"{result['metrics']['rmse']:.3f}",
                'MAE': f"{result['metrics']['mae']:.3f}",
                'Training Time (s)': f"{result['metrics']['training_time']:.3f}",
                'CV R² Mean': f"{result['metrics']['cv_mean']:.3f}",
                'CV R² Std': f"{result['metrics']['cv_std']:.3f}"
            })

        # Determine best model
        if comparison_data:
            best_idx = np.argmax([float(data['R² Score']) for data in comparison_data])
            self.best_model = comparison_data[best_idx]['Model']

        return pd.DataFrame(comparison_data)

    def create_visualizations(self, feature_names=None):
        """Create visualizations for regression results"""
        viz = {}

        # Metrics comparison bar chart
        models = list(self.results.keys())

        fig_r2 = go.Figure()
        r2_values = [self.results[model]['metrics']['r2_score'] for model in models]
        fig_r2.add_trace(go.Bar(
            x=[model.replace('_', ' ').title() for model in models],
            y=r2_values,
            text=[f'{v:.3f}' for v in r2_values],
            textposition='auto',
            marker_color='#10B981'
        ))

        fig_r2.update_layout(
            title='R² Score Comparison',
            yaxis_title='R² Score',
            yaxis_range=[0, 1]
        )
        viz['r2_comparison'] = fig_r2

        # Prediction vs Actual plots
        for model_name, result in self.results.items():
            y_true = result['true_values']
            y_pred = result['predictions']

            fig_pred = px.scatter(
                x=y_true,
                y=y_pred,
                labels={'x': 'Actual Alcohol (%)', 'y': 'Predicted Alcohol (%)'},
                title=f'{model_name.replace("_", " ").title()} - Predictions vs Actual',
                trendline='ols'
            )

            # Add perfect prediction line
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            fig_pred.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                line=dict(dash='dash', color='red'),
                name='Perfect Prediction'
            ))

            viz[f'predictions_{model_name}'] = fig_pred

        # Residual plots
        for model_name, result in self.results.items():
            residuals = result['metrics']['residuals']
            y_pred = result['predictions']

            fig_res = px.scatter(
                x=y_pred,
                y=residuals,
                labels={'x': 'Predicted Alcohol (%)', 'y': 'Residuals'},
                title=f'{model_name.replace("_", " ").title()} - Residual Plot',
                trendline='ols'
            )

            # Add zero line
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")

            viz[f'residuals_{model_name}'] = fig_res

        # Feature importance (for Random Forest)
        if 'random_forest' in self.results:
            feature_importance = self.results['random_forest']['feature_importance']
            features = list(feature_importance.keys())
            importance = list(feature_importance.values())

            # Sort by importance
            sorted_idx = np.argsort(importance)[::-1]
            features = [features[i] for i in sorted_idx[:10]]  # Top 10
            importance = [importance[i] for i in sorted_idx[:10]]

            fig_fi = px.bar(
                x=importance,
                y=features,
                orientation='h',
                title='Top 10 Feature Importance for Alcohol Prediction',
                labels={'x': 'Importance', 'y': 'Feature'},
                color=importance,
                color_continuous_scale='Viridis'
            )

            viz['feature_importance'] = fig_fi

        # Learning curves
        for model_name, result in self.results.items():
            if model_name == 'neural_network' and 'loss_curve' in result['metrics']:
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(
                    x=list(range(len(result['metrics']['loss_curve']))),
                    y=result['metrics']['loss_curve'],
                    mode='lines',
                    name='Training Loss'
                ))

                fig_loss.update_layout(
                    title='Neural Network Learning Curve',
                    xaxis_title='Iteration',
                    yaxis_title='Loss'
                )

                viz['learning_curve'] = fig_loss

        return viz

    def get_educational_insights(self):
        """Generate educational insights from regression results"""
        insights = []

        if not self.results:
            return insights

        # R² interpretation
        if 'linear_regression' in self.results:
            r2 = self.results['linear_regression']['metrics']['r2_score']
            interpretation = ""

            if r2 > 0.8:
                interpretation = "Excellent! The model explains most of the variance in alcohol content."
            elif r2 > 0.6:
                interpretation = "Good. The model captures the main patterns in the data."
            elif r2 > 0.4:
                interpretation = "Moderate. The model explains some patterns but could be improved."
            else:
                interpretation = "Low. Consider trying different features or models."

            insights.append({
                'type': 'r2_interpretation',
                'title': '📊 R² Score Interpretation',
                'content': f'Your model has an R² score of {r2:.3f}. {interpretation}'
            })

        # Feature insights
        if 'random_forest' in self.results:
            fi = self.results['random_forest']['feature_importance']
            top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]

            feature_descriptions = {
                'density': 'Density is strongly related to alcohol content (higher alcohol = lower density)',
                'residual sugar': 'Sugar content affects density and fermentation potential',
                'pH': 'Acidity level influences fermentation and alcohol production'
            }

            feature_text = []
            for feature, importance in top_features:
                desc = feature_descriptions.get(feature, 'Important chemical property')
                feature_text.append(f'• **{feature}** ({importance:.2%}): {desc}')

            insights.append({
                'type': 'features',
                'title': '🔬 Key Alcohol Predictors',
                'content': 'The most important features for predicting alcohol content are:\n' +
                           '\n'.join(feature_text)
            })

        # Model comparison insights
        if len(self.results) > 1:
            best_model = self.best_model
            worst_model = min(self.results.items(),
                              key=lambda x: x[1]['metrics']['r2_score'])[0].replace('_', ' ').title()

            r2_diff = (float(self.results[best_model.lower().replace(' ', '_')]['metrics']['r2_score']) -
                       float(self.results[worst_model.lower().replace(' ', '_')]['metrics']['r2_score']))

            insights.append({
                'type': 'comparison',
                'title': '🏆 Best Performing Model',
                'content': f'**{best_model}** performs best for alcohol prediction with R²={self.results[best_model.lower().replace(" ", "_")]["metrics"]["r2_score"]:.3f}. '
                           f'It explains {r2_diff:.1%} more variance than {worst_model}.'
            })

        # Residual analysis insights
        for model_name, result in self.results.items():
            residuals = result['metrics']['residuals']

            # Check for patterns in residuals
            if abs(residuals.mean()) > 0.5:
                insights.append({
                    'type': 'residual_analysis',
                    'title': f'⚠️ {model_name.replace("_", " ").title()} Bias',
                    'content': f'Your model shows systematic bias (mean residual = {residuals.mean():.3f}). '
                               f'It consistently over or under predicts alcohol content.'
                })

            # Check for heteroscedasticity
            if abs(residuals.std()) > 1.0:
                insights.append({
                    'type': 'residual_analysis',
                    'title': f'📈 {model_name.replace("_", " ").title()} Variance',
                    'content': f'Residual variance is high (std = {residuals.std():.3f}). '
                               f'Prediction accuracy varies across different alcohol levels.'
                })

        return insights