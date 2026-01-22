# classification_module.py
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px
import time
from joblib import dump, load


class ClassificationModule:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None

    def train_knn(self, X_train, X_test, y_train, y_test, n_neighbors=5, weights='uniform', metric='euclidean'):
        """Train K-Nearest Neighbors classifier"""
        start_time = time.time()

        # Train model
        model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        # Metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['training_time'] = time.time() - start_time

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_labels': y_test,
            'params': {'n_neighbors': n_neighbors, 'weights': weights, 'metric': metric}
        }

        self.models['knn'] = model
        self.results['knn'] = result

        return result

    def train_random_forest(self, X_train, X_test, y_train, y_test, n_estimators=100, max_depth=None,
                            min_samples_split=2):
        """Train Random Forest classifier"""
        start_time = time.time()

        # Train model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        # Metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['training_time'] = time.time() - start_time

        # Feature importance
        feature_importance = dict(zip(
            st.session_state.get('feature_names', [f'Feature_{i}' for i in range(X_train.shape[1])]),
            model.feature_importances_
        ))
        metrics['feature_importance'] = feature_importance

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_labels': y_test,
            'feature_importance': feature_importance,
            'params': {'n_estimators': n_estimators, 'max_depth': max_depth, 'min_samples_split': min_samples_split}
        }

        self.models['random_forest'] = model
        self.results['random_forest'] = result

        return result

    def train_neural_network(self, X_train, X_test, y_train, y_test, hidden_layer_sizes=(100,), activation='relu',
                             learning_rate='constant'):
        """Train Neural Network classifier"""
        start_time = time.time()

        # Train model
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            learning_rate=learning_rate,
            max_iter=500,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        # Metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['training_time'] = time.time() - start_time
        metrics['loss_curve'] = model.loss_curve_

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Store results
        result = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'true_labels': y_test,
            'params': {'hidden_layer_sizes': hidden_layer_sizes, 'activation': activation,
                       'learning_rate': learning_rate}
        }

        self.models['neural_network'] = model
        self.results['neural_network'] = result

        return result

    def _calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate classification metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

        if y_pred_proba is not None:
            # Add probability-based metrics if available
            pass

        return metrics

    def compare_models(self):
        """Compare all trained models"""
        comparison_data = []

        for model_name, result in self.results.items():
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'Accuracy': f"{result['metrics']['accuracy']:.3f}",
                'Precision': f"{result['metrics']['precision']:.3f}",
                'Recall': f"{result['metrics']['recall']:.3f}",
                'F1 Score': f"{result['metrics']['f1_score']:.3f}",
                'Training Time (s)': f"{result['metrics']['training_time']:.3f}",
                'CV Mean': f"{result['metrics']['cv_mean']:.3f}",
                'CV Std': f"{result['metrics']['cv_std']:.3f}"
            })

        # Determine best model
        if comparison_data:
            best_idx = np.argmax([float(data['Accuracy']) for data in comparison_data])
            self.best_model = comparison_data[best_idx]['Model']

        return pd.DataFrame(comparison_data)

    def create_visualizations(self, feature_names=None):
        """Create visualizations for classification results"""
        viz = {}

        # Metrics comparison bar chart
        models = list(self.results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']

        fig_metrics = go.Figure()

        for metric in metrics:
            values = [self.results[model]['metrics'][metric] for model in models]
            fig_metrics.add_trace(go.Bar(
                name=metric.title(),
                x=[model.replace('_', ' ').title() for model in models],
                y=values,
                text=[f'{v:.3f}' for v in values],
                textposition='auto'
            ))

        fig_metrics.update_layout(
            title='Model Performance Comparison',
            barmode='group',
            yaxis_title='Score',
            yaxis_range=[0, 1]
        )
        viz['metrics_comparison'] = fig_metrics

        # Confusion matrices
        for model_name, result in self.results.items():
            cm = result['metrics']['confusion_matrix']
            labels = sorted(set(result['true_labels']))

            fig_cm = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=labels,
                y=labels,
                title=f'{model_name.replace("_", " ").title()} - Confusion Matrix',
                text_auto=True,
                color_continuous_scale='Blues'
            )

            viz[f'confusion_matrix_{model_name}'] = fig_cm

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
                title='Top 10 Feature Importance (Random Forest)',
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
        """Generate educational insights from results"""
        insights = []

        if not self.results:
            return insights

        # Compare model performances
        if len(self.results) > 1:
            best_model = self.best_model
            worst_model = min(self.results.items(),
                              key=lambda x: x[1]['metrics']['accuracy'])[0].replace('_', ' ').title()

            insights.append({
                'type': 'comparison',
                'title': '🏆 Model Performance Comparison',
                'content': f'**{best_model}** performed best with highest accuracy. '
                           f'Consider using it for your wine quality predictions.'
            })

        # Feature importance insights
        if 'random_forest' in self.results:
            fi = self.results['random_forest']['feature_importance']
            top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]

            feature_descriptions = {
                'alcohol': 'Higher alcohol content generally indicates better quality wine',
                'volatile acidity': 'Lower volatile acidity is better (reduces vinegar smell)',
                'sulphates': 'Moderate sulphates act as preservatives',
                'citric acid': 'Adds freshness but too much makes wine sour',
                'density': 'Related to sugar and alcohol content'
            }

            feature_text = []
            for feature, importance in top_features:
                desc = feature_descriptions.get(feature, 'Important chemical property')
                feature_text.append(f'• **{feature}** ({importance:.2%}): {desc}')

            insights.append({
                'type': 'features',
                'title': '🔬 Key Quality Predictors',
                'content': 'The most important features for predicting wine quality are:\n' +
                           '\n'.join(feature_text)
            })

        # Model-specific insights
        for model_name, result in self.results.items():
            model_display = model_name.replace('_', ' ').title()
            accuracy = result['metrics']['accuracy']

            if model_name == 'knn':
                k = result['params'].get('n_neighbors', 5)
                insights.append({
                    'type': 'model_tip',
                    'title': f'🎯 {model_display} Tip',
                    'content': f'With k={k}, your model looks at {k} similar wines for each prediction. '
                               f'Try increasing k for smoother decisions or decreasing k for more local patterns.'
                })
            elif model_name == 'random_forest':
                n_trees = result['params'].get('n_estimators', 100)
                insights.append({
                    'type': 'model_tip',
                    'title': f'🌲 {model_display} Tip',
                    'content': f'Your forest has {n_trees} trees voting on each prediction. '
                               f'More trees reduce variance but increase computation time.'
                })
            elif model_name == 'neural_network':
                layers = result['params'].get('hidden_layer_sizes', (100,))
                insights.append({
                    'type': 'model_tip',
                    'title': f'🧠 {model_display} Tip',
                    'content': f'Your network has {len(layers)} hidden layer(s) with {layers} neurons. '
                               f'Complex networks can learn intricate patterns but need more data.'
                })

        return insights