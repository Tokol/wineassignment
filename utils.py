# utils.py
import pandas as pd
import numpy as np
import streamlit as st
import time
from io import BytesIO
import base64


class Utils:
    @staticmethod
    def display_educational_tip(tip_type, content=None):
        """Display educational tips in expandable sections"""
        tips = {
            "knn": {
                "title": "🎯 K-Nearest Neighbors Learning Tip",
                "content": """
                **How KNN works:**
                1. For a new wine, find k most similar wines in your dataset
                2. Ask those k neighbors for their quality scores
                3. Majority vote decides the prediction

                **What happens when you change k:**
                • **Small k (e.g., 3):** Sensitive to noise, flexible boundaries
                • **Large k (e.g., 50):** Smooth boundaries, may miss local patterns

                **Try this:** Change k from 5 to 50 and watch the decision boundary smooth out!
                """
            },
            "random_forest": {
                "title": "🌲 Random Forest Learning Tip",
                "content": """
                **The Wisdom of Crowds:**
                • Each tree is trained on random subsets of data/features
                • Trees vote independently
                • Majority vote wins → More stable than single tree

                **Key parameters:**
                • **n_estimators:** More trees = more stable but slower
                • **max_depth:** Deeper trees = more complex but risk overfitting

                **Feature Importance Bonus:** Random Forest tells you which features matter most!
                """
            },
            "neural_network": {
                "title": "🧠 Neural Network Learning Tip",
                "content": """
                **Learning Like a Brain:**
                • Multiple layers learn hierarchical features
                • Early layers: Simple patterns (acidity, sweetness)
                • Later layers: Complex combinations (balance, finish)

                **Watch out for:**
                • **Overfitting:** Model memorizes training data
                • **Vanishing gradients:** Deep networks stop learning

                **Tip:** Neural networks need lots of data. Try them with 1000+ samples!
                """
            },
            "overfitting": {
                "title": "⚠️ Overfitting Alert",
                "content": """
                **Signs of Overfitting:**
                • Training accuracy: 95%
                • Test accuracy: 65%
                • Gap > 20% = Overfitting!

                **Fixes:**
                1. Get more training data
                2. Simplify model (reduce depth/neurons)
                3. Add regularization
                4. Use dropout (for neural networks)

                **Wine analogy:** Memorizing specific bottles vs learning general quality patterns
                """
            },
            "feature_importance": {
                "title": "🔬 Understanding Feature Importance",
                "content": """
                **What it tells you:**
                • Which chemical properties most affect wine quality
                • What winemakers should focus on

                **Top features for wine quality:**
                1. **Alcohol:** Higher usually = better (to a point!)
                2. **Volatile acidity:** Lower = better (vinegar smell bad)
                3. **Sulphates:** Preservative effect, needs balance

                **Actionable insight:** Improve these to improve quality!
                """
            }
        }

        if tip_type in tips:
            tip = tips[tip_type]
            if content:
                tip["content"] = content

            with st.expander(tip["title"], expanded=False):
                st.markdown(tip["content"])

    @staticmethod
    def create_download_button(data, filename, button_text="📥 Download"):
        """Create download button for various data types"""

        if isinstance(data, pd.DataFrame):
            csv = data.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{button_text}</a>'

        elif isinstance(data, dict):
            # Convert dict to JSON string
            import json
            json_str = json.dumps(data, indent=2)
            b64 = base64.b64encode(json_str.encode()).decode()
            href = f'<a href="data:application/json;base64,{b64}" download="{filename}">{button_text}</a>'

        elif isinstance(data, str):
            b64 = base64.b64encode(data.encode()).decode()
            href = f'<a href="data:text/plain;base64,{b64}" download="{filename}">{button_text}</a>'

        else:
            return None

        return href

    @staticmethod
    def simulate_hyperparameter_search(model_type, param_name, param_range):
        """Simulate hyperparameter search for educational purposes"""
        # This is a simplified simulation for demonstration
        # In real app, you'd do actual cross-validation

        np.random.seed(42)

        if model_type == "knn" and param_name == "n_neighbors":
            # Simulate KNN accuracy curve
            base = 0.75
            scores = []
            for k in param_range:
                if k < 5:
                    score = base - 0.1 * (5 - k)  # Too small k = overfitting
                elif k > 30:
                    score = base - 0.05 * (k - 30)  # Too large k = underfitting
                else:
                    score = base + 0.05 * np.sin(k / 5)  # Optimal range
                scores.append(score + np.random.normal(0, 0.02))

        elif model_type == "random_forest" and param_name == "n_estimators":
            # Simulate RF learning curve
            scores = []
            for n in param_range:
                score = 0.78 + 0.1 * (1 - np.exp(-n / 50))  # Diminishing returns
                scores.append(score + np.random.normal(0, 0.01))

        else:
            # Generic simulation
            scores = [0.7 + 0.1 * np.sin(i / 5) + np.random.normal(0, 0.02)
                      for i in range(len(param_range))]

        return np.clip(scores, 0, 1)

    @staticmethod
    def create_progress_tracker(steps):
        """Create a progress tracker for multi-step processes"""

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, (step_name, step_func) in enumerate(steps):
            status_text.text(f"Step {i + 1}/{len(steps)}: {step_name}")
            result = step_func()
            progress_bar.progress((i + 1) / len(steps))
            time.sleep(0.5)  # For visual effect

        status_text.text("✅ Complete!")
        return result

    @staticmethod
    def format_metric(value, metric_type):
        """Format metric values with appropriate styling"""

        if metric_type in ["accuracy", "precision", "recall", "f1_score", "r2_score"]:
            color = "green" if value > 0.8 else "orange" if value > 0.6 else "red"
            return f'<span style="color:{color}; font-weight:bold">{value:.3f}</span>'

        elif metric_type in ["rmse", "mae", "mse"]:
            color = "red" if value > 1.0 else "orange" if value > 0.5 else "green"
            return f'<span style="color:{color}; font-weight:bold">{value:.3f}</span>'

        else:
            return f'{value:.3f}'

    @staticmethod
    def create_model_card(model_name, metrics, params):
        """Create a styled model card"""

        card_html = f"""
        <div style="
            border: 1px solid #e0e0e0;
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        ">
            <h4 style="margin-top: 0; color: #333;">{model_name}</h4>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
        """

        # Add metrics
        for metric_name, metric_value in metrics.items():
            if metric_name != "confusion_matrix" and metric_name != "residuals":
                formatted_value = Utils.format_metric(metric_value, metric_name)
                card_html += f"""
                <div>
                    <small style="color: #666;">{metric_name.replace('_', ' ').title()}</small>
                    <div style="font-weight: bold; font-size: 1.1em;">{formatted_value}</div>
                </div>
                """

        card_html += "</div>"

        # Add parameters if provided
        if params:
            card_html += "<hr style='margin: 10px 0;'>"
            card_html += "<small style='color: #666;'>Parameters:</small><br>"
            for param_name, param_value in params.items():
                card_html += f"<small><b>{param_name}:</b> {param_value}</small><br>"

        card_html += "</div>"

        return card_html

    @staticmethod
    def check_assignment_requirements(results_dict):
        """Check if assignment requirements are met"""

        requirements = {
            "classification": {
                "models_trained": 3,
                "metrics": ["accuracy", "precision", "recall", "f1_score"],
                "visualizations": ["confusion_matrix"],
                "hyperparameter_tuning": True
            },
            "regression": {
                "models_trained": 3,
                "metrics": ["r2_score", "rmse"],
                "visualizations": ["residual_plot", "prediction_plot"],
                "hyperparameter_tuning": True
            }
        }

        checklist = []

        # Check classification
        if "classification" in results_dict:
            cls_results = results_dict["classification"]
            cls_models = len(cls_results.get("trained_models", []))

            checklist.append({
                "task": "Classification Models",
                "required": requirements["classification"]["models_trained"],
                "actual": cls_models,
                "status": cls_models >= requirements["classification"]["models_trained"]
            })

        # Check regression
        if "regression" in results_dict:
            reg_results = results_dict["regression"]
            reg_models = len(reg_results.get("trained_models", []))

            checklist.append({
                "task": "Regression Models",
                "required": requirements["regression"]["models_trained"],
                "actual": reg_models,
                "status": reg_models >= requirements["regression"]["models_trained"]
            })

        return checklist