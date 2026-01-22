# config.py
import streamlit as st

# App Configuration
APP_NAME = "🍷 Wine Quality ML Explorer"
APP_ICON = "🍷"
PAGE_TITLE = "Wine Quality ML Explorer"
PAGE_ICON = "🍷"

# Data Configuration
SAMPLE_DATA_PATH = "assets/sample_wine_data.csv"
TARGET_COLUMN = "quality"
ALCOHOL_COLUMN = "alcohol"
FEATURE_COLUMNS = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol"
]

# Classification Configuration
CLASSIFICATION_MODELS = ["K-Nearest Neighbors", "Random Forest", "Neural Network"]
CLASS_GROUPING_THRESHOLDS = {"Low": [0, 4], "Medium": [5, 6], "High": [7, 10]}

# Regression Configuration
REGRESSION_MODELS = ["Linear Regression", "Random Forest", "Neural Network"]

# Hyperparameter Ranges
HYPERPARAM_RANGES = {
    "K-Nearest Neighbors": {
        "n_neighbors": (1, 50, 5),
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    },
    "Random Forest": {
        "n_estimators": (10, 200, 50),
        "max_depth": (2, 20, 10),
        "min_samples_split": (2, 20, 2)
    },
    "Neural Network": {
        "hidden_layer_sizes": [(64,), (128, 64), (256, 128, 64)],
        "activation": ["relu", "tanh"],
        "learning_rate": ["constant", "adaptive"]
    },
    "Linear Regression": {
        "fit_intercept": [True, False],
        "normalize": [True, False]
    }
}

# Color Scheme
COLORS = {
    "classification": "#3B82F6",  # Blue
    "regression": "#10B981",      # Green
    "data": "#6B7280",            # Gray
    "success": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444"
}

# Educational Content
EDUCATIONAL_TIPS = {
    "knn": {
        "title": "K-Nearest Neighbors",
        "description": "KNN is like asking your neighbors for advice. Small k listens to few close friends, large k asks the whole neighborhood.",
        "analogy": "Imagine classifying a new wine by asking k similar wines in your cellar for their quality scores."
    },
    "random_forest": {
        "title": "Random Forest",
        "description": "An ensemble of decision trees that vote on the final prediction. More trees = more stable predictions.",
        "analogy": "Like a wine tasting panel where each expert (tree) votes, and the majority decides the quality."
    },
    "neural_network": {
        "title": "Neural Network",
        "description": "Inspired by the human brain, learns complex patterns through interconnected layers of neurons.",
        "analogy": "Like a sommelier's brain that learns from thousands of wines to develop an intuition for quality."
    }
}