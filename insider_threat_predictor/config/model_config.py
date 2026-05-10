from __future__ import annotations

import os
from typing import Dict, List, Optional

# Default model configuration
DEFAULT_MODEL_CONFIG = {
    # Core anomaly detection models
    'isolation_forest': {
        'enabled': True,
        'contamination': 0.05,
        'n_estimators': 100,
        'random_state': 42,
        'weight': 1.0,
    },
    'one_class_svm': {
        'enabled': True,
        'nu': 0.05,
        'kernel': 'rbf',
        'gamma': 'scale',
        'weight': 1.0,
    },
    'local_outlier_factor': {
        'enabled': True,
        'n_neighbors': 20,
        'contamination': 0.05,
        'novelty': True,
        'weight': 1.0,
    },
    'elliptic_envelope': {
        'enabled': True,
        'contamination': 0.05,
        'random_state': 42,
        'weight': 1.0,
    },
    
    # Basic unsupervised models adapted for anomaly detection
    'kmeans': {
        'enabled': True,
        'n_clusters': 8,
        'random_state': 42,
        'n_init': 'auto',
        'weight': 0.8,  # Slightly lower weight for clustering-based approach
    },
    'dbscan': {
        'enabled': True,
        'eps': 0.5,
        'min_samples': 5,
        'weight': 0.8,  # Slightly lower weight for density-based approach
    },
    'pca': {
        'enabled': True,
        'n_components': 2,
        'random_state': 42,
        'weight': 0.7,  # Lower weight for reconstruction error approach
    },
}

# Ensemble configuration
ENSEMBLE_CONFIG = {
    'anomaly_threshold': 0.7,
    'enable_weighted_ensemble': False,
    'model_weights': None,  # Will be computed from model configs if None
    'ensemble_methods': ['average', 'majority_vote', 'weighted'],
    'primary_ensemble': 'average',
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'enable_evaluation': True,
    'evaluation_window_size': 10,
    'stability_window_size': 10,
    'compute_detection_rates': True,
    'track_user_history': True,
}

# Explanation configuration
EXPLANATION_CONFIG = {
    'enable_explanations': True,
    'feature_thresholds': {
        'access_frequency': {'high': 50, 'medium': 20, 'low': 5},
        'resource_diversity': {'high': 15, 'medium': 8, 'low': 3},
        'resource_entropy': {'high': 2.5, 'medium': 1.5, 'low': 0.8},
        'privilege_drift_index': {'high': 1.5, 'medium': 0.5, 'low': 0.1},
    },
    'generate_reports': True,
    'include_historical_context': True,
}

# Integration configuration
INTEGRATION_CONFIG = {
    'enable_multi_model': True,
    'backward_compatibility': True,
    'fallback_to_legacy': True,
    'training_min_samples': 5,
    'retrain_on_failure': False,
}


def get_enabled_models() -> List[str]:
    """Get list of enabled model names."""
    enabled = []
    for model_name, config in DEFAULT_MODEL_CONFIG.items():
        if config.get('enabled', True):
            enabled.append(model_name)
    return enabled


def get_model_weights() -> Dict[str, float]:
    """Get model weights for weighted ensemble."""
    weights = {}
    for model_name, config in DEFAULT_MODEL_CONFIG.items():
        if config.get('enabled', True):
            weights[model_name] = config.get('weight', 1.0)
    return weights


def get_model_config(model_name: str) -> Dict:
    """Get configuration for a specific model."""
    return DEFAULT_MODEL_CONFIG.get(model_name, {})


def update_model_config(model_name: str, config_updates: Dict) -> None:
    """Update configuration for a specific model."""
    if model_name in DEFAULT_MODEL_CONFIG:
        DEFAULT_MODEL_CONFIG[model_name].update(config_updates)
    else:
        DEFAULT_MODEL_CONFIG[model_name] = config_updates


def enable_model(model_name: str) -> None:
    """Enable a specific model."""
    if model_name in DEFAULT_MODEL_CONFIG:
        DEFAULT_MODEL_CONFIG[model_name]['enabled'] = True


def disable_model(model_name: str) -> None:
    """Disable a specific model."""
    if model_name in DEFAULT_MODEL_CONFIG:
        DEFAULT_MODEL_CONFIG[model_name]['enabled'] = False


def set_model_weight(model_name: str, weight: float) -> None:
    """Set weight for a specific model."""
    if model_name in DEFAULT_MODEL_CONFIG:
        DEFAULT_MODEL_CONFIG[model_name]['weight'] = weight


# Environment-based configuration overrides
def load_config_from_env() -> None:
    """Load configuration overrides from environment variables."""
    # Model enable/disable overrides
    for model_name in DEFAULT_MODEL_CONFIG.keys():
        env_var = f"INSIDER_MODEL_{model_name.upper()}_ENABLED"
        if env_var in os.environ:
            DEFAULT_MODEL_CONFIG[model_name]['enabled'] = os.environ[env_var].lower() in ('true', '1', 'yes')
    
    # Ensemble configuration overrides
    if 'INSIDER_ANOMALY_THRESHOLD' in os.environ:
        try:
            ENSEMBLE_CONFIG['anomaly_threshold'] = float(os.environ['INSIDER_ANOMALY_THRESHOLD'])
        except ValueError:
            pass
    
    if 'INSIDER_ENABLE_WEIGHTED_ENSEMBLE' in os.environ:
        ENSEMBLE_CONFIG['enable_weighted_ensemble'] = os.environ['INSIDER_ENABLE_WEIGHTED_ENSEMBLE'].lower() in ('true', '1', 'yes')
    
    # Integration configuration overrides
    if 'INSIDER_ENABLE_MULTI_MODEL' in os.environ:
        INTEGRATION_CONFIG['enable_multi_model'] = os.environ['INSIDER_ENABLE_MULTI_MODEL'].lower() in ('true', '1', 'yes')
    
    if 'INSIDER_BACKWARD_COMPATIBILITY' in os.environ:
        INTEGRATION_CONFIG['backward_compatibility'] = os.environ['INSIDER_BACKWARD_COMPATIBILITY'].lower() in ('true', '1', 'yes')


# Load environment overrides on import
load_config_from_env()


def get_full_config() -> Dict:
    """Get complete configuration dictionary."""
    return {
        'models': DEFAULT_MODEL_CONFIG,
        'ensemble': ENSEMBLE_CONFIG,
        'evaluation': EVALUATION_CONFIG,
        'explanation': EXPLANATION_CONFIG,
        'integration': INTEGRATION_CONFIG,
    }


def validate_config() -> List[str]:
    """
    Validate configuration and return list of warnings/errors.
    
    Returns:
        List of validation warnings
    """
    warnings = []
    
    # Check if any models are enabled
    enabled_models = get_enabled_models()
    if not enabled_models:
        warnings.append("No models are enabled. At least one model should be enabled.")
    
    # Check anomaly threshold
    threshold = ENSEMBLE_CONFIG['anomaly_threshold']
    if not 0 <= threshold <= 1:
        warnings.append(f"Anomaly threshold {threshold} should be between 0 and 1.")
    
    # Check model weights
    weights = get_model_weights()
    if weights and any(w <= 0 for w in weights.values()):
        warnings.append("Model weights should be positive.")
    
    # Check feature thresholds
    thresholds = EXPLANATION_CONFIG['feature_thresholds']
    for feature, levels in thresholds.items():
        for level, value in levels.items():
            if value < 0:
                warnings.append(f"Feature threshold for {feature} {level} should be non-negative.")
    
    return warnings


def print_config_summary() -> None:
    """Print a summary of the current configuration."""
    print("=== Multi-Model Insider Threat Detection Configuration ===")
    print(f"Enabled models: {', '.join(get_enabled_models())}")
    print(f"Anomaly threshold: {ENSEMBLE_CONFIG['anomaly_threshold']}")
    print(f"Multi-model enabled: {INTEGRATION_CONFIG['enable_multi_model']}")
    print(f"Explanations enabled: {EXPLANATION_CONFIG['enable_explanations']}")
    print(f"Evaluation enabled: {EVALUATION_CONFIG['enable_evaluation']}")
    
    if ENSEMBLE_CONFIG['enable_weighted_ensemble']:
        weights = get_model_weights()
        print("Model weights:")
        for model, weight in weights.items():
            print(f"  {model}: {weight}")
    
    # Validate and show warnings
    warnings = validate_config()
    if warnings:
        print("\nConfiguration warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("\nConfiguration is valid.")
