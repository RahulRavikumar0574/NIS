# Multi-Model Insider Threat Detection System

## Overview

This system upgrades the existing Isolation Forest-based insider threat detection into a comprehensive **multi-model unsupervised anomaly detection system** with proper evaluation, ensemble methods, and detailed explanations.

## Architecture

### Core Components

1. **ModelManager** (`models/model_manager.py`)
   - Manages multiple anomaly detection models
   - Handles training, scoring, and normalization
   - Implements ensemble methods (average, majority vote, weighted)

2. **EnhancedRiskEngine** (`models/enhanced_risk_engine.py`)
   - Backward-compatible replacement for original RiskEngine
   - Combines legacy Isolation Forest with multi-model ensemble
   - Provides enhanced scoring and recommendations

3. **EvaluationEngine** (`models/evaluation_metrics.py`)
   - Comprehensive evaluation metrics
   - Tracks score variance, stability, detection rates
   - Model performance analysis

4. **MasqueradingExplanationEngine** (`models/masquerading_explanation.py`)
   - Detailed anomaly explanations
   - Identifies masquerading attacks and privilege abuse
   - Generates actionable security recommendations

## Supported Models

### Core Anomaly Detection Models
- **Isolation Forest** (existing, preserved)
- **One-Class SVM**
- **Local Outlier Factor (LOF)**
- **Elliptic Envelope**

### Basic Unsupervised Models (Adapted for Anomaly Detection)
- **K-Means** (distance from centroid as anomaly score)
- **DBSCAN** (label -1 = anomaly)
- **PCA** (reconstruction error as anomaly score)

## Key Features

### 1. Multi-Model Ensemble
- **Average Ensemble**: Mean of all model scores
- **Majority Voting**: Binary decision based on model consensus
- **Weighted Ensemble**: Custom weights per model

### 2. Score Normalization
- All scores normalized to [0, 1] range
- 0 = normal, 1 = highly anomalous
- Handles different score outputs (decision_function, distance, reconstruction error)

### 3. Evaluation Metrics
- **Score Variance**: Variance across models for same event
- **Stability**: Score changes over time per user
- **Detection Rate**: % of malicious events detected
- **False Positive Rate**: % of benign events flagged
- **Model Agreement**: Consensus rate between models

### 4. Anomaly Explanations
- **Anomaly Classification**: Masquerading, privilege abuse, data exfiltration, unusual behavior
- **Severity Assessment**: Low, medium, high, critical
- **Contributing Factors**: Feature-level analysis
- **Recommended Actions**: Security-specific recommendations

### 5. Dashboard Integration
- **Multi-Model Dashboard**: Enhanced Streamlit dashboard with model comparison
- **Real-time Visualization**: Model score trends and comparisons
- **Performance Metrics**: Live evaluation metrics display

## Installation

### Dependencies
```bash
pip install numpy pandas scikit-learn streamlit watchdog plotly cryptography
```

### Configuration
The system supports configuration through:
- Environment variables
- Configuration files (`config/model_config.py`)
- Runtime parameters

## Usage

### Basic Usage (Backward Compatible)

```python
from insider_threat_predictor.models import BackwardCompatibleRiskEngine

# Initialize (same interface as original RiskEngine)
engine = BackwardCompatibleRiskEngine(
    contamination=0.05,
    risk_threshold=0.7
)

# Train with baseline data
engine.fit(baseline_features)

# Score (returns original RiskScore for compatibility)
risk_score = engine.score(features)

# Access enhanced features when needed
enhanced_score = engine.get_enhanced_score(features)
```

### Advanced Multi-Model Usage

```python
from insider_threat_predictor.models import EnhancedRiskEngine

# Initialize with multi-model capabilities
engine = EnhancedRiskEngine(
    contamination=0.05,
    risk_threshold=0.7,
    enable_multi_model=True,
    enable_explanations=True,
    model_weights={'isolation_forest': 1.0, 'one_class_svm': 0.8}
)

# Train
engine.fit(baseline_features)

# Score with full analysis
enhanced_score = engine.score(features)

# Access detailed results
print(f"Combined risk: {enhanced_score.combined_risk:.3f}")
print(f"Anomaly type: {enhanced_score.explanation.anomaly_type}")
print(f"Recommendation: {enhanced_score.recommendation}")
```

### Direct ModelManager Usage

```python
from insider_threat_predictor.models import ModelManager

# Initialize with specific models
manager = ModelManager(
    enable_models=['isolation_forest', 'one_class_svm', 'lof'],
    model_weights={'isolation_forest': 1.0, 'one_class_svm': 0.8, 'lof': 0.9}
)

# Train
manager.fit(baseline_features)

# Score
ensemble_result = manager.score(features)

# Access individual model results
for model_name, score in ensemble_result.individual_scores.items():
    print(f"{model_name}: {score.normalized_score:.3f}")
```

## Dashboard

### Multi-Model Dashboard
```bash
streamlit run insider_threat_predictor/dashboard/multi_model_dashboard.py
```

Features:
- Real-time multi-model scoring
- Model performance comparison
- Ensemble visualization
- Evaluation metrics
- Model configuration

### Original Dashboard (Preserved)
```bash
streamlit run insider_threat_predictor/dashboard/app.py
```

## Configuration

### Model Configuration
```python
from insider_threat_predictor.config.model_config import (
    enable_model, disable_model, set_model_weight
)

# Enable/disable models
enable_model('isolation_forest')
disable_model('dbscan')

# Set model weights
set_model_weight('isolation_forest', 1.0)
set_model_weight('one_class_svm', 0.8)
```

### Environment Variables
```bash
# Enable/disable models
export INSIDER_MODEL_ISOLATION_FOREST_ENABLED=true
export INSIDER_MODEL_DBSCAN_ENABLED=false

# Configuration
export INSIDER_ANOMALY_THRESHOLD=0.7
export INSIDER_ENABLE_MULTI_MODEL=true
export INSIDER_BACKWARD_COMPATIBILITY=true
```

## Evaluation and Testing

### Demo Script
```bash
python insider_threat_predictor/examples/multi_model_demo.py
```

The demo demonstrates:
- Multi-model training and scoring
- Ensemble methods
- Evaluation metrics
- Anomaly explanations
- Backward compatibility

### Performance Evaluation
```python
from insider_threat_predictor.models import EvaluationEngine

# Initialize evaluation engine
eval_engine = EvaluationEngine()

# Add results for evaluation
eval_engine.add_result(ensemble_result, is_malicious=True)

# Compute comprehensive metrics
metrics = eval_engine.compute_comprehensive_metrics()

print(f"Detection rate: {metrics.detection_rate:.3f}")
print(f"False positive rate: {metrics.false_positive_rate:.3f}")
print(f"Model agreement: {metrics.model_agreement:.3f}")
```

## Integration Guide

### For Existing Code
The system maintains **100% backward compatibility**. Existing code using `RiskEngine` will continue to work without modifications:

```python
# This continues to work exactly as before
from insider_threat_predictor.models import RiskEngine
engine = RiskEngine()
engine.fit(baseline_features)
risk_score = engine.score(features)
```

### For Enhanced Features
To access new multi-model capabilities:

```python
# Option 1: Use backward-compatible wrapper
from insider_threat_predictor.models import BackwardCompatibleRiskEngine
engine = BackwardCompatibleRiskEngine()
# ... existing code works ...
enhanced_score = engine.get_enhanced_score(features)  # New feature

# Option 2: Use enhanced engine directly
from insider_threat_predictor.models import EnhancedRiskEngine
engine = EnhancedRiskEngine(enable_multi_model=True)
# ... access all new features ...
```

## File Structure

```
insider_threat_predictor/
 models/
  model_manager.py              # Multi-model orchestration
  enhanced_risk_engine.py      # Enhanced integration
  evaluation_metrics.py         # Performance evaluation
  masquerading_explanation.py   # Anomaly explanations
  risk_engine.py                # Original (preserved)
  
 dashboard/
  multi_model_dashboard.py      # Enhanced dashboard
  app.py                        # Original (preserved)
  
 config/
  model_config.py               # Model configuration
  
 examples/
  multi_model_demo.py           # Complete demonstration
```

## Performance Considerations

### Model Training
- **Training Time**: Increases with number of models (2-5x longer than single model)
- **Memory Usage**: Proportional to number of active models
- **Recommendation**: Start with 3-4 core models, add others as needed

### Real-time Scoring
- **Scoring Latency**: ~10-50ms per sample (depending on models)
- **Throughput**: Suitable for real-time monitoring (20-100+ samples/second)
- **Resource Usage**: CPU-intensive during training, lightweight during scoring

### Optimization Tips
1. **Model Selection**: Disable unnecessary models via configuration
2. **Threshold Tuning**: Adjust anomaly thresholds based on false positive rates
3. **Batch Processing**: Process multiple samples together when possible
4. **Caching**: Cache model predictions for repeated queries

## Troubleshooting

### Common Issues

1. **Training Fails**
   - Ensure sufficient baseline data (minimum 5 samples)
   - Check for feature validation issues
   - Verify model configurations

2. **High False Positives**
   - Increase anomaly threshold
   - Adjust model weights
   - Review feature engineering

3. **Performance Issues**
   - Disable unused models
   - Reduce model complexity
   - Optimize feature computation

### Debug Mode
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable detailed logging
engine = EnhancedRiskEngine(enable_multi_model=True)
```

## Academic Evaluation

The system is designed for academic evaluation with:

- **Reproducible Results**: Fixed random states and deterministic behavior
- **Comprehensive Metrics**: Standard anomaly detection evaluation metrics
- **Multiple Baselines**: Comparison with individual models and ensembles
- **Explainability**: Detailed explanations for research analysis

### Evaluation Protocol
1. **Baseline Training**: Use clean, verified normal behavior data
2. **Test Scenarios**: Include various attack types (masquerading, privilege abuse, data exfiltration)
3. **Metric Reporting**: Report detection rate, false positive rate, model agreement
4. **Statistical Significance**: Use multiple runs and statistical tests

## Future Enhancements

### Planned Features
- **Deep Learning Models**: Autoencoders, VAEs for anomaly detection
- **Temporal Models**: LSTM, Transformer-based sequence analysis
- **Active Learning**: Human-in-the-loop feedback integration
- **Federated Learning**: Privacy-preserving distributed training

### Research Opportunities
- **Model Selection**: Automated model selection based on data characteristics
- **Online Learning**: Incremental model updates from streaming data
- **Explainable AI**: Advanced explanation methods
- **Adaptive Thresholds**: Dynamic threshold adjustment

## Support and Contributing

For issues, questions, or contributions:
1. Check the demo script for usage examples
2. Review configuration options in `config/model_config.py`
3. Examine evaluation metrics for performance analysis
4. Refer to individual module documentation

## License

This enhanced system maintains the same license as the original insider threat detection project.
