from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from insider_threat_predictor.models.model_manager import EnsembleResult, ModelScore

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """
    Container for evaluation metrics for multi-model anomaly detection.
    
    Attributes:
        score_variance: Variance of scores across models for same event
        stability: Score stability over time per user
        detection_rate: Percentage of malicious events detected
        false_positive_rate: Percentage of benign events flagged as anomalous
        model_agreement: Agreement rate between models
        ensemble_performance: Performance metrics for ensemble methods
    """
    score_variance: float
    stability: Dict[str, float]  # user_id -> stability_score
    detection_rate: float
    false_positive_rate: float
    model_agreement: float
    ensemble_performance: Dict[str, float]


@dataclass
class UserScoreHistory:
    """
    Tracks score history for a single user over time.
    
    Attributes:
        user_id: User identifier
        timestamps: List of timestamps when scores were recorded
        ensemble_scores: List of ensemble scores over time
        model_scores: Dict of model_name -> list of scores over time
    """
    user_id: str
    timestamps: List[datetime]
    ensemble_scores: List[float]
    model_scores: Dict[str, List[float]]


class EvaluationEngine:
    """
    Evaluates multi-model anomaly detection performance.
    
    Computes various metrics including score variance, stability, detection rates,
    and model agreement for comprehensive evaluation of the ensemble system.
    """
    
    def __init__(self) -> None:
        """Initialize the evaluation engine."""
        self.user_histories: Dict[str, UserScoreHistory] = defaultdict()
        self.ensemble_results: List[EnsembleResult] = []
        self.attack_labels: Dict[str, bool] = {}  # user_id -> is_malicious
        
    def add_result(self, result: EnsembleResult, is_malicious: bool = False) -> None:
        """
        Add an ensemble result for evaluation.
        
        Args:
            result: EnsembleResult from ModelManager
            is_malicious: Whether this event is known to be malicious (for evaluation)
        """
        self.ensemble_results.append(result)
        self.attack_labels[result.user_id] = is_malicious
        
        # Update user history
        timestamp = datetime.now()
        if result.user_id not in self.user_histories:
            self.user_histories[result.user_id] = UserScoreHistory(
                user_id=result.user_id,
                timestamps=[],
                ensemble_scores=[],
                model_scores=defaultdict(list),
            )
        
        history = self.user_histories[result.user_id]
        history.timestamps.append(timestamp)
        history.ensemble_scores.append(result.ensemble_score)
        
        for model_name, model_score in result.individual_scores.items():
            history.model_scores[model_name].append(model_score.normalized_score)
    
    def compute_score_variance(self) -> float:
        """
        Compute average variance of scores across models for the same events.
        
        Returns:
            Average score variance across all evaluated events
        """
        if not self.ensemble_results:
            return 0.0
        
        variances = []
        for result in self.ensemble_results:
            if len(result.individual_scores) < 2:
                continue
                
            scores = [score.normalized_score for score in result.individual_scores.values()]
            variance = np.var(scores)
            variances.append(variance)
        
        return float(np.mean(variances)) if variances else 0.0
    
    def compute_stability(self, window_size: int = 10) -> Dict[str, float]:
        """
        Compute score stability over time for each user.
        
        Args:
            window_size: Size of rolling window for stability computation
            
        Returns:
            Dictionary mapping user_id -> stability_score (0-1, higher = more stable)
        """
        stability_scores = {}
        
        for user_id, history in self.user_histories.items():
            if len(history.ensemble_scores) < window_size:
                # Not enough data points, compute stability on available data
                if len(history.ensemble_scores) < 2:
                    stability_scores[user_id] = 1.0  # Perfect stability with single point
                    continue
                
                # Compute coefficient of variation
                scores = np.array(history.ensemble_scores)
                mean_score = np.mean(scores)
                if mean_score == 0:
                    stability_scores[user_id] = 1.0
                else:
                    cv = np.std(scores) / abs(mean_score)
                    # Convert to stability score (lower CV = higher stability)
                    stability_scores[user_id] = 1.0 / (1.0 + cv)
                continue
            
            # Rolling window stability
            scores = np.array(history.ensemble_scores)
            rolling_stabilities = []
            
            for i in range(len(scores) - window_size + 1):
                window = scores[i:i + window_size]
                mean_score = np.mean(window)
                if mean_score == 0:
                    rolling_stabilities.append(1.0)
                else:
                    cv = np.std(window) / abs(mean_score)
                    rolling_stabilities.append(1.0 / (1.0 + cv))
            
            stability_scores[user_id] = float(np.mean(rolling_stabilities))
        
        return stability_scores
    
    def compute_detection_rates(self, threshold: float = 0.7) -> Tuple[float, float]:
        """
        Compute detection and false positive rates.
        
        Args:
            threshold: Threshold for classifying as anomaly
            
        Returns:
            Tuple of (detection_rate, false_positive_rate)
        """
        if not self.ensemble_results:
            return 0.0, 0.0
        
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        for result in self.ensemble_results:
            is_malicious = self.attack_labels.get(result.user_id, False)
            is_detected = result.ensemble_score >= threshold
            
            if is_malicious and is_detected:
                true_positives += 1
            elif is_malicious and not is_detected:
                false_negatives += 1
            elif not is_malicious and is_detected:
                false_positives += 1
            elif not is_malicious and not is_detected:
                true_negatives += 1
        
        # Calculate rates
        total_malicious = true_positives + false_negatives
        total_benign = false_positives + true_negatives
        
        detection_rate = true_positives / total_malicious if total_malicious > 0 else 0.0
        false_positive_rate = false_positives / total_benign if total_benign > 0 else 0.0
        
        return detection_rate, false_positive_rate
    
    def compute_model_agreement(self) -> float:
        """
        Compute agreement rate between models.
        
        Returns:
            Agreement rate (0-1, higher = more agreement)
        """
        if not self.ensemble_results:
            return 0.0
        
        total_agreements = 0
        total_comparisons = 0
        
        for result in self.ensemble_results:
            if len(result.individual_scores) < 2:
                continue
            
            # Convert to binary decisions
            decisions = [score.is_anomaly for score in result.individual_scores.values()]
            
            # Count agreements (pairs that agree)
            n_models = len(decisions)
            agreements = sum(decisions)  # Number of anomaly votes
            disagreements = n_models - agreements
            
            # Agreement rate for this event
            event_agreement = max(agreements, disagreements) / n_models
            total_agreements += event_agreement
            total_comparisons += 1
        
        return total_agreements / total_comparisons if total_comparisons > 0 else 0.0
    
    def compute_ensemble_performance(self, threshold: float = 0.7) -> Dict[str, float]:
        """
        Compute performance metrics for different ensemble methods.
        
        Args:
            threshold: Threshold for classifying as anomaly
            
        Returns:
            Dictionary of ensemble_method -> performance_score
        """
        if not self.ensemble_results:
            return {}
        
        performance = {}
        
        # Average ensemble performance
        avg_correct = 0
        # Weighted ensemble performance
        weighted_correct = 0
        # Majority vote performance
        vote_correct = 0
        
        total_evaluated = 0
        
        for result in self.ensemble_results:
            if result.user_id not in self.attack_labels:
                continue
                
            is_malicious = self.attack_labels[result.user_id]
            total_evaluated += 1
            
            # Average ensemble
            avg_detected = result.ensemble_score >= threshold
            if (is_malicious and avg_detected) or (not is_malicious and not avg_detected):
                avg_correct += 1
            
            # Weighted ensemble (if available)
            if result.weighted_score is not None:
                weighted_detected = result.weighted_score >= threshold
                if (is_malicious and weighted_detected) or (not is_malicious and not weighted_detected):
                    weighted_correct += 1
            
            # Majority vote
            if (is_malicious and result.majority_vote) or (not is_malicious and not result.majority_vote):
                vote_correct += 1
        
        if total_evaluated > 0:
            performance['average_ensemble'] = avg_correct / total_evaluated
            performance['majority_vote'] = vote_correct / total_evaluated
            if result.weighted_score is not None:
                performance['weighted_ensemble'] = weighted_correct / total_evaluated
        
        return performance
    
    def compute_comprehensive_metrics(self, threshold: float = 0.7) -> EvaluationMetrics:
        """
        Compute all evaluation metrics comprehensively.
        
        Args:
            threshold: Threshold for classifying as anomaly
            
        Returns:
            EvaluationMetrics object with all computed metrics
        """
        score_variance = self.compute_score_variance()
        stability = self.compute_stability()
        detection_rate, false_positive_rate = self.compute_detection_rates(threshold)
        model_agreement = self.compute_model_agreement()
        ensemble_performance = self.compute_ensemble_performance(threshold)
        
        return EvaluationMetrics(
            score_variance=score_variance,
            stability=stability,
            detection_rate=detection_rate,
            false_positive_rate=false_positive_rate,
            model_agreement=model_agreement,
            ensemble_performance=ensemble_performance,
        )
    
    def get_user_score_trends(self, user_id: str, model_name: Optional[str] = None) -> Dict[str, List]:
        """
        Get score trends for a specific user.
        
        Args:
            user_id: User identifier
            model_name: Optional specific model name (None = ensemble scores)
            
        Returns:
            Dictionary with timestamps and scores
        """
        if user_id not in self.user_histories:
            return {'timestamps': [], 'scores': []}
        
        history = self.user_histories[user_id]
        
        if model_name and model_name in history.model_scores:
            return {
                'timestamps': history.timestamps,
                'scores': history.model_scores[model_name],
            }
        else:
            return {
                'timestamps': history.timestamps,
                'scores': history.ensemble_scores,
            }
    
    def get_model_performance_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get performance summary for each individual model.
        
        Returns:
            Dictionary of model_name -> performance_metrics
        """
        model_performance = defaultdict(lambda: {'scores': [], 'correct': 0, 'total': 0})
        
        for result in self.ensemble_results:
            if result.user_id not in self.attack_labels:
                continue
                
            is_malicious = self.attack_labels[result.user_id]
            
            for model_name, model_score in result.individual_scores.items():
                model_performance[model_name]['scores'].append(model_score.normalized_score)
                model_performance[model_name]['total'] += 1
                
                is_correct = (is_malicious and model_score.is_anomaly) or (not is_malicious and not model_score.is_anomaly)
                if is_correct:
                    model_performance[model_name]['correct'] += 1
        
        # Compute summary statistics
        summary = {}
        for model_name, data in model_performance.items():
            if data['total'] > 0:
                scores = data['scores']
                summary[model_name] = {
                    'accuracy': data['correct'] / data['total'],
                    'mean_score': np.mean(scores),
                    'std_score': np.std(scores),
                    'min_score': np.min(scores),
                    'max_score': np.max(scores),
                    'total_predictions': data['total'],
                }
        
        return summary
    
    def reset(self) -> None:
        """Reset all evaluation data."""
        self.user_histories.clear()
        self.ensemble_results.clear()
        self.attack_labels.clear()
        logger.info("Evaluation engine reset")
