"""
Ensemble methods for combining multiple sentiment analysis models.

This module provides functionality to combine predictions from multiple
sentiment analysis models using various ensemble techniques.
"""

import logging
from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple, Union, cast

import numpy as np
from pydantic import BaseModel, Field

from .sentiment_analyzer import SentimentScores

logger = logging.getLogger(__name__)

# Type aliases
VotingMethod = Literal['hard', 'soft', 'weighted']
EnsembleWeights = Dict[str, float]

class EnsembleResult(BaseModel):
    """Result of an ensemble prediction."""
    label: str = Field(..., description="The predicted sentiment label")
    score: float = Field(..., description="The confidence score")
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Probability distribution over all possible labels"
    )
    meta: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the prediction"
    )

class BaseEnsemble:
    """
    Base class for ensemble methods with advanced weighted voting capabilities.
    
    Supports multiple weighting strategies:
    - Fixed weights: Manually assigned weights for each model
    - Confidence-based: Weights based on model confidence scores
    - Performance-based: Weights based on historical performance
    - Adaptive: Weights that adjust based on recent performance
    """
    
    def __init__(
        self,
        models: Dict[str, Any],
        weights: Optional[Union[Dict[str, float], str]] = None,
        voting: VotingMethod = 'soft',
        weight_strategy: str = 'fixed',
        performance_history: Optional[Dict[str, List[float]]] = None,
        **kwargs
    ):
        """
        Initialize the ensemble with advanced weighted voting.
        
        Args:
            models: Dictionary of model names to model instances
            weights: Either a dictionary of weights or a string specifying a weighting strategy:
                   - 'confidence': Use model confidence scores as weights
                   - 'uniform': Equal weights for all models
                   - 'performance': Weight models by their historical performance
                   - 'adaptive': Adjust weights based on recent performance
            voting: Voting method ('hard', 'soft', or 'weighted')
            weight_strategy: Strategy for calculating weights ('fixed', 'confidence', 'performance', 'adaptive')
            performance_history: Optional dictionary of model names to lists of accuracy scores
            **kwargs: Additional arguments for specific ensemble methods
        """
        self.models = models
        self.voting = voting
        self.weight_strategy = weight_strategy
        self.performance_history = performance_history or {name: [] for name in models}
        
        # Initialize weights based on strategy
        if isinstance(weights, str):
            self.weight_strategy = weights.lower()
            self.weights = self._initialize_weights()
        else:
            self.weights = weights or {name: 1.0 for name in models}
        
        # Normalize weights
        self._normalize_weights()
        
        # Track recent predictions for adaptive weighting
        self.recent_predictions = {name: [] for name in models}
        self.max_recent_predictions = kwargs.get('max_recent_predictions', 100)
    
    def _initialize_weights(self) -> Dict[str, float]:
        """Initialize weights based on the selected strategy."""
        if self.weight_strategy == 'uniform':
            return {name: 1.0 for name in self.models}
        elif self.weight_strategy == 'confidence':
            # Start with equal weights, will be updated during prediction
            return {name: 1.0 for name in self.models}
        elif self.weight_strategy == 'performance':
            # Use average performance as weight
            weights = {}
            for name in self.models:
                history = self.performance_history.get(name, [])
                weights[name] = sum(history) / len(history) if history else 0.5
            return weights
        elif self.weight_strategy == 'adaptive':
            # Start with equal weights, adapt over time
            return {name: 1.0 for name in self.models}
        else:  # fixed or unknown
            return {name: 1.0 for name in self.models}
    
    def _normalize_weights(self) -> None:
        """Normalize weights to sum to 1.0."""
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}
    
    def update_weights(self, model_name: str, is_correct: bool, confidence: float = 1.0) -> None:
        """
        Update model weights based on prediction correctness and confidence.
        
        Args:
            model_name: Name of the model to update
            is_correct: Whether the prediction was correct
            confidence: The model's confidence in its prediction
        """
        if model_name not in self.weights:
            return
            
        # Update performance history
        accuracy = 1.0 if is_correct else 0.0
        self.performance_history[model_name].append(accuracy)
        
        # Keep history size manageable
        if len(self.performance_history[model_name]) > 100:
            self.performance_history[model_name].pop(0)
        
        # Update weights based on strategy
        if self.weight_strategy == 'adaptive':
            # Adjust weight based on recent performance
            recent_performance = sum(self.performance_history[model_name][-10:]) / min(10, len(self.performance_history[model_name]))
            adjustment = 0.1 * (1 if is_correct else -1) * confidence
            self.weights[model_name] = max(0.1, min(1.0, self.weights[model_name] + adjustment))
            self._normalize_weights()
    
    def predict(
        self,
        text: str,
        context: Optional[List[str]] = None,
        return_individual: bool = False,
        **kwargs
    ) -> Union[EnsembleResult, Tuple[EnsembleResult, Dict[str, Any]]]:
        """
        Make a prediction using the ensemble with advanced weighted voting.
        
        Args:
            text: The input text to analyze
            context: Optional context for the analysis
            return_individual: If True, returns individual model predictions
            **kwargs: Additional arguments for the models
            
        Returns:
            Ensemble prediction result and optionally individual predictions
        """
        # Get predictions from all models
        predictions = {}
        individual_results = {}
        
        for name, model in self.models.items():
            try:
                result = model.analyze_sentiment(text, context=context, **kwargs)
                predictions[name] = result
                individual_results[name] = result
                
                # Store for adaptive weighting
                if len(self.recent_predictions[name]) >= self.max_recent_predictions:
                    self.recent_predictions[name].pop(0)
                self.recent_predictions[name].append(result)
                
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")
                neutral_result = {
                    'label': 'neutral',
                    'score': 0.0,
                    'compound': 0.0,
                    'positive': 0.0,
                    'negative': 0.0,
                    'neutral': 1.0
                }
                predictions[name] = neutral_result
                individual_results[name] = neutral_result
        
        # Update weights based on confidence if using confidence-based weighting
        if self.weight_strategy == 'confidence':
            self._update_weights_by_confidence(predictions)
        
        # Combine predictions based on voting method
        if self.voting == 'hard':
            ensemble_result = self._hard_vote(predictions)
        elif self.voting == 'weighted':
            ensemble_result = self._weighted_vote(predictions)
        else:  # soft voting
            ensemble_result = self._soft_vote(predictions)
        
        # Add metadata about the ensemble process
        ensemble_result.meta.update({
            'weight_strategy': self.weight_strategy,
            'model_weights': self.weights,
            'timestamp': datetime.utcnow().isoformat()
        })
        
        return (ensemble_result, individual_results) if return_individual else ensemble_result
    
    def _update_weights_by_confidence(self, predictions: Dict[str, Dict[str, Any]]) -> None:
        """Update weights based on model confidence scores."""
        if not predictions:
            return
            
        # Calculate weights based on confidence
        total_confidence = 0.0
        confidences = {}
        
        for name, pred in predictions.items():
            # Use the score as confidence, or calculate from probabilities
            if 'score' in pred:
                confidence = pred['score']
            else:
                # Calculate confidence from probabilities
                probs = [pred.get('positive', 0), pred.get('neutral', 0), pred.get('negative', 0)]
                confidence = max(probs) if probs else 0.0
            
            # Apply temperature scaling to make the distribution sharper
            temperature = 2.0
            confidence = (confidence ** (1/temperature)) / (1e-8 + (1 - confidence) ** (1/temperature))
            
            confidences[name] = confidence
            total_confidence += confidence
        
        # Update weights if we have valid confidence scores
        if total_confidence > 0:
            self.weights = {name: conf/ total_confidence for name, conf in confidences.items()}
            self._normalize_weights()
    
    def _hard_vote(self, predictions: Dict[str, SentimentScores]) -> EnsembleResult:
        """
        Perform hard voting (majority vote) on the predictions.
        
        Args:
            predictions: Dictionary of model predictions
            
        Returns:
            Ensemble prediction result
        """
        votes = []
        for name, pred in predictions.items():
            weight = self.weights.get(name, 1.0)
            votes.extend([pred['label']] * int(weight * 10))  # Scale by weight
        
        # Count votes
        vote_counts = Counter(votes)
        winning_label = vote_counts.most_common(1)[0][0]
        
        # Calculate confidence as percentage of votes for the winning label
        total_votes = sum(vote_counts.values())
        confidence = vote_counts[winning_label] / total_votes if total_votes > 0 else 0.0
        
        return EnsembleResult(
            label=winning_label,
            score=float(confidence),
            probabilities={
                label: count / total_votes 
                for label, count in vote_counts.items()
            },
            meta={
                'method': 'hard_voting',
                'vote_counts': dict(vote_counts)
            }
        )
    
    def _soft_vote(self, predictions: Dict[str, Dict[str, float]]) -> EnsembleResult:
        """
        Perform soft voting with uncertainty estimation and calibration.
        
        Args:
            predictions: Dictionary of model predictions
            
        Returns:
            Ensemble prediction result with calibrated probabilities
        """
        # Initialize probability distributions and track model metrics
        probs = {
            'positive': 0.0,
            'negative': 0.0,
            'neutral': 0.0
        }
        
        model_weights = {}
        model_entropies = {}
        
        # Calculate weighted probabilities and model metrics
        total_weight = 0.0
        for name, pred in predictions.items():
            # Get model weight
            weight = self.weights.get(name, 1.0)
            model_weights[name] = weight
            
            # Calculate entropy as a measure of uncertainty
            p_pos = pred.get('positive', 0.0)
            p_neu = pred.get('neutral', 0.0)
            p_neg = pred.get('negative', 0.0)
            
            # Add small epsilon to avoid log(0)
            eps = 1e-10
            entropy = -(
                p_pos * np.log(p_pos + eps) +
                p_neu * np.log(p_neu + eps) +
                p_neg * np.log(p_neg + eps)
            )
            
            # Normalize entropy to [0, 1]
            max_entropy = np.log(3)  # Maximum entropy for 3 classes
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            model_entropies[name] = normalized_entropy
            
            # Calculate confidence-adjusted weight
            confidence = 1.0 - normalized_entropy
            adjusted_weight = weight * confidence
            total_weight += adjusted_weight
            
            # Add weighted probabilities
            probs['positive'] += p_pos * adjusted_weight
            probs['negative'] += p_neg * adjusted_weight
            probs['neutral'] += p_neu * adjusted_weight
        
        # Normalize probabilities
        if total_weight > 0:
            probs = {k: v / total_weight for k, v in probs.items()}
        
        # Get the winning label and its probability
        winning_label = max(probs.items(), key=lambda x: x[1])[0]
        winning_prob = probs[winning_label]
        
        # Calculate ensemble entropy (uncertainty)
        eps = 1e-10
        entropy = -sum(p * np.log(p + eps) for p in probs.values())
        max_entropy = np.log(len(probs))
        ensemble_uncertainty = entropy / max_entropy if max_entropy > 0 else 0
        
        # Calibrate the final score
        calibrated_score = winning_prob * (1 - ensemble_uncertainty)
        
        return EnsembleResult(
            label=winning_label,
            score=float(calibrated_score),
            probabilities=probs,
            meta={
                'method': 'soft_voting',
                'weight_strategy': self.weight_strategy,
                'model_weights': model_weights,
                'model_entropies': model_entropies,
                'ensemble_entropy': float(entropy),
                'ensemble_uncertainty': float(ensemble_uncertainty),
                'calibrated_score': float(calibrated_score)
            }
        )
    
    def _weighted_vote(self, predictions: Dict[str, Dict[str, float]]) -> EnsembleResult:
        """
        Perform advanced weighted voting with uncertainty estimation.
        
        Args:
            predictions: Dictionary of model predictions
            
        Returns:
            Ensemble prediction result with uncertainty estimation
        """
        # Initialize data structures
        class_scores = {
            'positive': 0.0,
            'negative': 0.0,
            'neutral': 0.0
        }
        
        model_weights = {}
        model_scores = {}
        uncertainties = {}
        
        # Calculate weights and scores
        for name, pred in predictions.items():
            # Get model weight
            weight = self.weights.get(name, 1.0)
            
            # Calculate confidence (with smoothing to avoid zero weights)
            confidence = max(0.1, pred.get('score', 0.5))  # Ensure minimum confidence
            
            # Calculate uncertainty (1 - max probability)
            probs = [
                pred.get('positive', 0.0),
                pred.get('neutral', 0.0),
                pred.get('negative', 0.0)
            ]
            uncertainty = 1.0 - max(probs) if probs else 1.0
            
            # Store model metrics
            model_weights[name] = weight
            model_scores[name] = confidence
            uncertainties[name] = uncertainty
            
            # Calculate weighted scores for each class
            class_scores['positive'] += pred.get('positive', 0.0) * weight * confidence
            class_scores['negative'] += pred.get('negative', 0.0) * weight * confidence
            class_scores['neutral'] += pred.get('neutral', 0.0) * weight * confidence
        
        # Normalize class scores
        total_score = sum(class_scores.values())
        if total_score > 0:
            class_scores = {k: v / total_score for k, v in class_scores.items()}
        
        # Get the winning label and its score
        winning_label = max(class_scores.items(), key=lambda x: x[1])[0]
        winning_score = class_scores[winning_label]
        
        # Calculate ensemble uncertainty (weighted average of model uncertainties)
        total_weight = sum(w * (1 - u) for w, u in zip(model_weights.values(), uncertainties.values()))
        if total_weight > 0:
            ensemble_uncertainty = sum(
                w * u * (1 - uncertainties[name])
                for name, w in model_weights.items()
            ) / total_weight
        else:
            ensemble_uncertainty = sum(uncertainties.values()) / len(uncertainties)
        
        # Adjust final score based on ensemble uncertainty
        adjusted_score = winning_score * (1 - ensemble_uncertainty)
        
        return EnsembleResult(
            label=winning_label,
            score=float(adjusted_score),
            probabilities=class_scores,
            meta={
                'method': 'weighted_voting',
                'weight_strategy': self.weight_strategy,
                'model_weights': model_weights,
                'model_scores': model_scores,
                'model_uncertainties': uncertainties,
                'ensemble_uncertainty': ensemble_uncertainty,
                'adjusted_score': adjusted_score
            }
        )

class StackingEnsemble(BaseEnsemble):
    """
    Stacking ensemble that uses a meta-learner to combine predictions.
    
    This is a more advanced ensemble method that trains a meta-model
    to learn how to best combine the base models' predictions.
    """
    
    def __init__(
        self,
        models: Dict[str, Any],
        meta_learner: Any = None,
        **kwargs
    ):
        """
        Initialize the stacking ensemble.
        
        Args:
            models: Dictionary of model names to model instances
            meta_learner: Optional meta-learner model (default: LogisticRegression)
            **kwargs: Additional arguments for the base class
        """
        super().__init__(models, **kwargs)
        self.meta_learner = meta_learner
        self._is_fitted = False
    
    def fit(
        self,
        X: List[str],
        y: List[str],
        X_val: Optional[List[str]] = None,
        y_val: Optional[List[str]] = None,
        **kwargs
    ) -> 'StackingEnsemble':
        """
        Fit the stacking ensemble on training data.
        
        Args:
            X: List of training texts
            y: List of training labels
            X_val: Optional validation texts
            y_val: Optional validation labels
            **kwargs: Additional arguments for the meta-learner
            
        Returns:
            The fitted ensemble
        """
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import LabelEncoder
            
            # Initialize meta-learner if not provided
            if self.meta_learner is None:
                self.meta_learner = LogisticRegression(
                    multi_class='multinomial',
                    solver='lbfgs',
                    max_iter=1000,
                    **kwargs
                )
            
            # Encode labels
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Get base model predictions as features
            X_meta = self._get_meta_features(X)
            
            # Train meta-learner
            self.meta_learner.fit(X_meta, y_encoded)
            self._is_fitted = True
            
            # Optional validation
            if X_val is not None and y_val is not None:
                X_val_meta = self._get_meta_features(X_val)
                y_val_encoded = self.label_encoder.transform(y_val)
                score = self.meta_learner.score(X_val_meta, y_val_encoded)
                logger.info(f"Stacking ensemble validation accuracy: {score:.4f}")
            
            return self
            
        except ImportError as e:
            logger.error("Scikit-learn is required for stacking ensemble")
            raise ImportError("Install scikit-learn to use StackingEnsemble") from e
    
    def _get_meta_features(self, texts: List[str]) -> np.ndarray:
        """
        Get meta-features (base model predictions) for the given texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            Numpy array of meta-features
        """
        meta_features = []
        
        for text in texts:
            # Get predictions from all base models
            predictions = {}
            for name, model in self.models.items():
                try:
                    pred = model.analyze_sentiment(text)
                    predictions[name] = [
                        pred.get('positive', 0.0),
                        pred.get('negative', 0.0),
                        pred.get('neutral', 0.0)
                    ]
                except Exception as e:
                    logger.warning(f"Model {name} failed: {e}")
                    predictions[name] = [0.0, 0.0, 1.0]  # Neutral fallback
            
            # Flatten predictions into a single feature vector
            features = []
            for name in sorted(self.models.keys()):
                features.extend(predictions.get(name, [0.0, 0.0, 1.0]))
            
            meta_features.append(features)
        
        return np.array(meta_features)
    
    def predict(self, text: str, **kwargs) -> EnsembleResult:
        """
        Make a prediction using the stacking ensemble.
        
        Args:
            text: The input text to analyze
            **kwargs: Additional arguments for the models
            
        Returns:
            Ensemble prediction result
        """
        if not self._is_fitted:
            # Fall back to soft voting if not fitted
            logger.warning("Stacking ensemble not fitted, falling back to soft voting")
            return super()._soft_vote({
                name: model.analyze_sentiment(text, **kwargs)
                for name, model in self.models.items()
            })
        
        # Get meta-features for the input text
        X_meta = self._get_meta_features([text])
        
        # Get predictions from meta-learner
        probas = self.meta_learner.predict_proba(X_meta)[0]
        label_idx = np.argmax(probas)
        label = self.label_encoder.classes_[label_idx]
        
        # Map probabilities to class labels
        probabilities = {
            cls_name: float(prob)
            for cls_name, prob in zip(self.label_encoder.classes_, probas)
        }
        
        return EnsembleResult(
            label=label,
            score=float(probas[label_idx]),
            probabilities=probabilities,
            meta={
                'method': 'stacking',
                'model_weights': self.weights,
                'meta_learner': self.meta_learner.__class__.__name__
            }
        )
