"""
Active learning module for the sentiment analyzer.

This module provides functionality for active learning, allowing the model to
improve over time by learning from user feedback on predictions.
"""

import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import torch
from pydantic import BaseModel, Field

from .model_training import ModelTrainer, SentimentDataset

logger = logging.getLogger(__name__)

class FeedbackItem(BaseModel):
    """A single piece of feedback for active learning."""
    text: str = Field(..., description="The input text")
    predicted_label: Optional[str] = Field(
        None, 
        description="The model's predicted label"
    )
    predicted_score: Optional[float] = Field(
        None,
        description="The model's confidence score for the prediction"
    )
    user_label: Optional[str] = Field(
        None,
        description="The label provided by the user (if any)"
    )
    features: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional features or metadata"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When the feedback was recorded"
    )
    uncertainty: Optional[float] = Field(
        None,
        description="Uncertainty score for the prediction"
    )

class ActiveLearner:
    """
    Active learning component for the sentiment analyzer.
    
    This class handles the collection of user feedback and uses it to
    improve the model over time through active learning strategies.
    """
    
    def __init__(
        self,
        trainer: ModelTrainer,
        storage_path: Optional[str] = None,
        uncertainty_threshold: float = 0.3,
        min_retrain_samples: int = 100,
        max_retrain_samples: int = 1000,
        retrain_interval: int = 24 * 60 * 60,  # 24 hours in seconds
        **kwargs
    ):
        """
        Initialize the active learning component.
        
        Args:
            trainer: ModelTrainer instance for retraining
            storage_path: Directory to store feedback data
            uncertainty_threshold: Threshold for considering a prediction uncertain
            min_retrain_samples: Minimum samples needed for retraining
            max_retrain_samples: Maximum samples to use for retraining
            retrain_interval: Minimum time between retraining (in seconds)
            **kwargs: Additional arguments for the active learner
        """
        self.trainer = trainer
        self.uncertainty_threshold = uncertainty_threshold
        self.min_retrain_samples = min_retrain_samples
        self.max_retrain_samples = max_retrain_samples
        self.retrain_interval = retrain_interval
        
        # Set up storage
        if storage_path is None:
            storage_path = "data/feedback"
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize feedback storage
        self.feedback: List[FeedbackItem] = []
        self._load_feedback()
        
        # Track training state
        self.last_trained = None
        self.training_in_progress = False
        
        logger.info(
            f"Active learning initialized with {len(self.feedback)} existing feedback samples"
        )
    
    def _load_feedback(self) -> None:
        """Load feedback data from storage."""
        feedback_file = self.storage_path / "feedback.jsonl"
        if not feedback_file.exists():
            return
            
        self.feedback = []
        with open(feedback_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if 'timestamp' in data and isinstance(data['timestamp'], str):
                        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
                    self.feedback.append(FeedbackItem(**data))
                except Exception as e:
                    logger.error(f"Error loading feedback: {e}")
    
    def _save_feedback(self, feedback: FeedbackItem) -> None:
        """Save a single feedback item to storage."""
        feedback_file = self.storage_path / "feedback.jsonl"
        with open(feedback_file, 'a', encoding='utf-8') as f:
            f.write(feedback.json() + '\n')
    
    def _calculate_uncertainty(self, probabilities: List[float]) -> float:
        """
        Calculate uncertainty score for a prediction.
        
        Args:
            probabilities: List of class probabilities
            
        Returns:
            Uncertainty score (higher means more uncertain)
        """
        # Use entropy as uncertainty measure
        probs = np.array(probabilities)
        probs = probs / probs.sum()  # Ensure normalization
        return -np.sum(probs * np.log(probs + 1e-10))
    
    def add_feedback(
        self,
        text: str,
        predicted_label: Optional[str] = None,
        predicted_score: Optional[float] = None,
        user_label: Optional[str] = None,
        features: Optional[Dict[str, Any]] = None,
        probabilities: Optional[List[float]] = None
    ) -> FeedbackItem:
        """
        Add user feedback for a prediction.
        
        Args:
            text: The input text
            predicted_label: The model's predicted label
            predicted_score: The model's confidence score
            user_label: The label provided by the user (if any)
            features: Additional features or metadata
            probabilities: Class probabilities for uncertainty calculation
            
        Returns:
            The created feedback item
        """
        # Calculate uncertainty if probabilities are provided
        uncertainty = None
        if probabilities is not None:
            uncertainty = self._calculate_uncertainty(probabilities)
        
        # Create feedback item
        feedback = FeedbackItem(
            text=text,
            predicted_label=predicted_label,
            predicted_score=predicted_score,
            user_label=user_label,
            features=features or {},
            uncertainty=uncertainty
        )
        
        # Save to storage
        self._save_feedback(feedback)
        self.feedback.append(feedback)
        
        # Check if we should trigger retraining
        self._check_retrain()
        
        return feedback
    
    def get_uncertain_samples(
        self,
        threshold: Optional[float] = None,
        limit: int = 100
    ) -> List[FeedbackItem]:
        """
        Get the most uncertain predictions that need human review.
        
        Args:
            threshold: Uncertainty threshold (default: self.uncertainty_threshold)
            limit: Maximum number of samples to return
            
        Returns:
            List of uncertain feedback items
        """
        if threshold is None:
            threshold = self.uncertainty_threshold
            
        # Filter for uncertain samples without user feedback
        uncertain = [
            item for item in self.feedback
            if (item.uncertainty is not None and 
                item.uncertainty >= threshold and 
                item.user_label is None)
        ]
        
        # Sort by uncertainty (highest first)
        uncertain.sort(key=lambda x: x.uncertainty or 0, reverse=True)
        
        return uncertain[:limit]
    
    def _check_retrain(self) -> bool:
        """
        Check if we should retrain the model based on feedback.
        
        Returns:
            bool: True if retraining was triggered, False otherwise
        """
        # Don't retrain if training is already in progress
        if self.training_in_progress:
            return False
            
        # Check if we have enough new feedback
        labeled_feedback = [f for f in self.feedback if f.user_label is not None]
        if len(labeled_feedback) < self.min_retrain_samples:
            return False
            
        # Check if enough time has passed since last training
        current_time = datetime.utcnow()
        if (self.last_trained is not None and 
            (current_time - self.last_trained).total_seconds() < self.retrain_interval):
            return False
            
        # Start retraining in background
        self._retrain_model(labeled_feedback)
        return True
    
    def _retrain_model(self, training_data: List[FeedbackItem]) -> None:
        """
        Retrain the model with new feedback data.
        
        Args:
            training_data: List of feedback items to use for training
        """
        import threading
        
        def train_thread():
            try:
                self.training_in_progress = True
                logger.info("Starting model retraining with %d samples", len(training_data))
                
                # Prepare training data
                texts = [item.text for item in training_data]
                labels = [item.user_label for item in training_data]
                
                # Limit the number of samples
                if len(texts) > self.max_retrain_samples:
                    samples = random.sample(
                        list(zip(texts, labels)), 
                        self.max_retrain_samples
                    )
                    texts, labels = zip(*samples)
                
                # Split into train/eval (80/20)
                split_idx = int(0.8 * len(texts))
                train_texts, eval_texts = texts[:split_idx], texts[split_idx:]
                train_labels, eval_labels = labels[:split_idx], labels[split_idx:]
                
                # Retrain the model
                self.trainer.train(
                    train_texts=list(train_texts),
                    train_labels=list(train_labels),
                    eval_texts=list(eval_texts) if eval_texts else None,
                    eval_labels=list(eval_labels) if eval_labels else None
                )
                
                self.last_trained = datetime.utcnow()
                logger.info("Model retraining completed successfully")
                
            except Exception as e:
                logger.error(f"Error during model retraining: {e}", exc_info=True)
            finally:
                self.training_in_progress = False
        
        # Start training in a separate thread
        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()
    
    def get_training_status(self) -> Dict[str, Any]:
        """
        Get the current status of the active learning process.
        
        Returns:
            Dictionary with training status information
        """
        labeled_count = sum(1 for f in self.feedback if f.user_label is not None)
        uncertain_count = len(self.get_uncertain_samples())
        
        return {
            "total_feedback": len(self.feedback),
            "labeled_samples": labeled_count,
            "unlabeled_samples": len(self.feedback) - labeled_count,
            "uncertain_samples": uncertain_count,
            "training_in_progress": self.training_in_progress,
            "last_trained": self.last_trained.isoformat() if self.last_trained else None,
            "uncertainty_threshold": self.uncertainty_threshold,
            "min_retrain_samples": self.min_retrain_samples,
            "max_retrain_samples": self.max_retrain_samples,
            "retrain_interval": self.retrain_interval
        }
