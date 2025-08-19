"""
Model training and fine-tuning module for the sentiment analyzer.

This module provides functionality for training and fine-tuning sentiment analysis models
using different backends (e.g., BERT, TextBlob).
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Optional imports for model training
try:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        EvalPrediction,
        EarlyStoppingCallback,
    )
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    import datasets
    from datasets import Dataset as HFDataset
    from datasets import load_metric
    TRAINING_AVAILABLE = True
except ImportError:
    TRAINING_AVAILABLE = False
    logging.warning(
        "Some training dependencies are not available. Install with: "
        "pip install transformers[torch] datasets scikit-learn"
    )

logger = logging.getLogger(__name__)

class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis."""
    
    def __init__(
        self, 
        texts: List[str], 
        labels: Optional[List[Union[int, str]]] = None,
        tokenizer=None,
        max_length: int = 128
    ):
        """
        Initialize the dataset.
        
        Args:
            texts: List of input texts
            labels: Optional list of labels (int or str)
            tokenizer: Tokenizer to use for text processing
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
        
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx) -> Dict:
        text = str(self.texts[idx])
        
        # Tokenize the text
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Convert to format expected by PyTorch
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
        }
        
        # Add labels if available
        if self.labels is not None:
            label = self.labels[idx]
            # Convert string labels to integers if needed
            if isinstance(label, str):
                label = self.label_map.get(label.lower(), 1)  # Default to neutral
            item['labels'] = torch.tensor(label, dtype=torch.long)
            
        return item


class ModelTrainer:
    """Class for training and fine-tuning sentiment analysis models."""
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        output_dir: Optional[str] = None,
        num_labels: int = 3,  # negative, neutral, positive
        **training_args
    ):
        """
        Initialize the model trainer.
        
        Args:
            model_name: Name or path of the pre-trained model
            output_dir: Directory to save the trained model
            num_labels: Number of output labels
            **training_args: Additional training arguments
        """
        if not TRAINING_AVAILABLE:
            raise ImportError(
                "Training dependencies not available. Install with: "
                "pip install transformers[torch] datasets scikit-learn"
            )
            
        self.model_name = model_name
        self.num_labels = num_labels
        
        # Set up output directory
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = f"models/sentiment_{timestamp}"
        else:
            self.output_dir = output_dir
            
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Default training arguments
        self.training_args = {
            'output_dir': self.output_dir,
            'num_train_epochs': 3,
            'per_device_train_batch_size': 16,
            'per_device_eval_batch_size': 16,
            'warmup_steps': 500,
            'weight_decay': 0.01,
            'logging_dir': f"{self.output_dir}/logs",
            'logging_steps': 100,
            'evaluation_strategy': 'epoch',
            'save_strategy': 'epoch',
            'load_best_model_at_end': True,
            'metric_for_best_model': 'f1',
            'greater_is_better': True,
        }
        
        # Update with any provided training arguments
        self.training_args.update(training_args)
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        
        # Set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        logger.info(f"Model training initialized with device: {self.device}")
    
    def prepare_dataset(
        self, 
        texts: List[str], 
        labels: Optional[List[Union[int, str]]] = None,
        test_size: float = 0.1,
        **kwargs
    ) -> Tuple[Dataset, Optional[Dataset]]:
        """
        Prepare dataset for training.
        
        Args:
            texts: List of input texts
            labels: Optional list of labels (int or str)
            test_size: Fraction of data to use for testing
            **kwargs: Additional arguments for the dataset
            
        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        # Convert to Hugging Face Dataset if needed
        if not isinstance(texts, (Dataset, HFDataset)):
            data = {"text": texts}
            if labels is not None:
                data["label"] = labels
            dataset = HFDataset.from_dict(data)
        else:
            dataset = texts
            
        # Split into train and test
        if test_size > 0 and test_size < 1:
            dataset = dataset.train_test_split(test_size=test_size, shuffle=True, seed=42)
            train_dataset = dataset["train"]
            test_dataset = dataset["test"]
        else:
            train_dataset = dataset
            test_dataset = None
            
        return train_dataset, test_dataset
    
    def compute_metrics(self, pred: EvalPrediction) -> Dict[str, float]:
        """
        Compute metrics for evaluation.
        
        Args:
            pred: EvalPrediction object with predictions and labels
            
        Returns:
            Dictionary of metrics
        """
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        acc = accuracy_score(labels, preds)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall,
        }
    
    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        **kwargs
    ) -> Dict:
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Optional evaluation dataset
            **kwargs: Additional training arguments
            
        Returns:
            Training results
        """
        # Update training arguments
        training_args = self.training_args.copy()
        training_args.update(kwargs)
        
        # Initialize training arguments
        training_args = TrainingArguments(**training_args)
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=3)
            ]
        )
        
        # Train the model
        train_result = trainer.train()
        
        # Save the model
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        # Evaluate the model
        eval_metrics = {}
        if eval_dataset is not None:
            eval_metrics = trainer.evaluate()
            logger.info(f"Evaluation results: {eval_metrics}")
        
        return {
            'train_metrics': train_result.metrics,
            'eval_metrics': eval_metrics,
            'model_dir': self.output_dir
        }
    
    def predict(
        self, 
        texts: Union[str, List[str]],
        return_probabilities: bool = False,
        batch_size: int = 32
    ) -> Union[Dict, List[Dict]]:
        """
        Make predictions on new texts.
        
        Args:
            texts: Input text or list of texts
            return_probabilities: Whether to return class probabilities
            batch_size: Batch size for prediction
            
        Returns:
            Predictions in the format {'label': str, 'score': float, 'probabilities': Optional[dict]}
        """
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
            
        # Create dataset and dataloader
        dataset = SentimentDataset(texts, tokenizer=self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size)
        
        # Make predictions
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Making predictions"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Get predictions
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(probs, dim=-1)
                
                # Convert to numpy
                preds = preds.cpu().numpy()
                probs = probs.cpu().numpy()
                
                # Convert to label format
                for i in range(len(preds)):
                    label_id = preds[i]
                    label = self.model.config.id2label.get(label_id, str(label_id))
                    score = float(probs[i][label_id])
                    
                    result = {
                        'label': label,
                        'score': score,
                    }
                    
                    if return_probabilities:
                        result['probabilities'] = {
                            self.model.config.id2label.get(i, str(i)): float(prob)
                            for i, prob in enumerate(probs[i])
                        }
                    
                    predictions.append(result)
        
        return predictions[0] if single_input else predictions
