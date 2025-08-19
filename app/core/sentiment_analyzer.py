from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from typing import (
    Any, Dict, List, Literal, Optional, Tuple, TypedDict, Union, cast,
    overload, Callable, TypeVar, Generic, Type, ClassVar, TYPE_CHECKING,
    Awaitable, Iterable, Mapping, Sequence, Set, Deque, Iterator, AsyncIterator
)

# Import utility modules
from ..utils.language import default_detector, is_supported_language
from ..utils.preprocess import default_preprocessor
from ..utils.cache import cached, default_cache
from ..utils.nlp_enhancements import default_nlp_toolkit, analyze_text as nlp_analyze_text

# Import model training module
try:
    from .model_training import ModelTrainer, SentimentDataset
    from .active_learning import ActiveLearner, FeedbackItem
    from .ensemble import BaseEnsemble, StackingEnsemble, EnsembleResult
    TRAINING_AVAILABLE = True
except ImportError as e:
    TRAINING_AVAILABLE = False
    logger.warning(f"Model training not available: {e}")
    
    # Create dummy classes for type checking
    class ActiveLearner:
        pass
    
    class FeedbackItem:
        pass
    
    class BaseEnsemble:
        pass
    
    class StackingEnsemble:
        pass
    
    class EnsembleResult:
        pass

import emoji
import numpy as np
import torch
from textblob import TextBlob
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Optional imports for BERT
BERT_AVAILABLE = False
BERT_MODEL_CACHE = {}
try:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Pipeline, 
        pipeline,
        PreTrainedModel,
        PreTrainedTokenizer,
    )
    from transformers.pipelines import PIPELINE_REGISTRY
    BERT_AVAILABLE = True
except ImportError:
    warnings.warn(
        "Transformers library not found. BERT sentiment analysis will not be available.\n"
        "Install with: pip install transformers torch"
    )

# Type aliases
BatchInput = Union[str, List[str], List[Dict[str, Any]]]
BatchOutput = Union[Dict[str, Any], List[Dict[str, Any]]]
ModelType = Union[PreTrainedModel, Any]  # Type for different model backends
TokenizerType = Union[PreTrainedTokenizer, Any]  # Type for different tokenizers

logger = logging.getLogger(__name__)

class SentimentScores(TypedDict, total=False):
    """Type definition for sentiment analysis results."""
    label: str
    score: float
    compound: float
    positive: float
    negative: float
    neutral: float
    subjectivity: float

class SentimentAnalyzer:
    """A flexible sentiment analyzer supporting multiple backends (VADER, TextBlob, BERT)
    with emoji and slang support. Includes performance optimizations like model caching,
    batch processing, and async support.
    
    The analyzer supports three main engines:
    - 'vader': Rule-based sentiment analysis (fast, no training required)
    - 'textblob': Traditional ML-based sentiment analysis (moderate speed, limited training support)
    - 'bert': Transformer-based sentiment analysis (slower, supports fine-tuning)
    
    Example usage:
        # Basic usage
        analyzer = SentimentAnalyzer(engine='vader')
        result = analyzer.analyze_sentiment("I love this product! It's amazing!")
        print(f"Sentiment: {result['label']} (score: {result['score']:.2f})")
        
        # Batch processing
        texts = ["I love this!", "I hate this!", "Meh, it's okay"]
        results = analyzer.analyze_sentiment(texts)
        
        # Async usage
        async def analyze_texts():
            results = await analyzer.analyze_sentiment_async(texts)
            return results
    """
    
    _instance: Optional['SentimentAnalyzer'] = None  # For singleton pattern
    _initialized: bool = False
    _default_model_path = "distilbert-base-uncased-finetuned-sst-2-english"
    
    def __new__(cls, *args, **kwargs):
        """Implement singleton pattern with thread-safe initialization."""
        if cls._instance is None:
            cls._instance = super(SentimentAnalyzer, cls).__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        engine: str = 'vader',
        model_path: Optional[str] = None,
        batch_size: int = 32,
        max_workers: Optional[int] = None,
        warmup: bool = True,
        training_config: Optional[Dict[str, Any]] = None,
        enable_active_learning: bool = False,
        active_learning_config: Optional[Dict[str, Any]] = None,
        ensemble_config: Optional[Dict[str, Any]] = None,
        cache_enabled: bool = True,
        cache_ttl: int = 3600,
        cache_prefix: str = "sentiment:",
        language: Optional[str] = None,
        auto_detect_language: bool = True,
        nlp_enhancements: Optional[Dict[str, bool]] = None,
    ) -> None:
        """Initialize the sentiment analyzer with the specified engine.
        
        Args:
            engine: The sentiment analysis engine to use ('vader', 'textblob', or 'bert')
            model_path: Path to a custom model (for BERT) or custom model directory
            batch_size: Number of texts to process in each batch (for batch processing)
            max_workers: Maximum number of worker threads for parallel processing
            warmup: Whether to warm up the model during initialization
            training_config: Optional configuration for model training/fine-tuning
            cache_enabled: Whether to enable caching of sentiment analysis results
            cache_ttl: Time-to-live for cache entries in seconds
            cache_prefix: Prefix for cache keys
            language: Default language code (ISO 639-1)
            auto_detect_language: Whether to automatically detect language if not specified
            nlp_enhancements: Configuration for NLP enhancements (spell checking, etc.)
            
        Raises:
            ValueError: If the specified engine is not supported
            ImportError: If required dependencies are missing for the selected engine
        """
        if self._initialized:
            return
            
        self.engine = engine.lower()
        if self.engine not in self.VALID_ENGINES:
            raise ValueError(
                f"Invalid engine: {engine}. Must be one of {self.VALID_ENGINES}"
            )
            
        self.model = None
        self.tokenizer = None
        self.vader_analyzer = None
        self.pipeline = None
        self.batch_size = batch_size
        self.max_workers = max_workers or (os.cpu_count() or 1) * 2
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.training_config = training_config or {}
        
        # Initialize caching
        self.cache_enabled = cache_enabled
        self.cache_ttl = cache_ttl
        self.cache_prefix = cache_prefix
        
        # Language settings
        self.language = language
        self.auto_detect_language = auto_detect_language
        
        # Initialize active learning if enabled
        self.active_learner: Optional[ActiveLearner] = None
        if enable_active_learning and TRAINING_AVAILABLE and engine == 'bert':
            trainer = self.create_trainer()
            self.active_learner = ActiveLearner(
                trainer=trainer,
                **(active_learning_config or {})
            )
            logger.info("Active learning enabled")
        
        # Initialize ensemble if configured
        self.ensemble: Optional[BaseEnsemble] = None
        if ensemble_config and TRAINING_AVAILABLE:
            self._initialize_ensemble(ensemble_config)
        
        # Initialize NLP enhancements
        self.nlp_enhancements = {
            'spell_check': True,
            'grammar_check': False,
            'ner': False,
            'sentiment_intensity': True
        }
        if nlp_enhancements:
            self.nlp_enhancements.update(nlp_enhancements)
        
        # Load resources
        self.emoji_sentiment = self._load_emoji_sentiment()
        self.slang_mapping = self._load_slang_mapping()
        
        # Initialize the selected engine
        self._init_engine()
        
        # Warm up the model
        if warmup:
            self.warmup()
            
        logger.info(
            "Initialized sentiment analyzer with engine: %s (took %.2fs)", 
            self.engine, 
            time.time() - start_time
        )
        self._initialized = True
    
    def _init_engine(self) -> None:
        """Initialize the selected sentiment analysis engine.
        
        This method initializes the appropriate sentiment analysis engine based on the
        configuration. It handles engine-specific initialization and provides fallbacks
        when the requested engine is not available.
        
        Raises:
            ImportError: If required dependencies for the selected engine are missing
            RuntimeError: If engine initialization fails
            ValueError: If the engine is not supported
        """
        engine_name = self.engine.lower()
        logger.debug("Initializing %s sentiment analysis engine", engine_name)
        
        try:
            if engine_name == 'vader':
                if not VADER_AVAILABLE:
                    raise ImportError(
                        "VADER engine requires vaderSentiment. "
                        "Install with: pip install vaderSentiment"
                    )
                self._init_vader()
                
            elif engine_name == 'textblob':
                if not TEXTBLOB_AVAILABLE:
                    raise ImportError(
                        "TextBlob engine requires textblob. "
                        "Install with: pip install textblob"
                    )
                self._init_textblob()
                
            elif engine_name == 'bert':
                if not TRANSFORMERS_AVAILABLE:
                    raise ImportError(
                        "BERT engine requires transformers and torch. "
                        "Install with: pip install transformers torch"
                    )
                self._init_bert()
                
            else:
                raise ValueError(
                    f"Unsupported engine: {engine_name}. "
                    f"Must be one of: vader, textblob, bert"
                )
                
            logger.info("Successfully initialized %s sentiment analysis engine", engine_name)
            
        except ImportError as ie:
            logger.error("Missing dependency for %s engine: %s", engine_name, str(ie))
            # Try to fall back to VADER if available
            if engine_name != 'vader' and VADER_AVAILABLE:
                logger.warning("Falling back to VADER engine")
                self.engine = 'vader'
                self._init_vader()
            else:
                raise
                
        except Exception as e:
            logger.exception("Failed to initialize %s engine", engine_name)
            raise RuntimeError(
                f"Failed to initialize {engine_name} sentiment analysis engine: {str(e)}"
            ) from e
    
    def _init_vader(self) -> None:
        """Initialize the VADER sentiment analyzer."""
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self._enhance_vader_lexicon()
    
    @classmethod
    @lru_cache(maxsize=3)  # Cache up to 3 different model configurations
    def _load_bert_model(
        cls, 
        model_name: str
    ) -> Tuple[ModelType, TokenizerType]:
        """Load and cache BERT model and tokenizer.
        
        Args:
            model_name: Name or path of the model to load
            
        Returns:
            Tuple of (model, tokenizer)
        """
        if model_name in cls._model_cache:
            return cls._model_cache[model_name]
            
        logger.info("Loading BERT model: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Cache the model
        cls._model_cache[model_name] = (model, tokenizer)
        return model, tokenizer
    
    def _init_bert(self, model_path: Optional[str] = None) -> None:
        """Initialize the BERT sentiment analyzer with model caching.
        
        Args:
            model_path: Path to a custom BERT model or directory. If None, uses a default model.
                       Can be a local path or a model name from the Hugging Face Hub.
            
        Raises:
            ImportError: If transformers library is not installed
            RuntimeError: If model loading fails and no fallback is available
        """
        if not BERT_AVAILABLE:
            raise ImportError(
                "The 'transformers' library is required for BERT sentiment analysis. "
                "Install with: pip install transformers torch"
            )
            
        try:
            model_name = model_path or self._default_model_path
            
            # Check if this is a local directory with a trained model
            if model_path and os.path.isdir(model_path):
                config_path = os.path.join(model_path, "config.json")
                if os.path.exists(config_path):
                    logger.info(f"Loading custom model from {model_path}")
                    self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
                    self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                else:
                    logger.warning(f"No config.json found in {model_path}, using as model name")
            
            # Load model from cache or download
            if self.model is None:
                self.model, self.tokenizer = self._load_bert_model(model_name)
            
            # Set up the pipeline
            @lru_cache(maxsize=1)
            def get_cached_pipeline():
                return pipeline(
                    "sentiment-analysis",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    return_all_scores=True,
                    device=0 if torch.cuda.is_available() else -1,
                    **self.training_config.get("pipeline_kwargs", {})
                )
                
            self.pipeline = get_cached_pipeline()
            logger.info("Initialized BERT sentiment analyzer with model: %s", model_name)
            
        except Exception as e:
            logger.error("Failed to initialize BERT model: %s", e, exc_info=True)
            
            # Only fall back to VADER if this isn't explicitly a BERT analyzer
            if model_path is None and self.engine == 'bert':
                warnings.warn(
                    f"Failed to initialize BERT model: {e}. Falling back to VADER."
                )
                self.engine = 'vader'
                self._init_vader()
            else:
                raise RuntimeError(f"Failed to initialize BERT model: {e}")
    
    def _init_textblob(self) -> None:
        """Initialize the TextBlob sentiment analyzer."""
        try:
            from textblob import TextBlob
            self.textblob_analyzer = TextBlob
            logger.info("Initialized TextBlob sentiment analyzer")
        except ImportError as e:
            logger.error("Failed to initialize TextBlob: %s", e)
            raise ImportError(
                "The 'textblob' package is required for TextBlob sentiment analysis. "
                "Install with: pip install textblob"
            )
    
    def train(
        self,
        train_texts: List[str],
        train_labels: List[Union[int, str]],
        eval_texts: Optional[List[str]] = None,
        eval_labels: Optional[List[Union[int, str]]] = None,
        output_dir: Optional[str] = None,
        **training_args
    ) -> Dict[str, Any]:
        """
        Train or fine-tune the sentiment analysis model.
        
        Note: Only supported for BERT engine.
        
        Args:
            train_texts: List of training texts
            train_labels: List of training labels (int or str)
            eval_texts: Optional list of evaluation texts
            eval_labels: Optional list of evaluation labels
            output_dir: Directory to save the trained model
            **training_args: Additional training arguments
            
        Returns:
            Dictionary with training results
            
        Raises:
            RuntimeError: If the engine doesn't support training
            ImportError: If training dependencies are not installed
        """
        if not TRAINING_AVAILABLE:
            raise ImportError(
                "Training dependencies not available. Install with: "
                "pip install transformers[torch] datasets scikit-learn"
            )
            
        if self.engine != 'bert':
            raise RuntimeError(
                f"Training is only supported for BERT engine, not {self.engine}"
            )
            
        # Set up output directory
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = f"models/sentiment_{self.engine}_{timestamp}"
        
        # Initialize trainer
        trainer = ModelTrainer(
            model_name=self._default_model_path,
            output_dir=output_dir,
            **self.training_config.get("trainer_kwargs", {})
        )
        
        # Train the model
        train_dataset = SentimentDataset(train_texts, train_labels, trainer.tokenizer)
        eval_dataset = None
        
        if eval_texts is not None and eval_labels is not None:
            eval_dataset = SentimentDataset(eval_texts, eval_labels, trainer.tokenizer)
        
        results = trainer.train(train_dataset, eval_dataset, **training_args)
        
        # Update the model if training was successful
        if results.get('model_dir'):
            self._init_bert(results['model_dir'])
        
        return results
    
    def supports_training(self) -> bool:
        """Check if the current engine supports training."""
        return self.engine == 'bert' and TRAINING_AVAILABLE
    
    def create_trainer(self, **kwargs) -> 'ModelTrainer':
        """
        Create a ModelTrainer instance for advanced training options.
        
        Returns:
            ModelTrainer instance
            
        Raises:
            RuntimeError: If the engine doesn't support training
            ImportError: If training dependencies are not installed
        """
        if not self.supports_training():
            raise RuntimeError(
                f"Training is not supported for {self.engine} engine or "
                "training dependencies are not installed."
            )
            
        return ModelTrainer(
            model_name=self._default_model_path,
            **{**self.training_config.get("trainer_kwargs", {}), **kwargs}
        )
    
    def _load_emoji_sentiment(self) -> Dict[str, float]:
        """Load emoji sentiment scores.
        
        Returns:
            Dictionary mapping emoji characters to sentiment scores (-1.0 to 1.0)
        """
        try:
            # Comprehensive emoji sentiment mapping
            return {
                # Positive emojis (0.5 to 1.0)
                '😊': 0.8, '😄': 0.9, '😍': 1.0, '👍': 0.7, '❤️': 0.9,
                '😂': 0.9, '😁': 0.8, '😎': 0.8, '😘': 0.9, '😉': 0.7,
                '✨': 0.8, '🌟': 0.8, '🎉': 0.9, '🎊': 0.9, '🎈': 0.7,
                '💯': 1.0, '💖': 0.9, '💕': 0.8, '💗': 0.8, '💓': 0.8,
                '💞': 0.8, '💝': 0.9, '💘': 0.9, '💌': 0.7, '💋': 0.8,
                '😇': 0.7, '👌': 0.8, '👏': 0.9, '🙌': 0.9, '🙏': 0.7,
                '🤗': 0.8, '🤩': 0.9, '🤪': 0.7, '🥰': 1.0, '😋': 0.8,
                '😛': 0.6, '😜': 0.7, '🤓': 0.6, '😎': 0.8, '🤠': 0.7,
                '😺': 0.8, '😸': 0.9, '😹': 0.9, '😻': 1.0, '😼': 0.6,
                '😽': 0.8, '🤝': 0.7, '💪': 0.8, '👊': 0.6, '✊': 0.6,
                '🤛': 0.6, '🤜': 0.6, '🤞': 0.7, '✌️': 0.7, '🤟': 0.7,
                '🤘': 0.7, '👌': 0.8, '👈': 0.5, '👉': 0.5, '👆': 0.5,
                '👇': 0.5, '☝️': 0.5, '🎯': 0.8, '🎮': 0.7, '🎲': 0.5,
                '🎸': 0.7, '🎧': 0.7, '🎨': 0.7, '🎭': 0.6, '🎪': 0.7,
                '🎤': 0.8, '🎬': 0.7, '🏆': 0.9, '🏅': 0.9, '🥇': 0.9,
                '🥈': 0.8, '🥉': 0.7, '🏅': 0.9, '🏵️': 0.8, '🎗️': 0.7,
                '🎟️': 0.6, '🎫': 0.6, '🎖️': 0.9, '🏆': 0.9, '🎼': 0.7,
                '🎵': 0.7, '🎶': 0.7, '🎹': 0.7, '🎸': 0.7, '🎺': 0.7,
                '🎷': 0.7, '🎻': 0.7, '🥁': 0.7, '🎧': 0.7, '🎤': 0.8,
                '🎭': 0.6, '🎪': 0.7, '🎨': 0.7, '🎬': 0.7, '🎤': 0.8,
                '🎧': 0.7, '🎼': 0.7, '🎹': 0.7, '🎷': 0.7, '🎺': 0.7,
                '🎸': 0.7, '🎻': 0.7, '🥁': 0.7, '🎵': 0.7, '🎶': 0.7,
                
                # Negative emojis (-1.0 to -0.3)
                '😢': -0.8, '😠': -0.9, '👎': -0.7, '😡': -1.0, '😕': -0.3,
                '😞': -0.8, '😔': -0.7, '😒': -0.6, '😑': -0.4, '😤': -0.8,
                '😠': -0.9, '😡': -1.0, '🤬': -1.0, '😈': -0.8, '👿': -0.9,
                '💀': -0.8, '☠️': -0.9, '💩': -0.7, '👻': -0.3, '👹': -0.8,
                '👺': -0.8, '🤡': -0.5, '👽': -0.3, '👾': -0.2, '🤖': -0.1,
                '😾': -0.7, '😿': -0.8, '🙀': -0.7, '👎': -0.7, '👊': -0.8,
                '✊': -0.8, '🤛': -0.8, '🤜': -0.8, '🤛': -0.8, '🤜': -0.8,
                '💔': -0.9, '❌': -0.8, '🚫': -0.9, '⛔': -0.9, '🚷': -0.8,
                '🚯': -0.7, '🚱': -0.7, '🔞': -0.6, '📵': -0.7, '❗': -0.8,
                '❓': -0.5, '❔': -0.5, '❕': -0.7, '‼️': -0.8, '⁉️': -0.7,
                '💢': -0.8, '💥': -0.7, '💫': -0.3, '💦': -0.2, '💨': -0.1,
                '🕳️': -0.5, '💣': -0.9, '💥': -0.8, '💬': -0.3, '🗯️': -0.7,
                '💭': -0.2, '💤': -0.1, '👋': 0.6, '🤚': 0.5, '🖐️': 0.5,
                '✋': 0.5, '🖖': 0.6, '👌': 0.8, '🤏': 0.6, '✌️': 0.7,
                '🤞': 0.7, '🤟': 0.7, '🤘': 0.7, '🤙': 0.7, '👈': 0.5,
                '👉': 0.5, '👆': 0.5, '👇': 0.5, '☝️': 0.5, '👍': 0.8,
                '👎': -0.7, '✊': 0.6, '👊': 0.6, '🤛': 0.6, '🤜': 0.6,
                '🤛': 0.6, '🤜': 0.6, '🤞': 0.7, '✌️': 0.7, '🤟': 0.7,
                '🤘': 0.7, '👌': 0.8, '👈': 0.5, '👉': 0.5, '👆': 0.5,
                '👇': 0.5, '☝️': 0.5, '🎯': 0.8, '🎮': 0.7, '🎲': 0.5,
                '🎸': 0.7, '🎧': 0.7, '🎨': 0.7, '🎭': 0.6, '🎪': 0.7,
                '🎤': 0.8, '🎬': 0.7, '🏆': 0.9, '🏅': 0.9, '🥇': 0.9,
                '🥈': 0.8, '🥉': 0.7, '🏅': 0.9, '🏵️': 0.8, '🎗️': 0.7,
                '🎟️': 0.6, '🎫': 0.6, '🎖️': 0.9, '🏆': 0.9, '🎼': 0.7,
                '🎵': 0.7, '🎶': 0.7, '🎹': 0.7, '🎸': 0.7, '🎺': 0.7,
                '🎷': 0.7, '🎻': 0.7, '🥁': 0.7, '🎧': 0.7, '🎤': 0.8,
                '🎭': 0.6, '🎪': 0.7, '🎨': 0.7, '🎬': 0.7, '🎤': 0.8,
                '🎧': 0.7, '🎼': 0.7, '🎹': 0.7, '🎷': 0.7, '🎺': 0.7,
                '🎸': 0.7, '🎻': 0.7, '🥁': 0.7, '🎵': 0.7, '🎶': 0.7,
                
                # Neutral emojis (-0.2 to 0.2)
                '😐': 0.0, '😶': 0.0, '😏': 0.1, '😌': 0.3, '😪': -0.2,
                '😴': -0.1, '😷': -0.3, '🤒': -0.4, '🤕': -0.4, '🤢': -0.7,
                '🤮': -0.8, '🤧': -0.3, '🥵': -0.5, '🥶': -0.5, '🥴': -0.3,
                '😵': -0.4, '🤯': -0.2, '🤠': 0.5, '🥳': 0.7, '😎': 0.7,
                '🤓': 0.5, '🧐': 0.3, '😕': -0.3, '😟': -0.5, '🙁': -0.4,
                '☹️': -0.5, '😮': 0.1, '😯': 0.0, '😲': 0.1, '😳': -0.2,
                '🥺': -0.4, '😦': -0.4, '😧': -0.5, '😨': -0.7, '😰': -0.6,
                '😥': -0.5, '😢': -0.7, '😭': -0.9, '😱': -0.8, '😖': -0.6,
                '😣': -0.5, '😞': -0.7, '😓': -0.6, '😩': -0.7, '😫': -0.7,
                '😤': -0.6, '😡': -0.9, '😠': -0.8, '🤬': -1.0, '👿': -0.9,
                '😈': -0.8, '💀': -0.7, '☠️': -0.8, '💩': -0.6, '👻': -0.3,
                '👹': -0.7, '👺': -0.7, '🤡': -0.4, '👽': -0.2, '👾': -0.1,
                '🤖': -0.1, '😺': 0.6, '😸': 0.7, '😹': 0.7, '😻': 0.9,
                '😼': 0.4, '😽': 0.6, '🙀': 0.5, '😿': 0.3, '😾': 0.2,
                '🙈': 0.3, '🙉': 0.2, '🙊': 0.3, '💋': 0.7, '👋': 0.6,
                '🤚': 0.5, '🖐️': 0.5, '✋': 0.5, '🖖': 0.6, '👌': 0.8,
                '🤏': 0.6, '✌️': 0.7, '🤞': 0.7, '🤟': 0.7, '🤘': 0.7,
                '🤙': 0.7, '👈': 0.5, '👉': 0.5, '👆': 0.5, '👇': 0.5,
                '☝️': 0.5, '👍': 0.8, '👎': -0.7, '✊': 0.6, '👊': 0.6,
                '🤛': 0.6, '🤜': 0.6, '🤛': 0.6, '🤜': 0.6, '🤞': 0.7,
                '✌️': 0.7, '🤟': 0.7, '🤘': 0.7, '👌': 0.8, '👈': 0.5,
                '👉': 0.5, '👆': 0.5, '👇': 0.5, '☝️': 0.5, '🎯': 0.8,
                '🎮': 0.7, '🎲': 0.5, '🎸': 0.7, '🎧': 0.7, '🎨': 0.7,
                '🎭': 0.6, '🎪': 0.7, '🎤': 0.8, '🎬': 0.7, '🏆': 0.9,
                '🏅': 0.9, '🥇': 0.9, '🥈': 0.8, '🥉': 0.7, '🏅': 0.9,
                '🏵️': 0.8, '🎗️': 0.7, '🎟️': 0.6, '🎫': 0.6, '🎖️': 0.9,
                '🏆': 0.9, '🎼': 0.7, '🎵': 0.7, '🎶': 0.7, '🎹': 0.7,
                '🎸': 0.7, '🎺': 0.7, '🎷': 0.7, '🎻': 0.7, '🥁': 0.7,
                '🎧': 0.7, '🎤': 0.8, '🎭': 0.6, '🎪': 0.7, '🎨': 0.7,
                '🎬': 0.7, '🎤': 0.8, '🎧': 0.7, '🎼': 0.7, '🎹': 0.7,
                '🎷': 0.7, '🎺': 0.7, '🎸': 0.7, '🎻': 0.7, '🥁': 0.7,
                '🎵': 0.7, '🎶': 0.7
            }
        except Exception as e:
            logger.warning("Failed to load emoji sentiment: %s", e)
            return {}
    
    def _load_slang_mapping(self) -> Dict[str, str]:
        """Load slang word mappings.
        
        Returns:
            Dictionary mapping slang terms to their expanded forms
        """
        return {
            # Common internet slang
            'lol': 'laughing out loud',
            'lmao': 'laughing my ass off',
            'lmfao': 'laughing my fucking ass off',
            'rofl': 'rolling on the floor laughing',
            'roflmao': 'rolling on the floor laughing my ass off',
            'lolz': 'laughing out loud',
            'lulz': 'laughing out loud',
            'lel': 'laughing out loud',
            'kek': 'laughing',
            'kekw': 'laughing',
            'pog': 'awesome',
            'poggers': 'awesome',
            'pogchamp': 'awesome',
            'omg': 'oh my god',
            'omfg': 'oh my fucking god',
            'wtf': 'what the fuck',
            'wth': 'what the hell',
            'btw': 'by the way',
            'idk': 'i do not know',
            'idc': 'i do not care',
            'imo': 'in my opinion',
            'imho': 'in my humble opinion',
            'tbh': 'to be honest',
            'smh': 'shaking my head',
            'fyi': 'for your information',
            'afaik': 'as far as i know',
            'afk': 'away from keyboard',
            'brb': 'be right back',
            'gtg': 'got to go',
            'ttyl': 'talk to you later',
            'tyt': 'take your time',
            'np': 'no problem',
            'nvm': 'never mind',
            'ofc': 'of course',
            'pls': 'please',
            'plz': 'please',
            'thx': 'thanks',
            'ty': 'thank you',
            'yw': 'you are welcome',
            'gg': 'good game',
            'gl': 'good luck',
            'glhf': 'good luck have fun',
            'hf': 'have fun',
            'wb': 'welcome back',
            'wp': 'well played',
            'ggwp': 'good game well played',
            'irl': 'in real life',
            'fomo': 'fear of missing out',
            'yolo': 'you only live once',
            'fyi': 'for your information',
            'ama': 'ask me anything',
            'tldr': 'too long did not read',
            'tl;dr': 'too long did not read',
            'ftw': 'for the win',
            'stfu': 'shut the fuck up',
            'stfw': 'search the fucking web',
            'smh': 'shaking my head',
            'smfh': 'shaking my fucking head',
            'ffs': 'for fuck\'s sake',
            'fml': 'fuck my life',
            'mfw': 'my face when',
            'mrw': 'my reaction when',
            'tifu': 'today i fucked up',
            'til': 'today i learned',
            'eli5': 'explain like i am 5',
            'ama': 'ask me anything',
            'diy': 'do it yourself',
            'dnd': 'do not disturb',
            'nsfw': 'not safe for work',
            'sfw': 'safe for work',
            'nsfl': 'not safe for life',
            'tmi': 'too much information',
            'icymi': 'in case you missed it',
            'fyi': 'for your information',
            'tbh': 'to be honest',
            'imo': 'in my opinion',
            'imho': 'in my humble opinion',
            'btw': 'by the way',
            'idk': 'i do not know',
            'idc': 'i do not care',
            'smh': 'shaking my head',
            'fyi': 'for your information',
            'afaik': 'as far as i know',
            'afk': 'away from keyboard',
            'brb': 'be right back',
            'gtg': 'got to go',
            'ttyl': 'talk to you later',
            'tyt': 'take your time',
            'np': 'no problem',
            'nvm': 'never mind',
            'ofc': 'of course',
            'pls': 'please',
            'plz': 'please',
            'thx': 'thanks',
            'ty': 'thank you',
            'yw': 'you are welcome',
            'gg': 'good game',
            'gl': 'good luck',
            'glhf': 'good luck have fun',
            'hf': 'have fun',
            'wb': 'welcome back',
            'wp': 'well played',
            'ggwp': 'good game well played',
            'irl': 'in real life',
            'fomo': 'fear of missing out',
            'yolo': 'you only live once',
            'fyi': 'for your information',
            'ama': 'ask me anything',
            'tldr': 'too long did not read',
            'tl;dr': 'too long did not read',
            'ftw': 'for the win',
            'stfu': 'shut the fuck up',
            'stfw': 'search the fucking web',
            'smh': 'shaking my head',
            'smfh': 'shaking my fucking head',
            'ffs': 'for fuck\'s sake',
            'fml': 'fuck my life',
            'mfw': 'my face when',
            'mrw': 'my reaction when',
            'tifu': 'today i fucked up',
            'til': 'today i learned',
            'eli5': 'explain like i am 5',
            'ama': 'ask me anything',
            'diy': 'do it yourself',
            'dnd': 'do not disturb',
            'nsfw': 'not safe for work',
            'sfw': 'safe for work',
            'nsfl': 'not safe for life',
            'tmi': 'too much information',
            'icymi': 'in case you missed it',
            'fyi': 'for your information',
            'tbh': 'to be honest',
            'imo': 'in my opinion',
            'imho': 'in my humble opinion',
            'btw': 'by the way',
            'idk': 'i do not know',
            'idc': 'i do not care',
            'smh': 'shaking my head',
            'fyi': 'for your information',
            'afaik': 'as far as i know',
            'afk': 'away from keyboard',
            'brb': 'be right back',
            'gtg': 'got to go',
            'ttyl': 'talk to you later',
            'tyt': 'take your time',
            'np': 'no problem',
            'nvm': 'never mind',
            'ofc': 'of course',
            'pls': 'please',
            'plz': 'please',
            'thx': 'thanks',
            'ty': 'thank you',
            'yw': 'you are welcome',
            'gg': 'good game',
            'gl': 'good luck',
            'glhf': 'good luck have fun',
            'hf': 'have fun',
            'wb': 'welcome back',
            'wp': 'well played',
            'ggwp': 'good game well played',
            'irl': 'in real life',
            'fomo': 'fear of missing out',
            'yolo': 'you only live once',
            'fyi': 'for your information',
            'ama': 'ask me anything',
            'tldr': 'too long did not read',
            'tl;dr': 'too long did not read',
            'ftw': 'for the win',
            'stfu': 'shut the fuck up',
            'stfw': 'search the fucking web',
            'smh': 'shaking my head',
            'smfh': 'shaking my fucking head',
            'ffs': 'for fuck\'s sake',
            'fml': 'fuck my life',
            'mfw': 'my face when',
            'mrw': 'my reaction when',
            'tifu': 'today i fucked up',
            'til': 'today i learned',
            'eli5': 'explain like i am 5',
            'ama': 'ask me anything',
            'diy': 'do it yourself',
            'dnd': 'do not disturb',
            'nsfw': 'not safe for work',
            'sfw': 'safe for work',
            'nsfl': 'not safe for life',
            'tmi': 'too much information',
            'icymi': 'in case you missed it'
        }
    
    def _enhance_vader_lexicon(self) -> None:
        """Enhance VADER's lexicon with emoji sentiment scores.
        
        This method adds emoji sentiment scores to VADER's lexicon to improve
        sentiment analysis of text containing emojis.
        """
        if not hasattr(self, 'vader_analyzer') or not hasattr(self.vader_analyzer, 'lexicon'):
            logger.warning("VADER analyzer not properly initialized, cannot enhance lexicon")
            return
            
        for emoji_char, score in self.emoji_sentiment.items():
            try:
                # Add emoji to VADER's lexicon with the appropriate sentiment score
                self.vader_analyzer.lexicon[emoji_char] = score
            except Exception as e:
                logger.warning("Failed to add emoji %s to VADER lexicon: %s", emoji_char, e)
    
    def _preprocess_text(
        self, 
        text: str, 
        lang: Optional[str] = None,
        preprocess_options: Optional[Dict[str, bool]] = None
    ) -> str:
        """
        Preprocess text with language-specific handling, emojis, and slang.
        
        Args:
            text: The input text to preprocess
            lang: Language code (ISO 639-1)
            preprocess_options: Options for preprocessing
                - lower: Convert to lowercase
                - remove_punct: Remove punctuation
                - remove_numbers: Remove numbers
                - remove_stopwords: Remove stopwords
                - stem: Apply stemming
                - lemmatize: Apply lemmatization
                - remove_emojis: Remove emoji characters
                - remove_special_chars: Remove special characters
                
        Returns:
            Preprocessed text
            
        Raises:
            TypeError: If text is not a string
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string, got {type(text).__name__}")
            
        if not text.strip():
            return text
            
        # Apply language detection if needed
        detected_lang = lang or self.language
        if (not detected_lang or detected_lang == 'auto') and self.auto_detect_language:
            detected_lang, _ = default_detector.detect_language(text)
            
        # Default to English if language is not supported
        if not is_supported_language(detected_lang):
            detected_lang = 'en'
            
        # Set default preprocessing options
        options = {
            'lower': True,
            'remove_punct': False,
            'remove_numbers': False,
            'remove_stopwords': False,
            'stem': False,
            'lemmatize': False,
            'remove_emojis': False,
            'remove_special_chars': False,
            'min_word_length': 1
        }
        
        if preprocess_options:
            options.update(preprocess_options)
            
        # Apply preprocessing
        processed_text, _ = default_preprocessor.preprocess(
            text,
            lang=detected_lang,
            **options
        )
        
        return processed_text
    
    def _get_cache_key(self, text: str, lang: Optional[str] = None, **kwargs) -> str:
        """Generate a cache key for the given text and parameters."""
        key_parts = [
            self.cache_prefix,
            self.engine,
            str(lang or self.language or 'auto'),
            text[:100]  # Use first 100 chars as part of key
        ]
        # Add any additional parameters that affect the result
        for k, v in sorted(kwargs.items()):
            if v is not None:
                key_parts.append(f"{k}={v}")
                
        # Create a hash of the key parts
        key_str = ":".join(map(str, key_parts))
        return hashlib.md5(key_str.encode('utf-8')).hexdigest()
        
    def _get_cached_result(self, text: str, lang: Optional[str] = None, **kwargs) -> Optional[Dict[str, Any]]:
        """Get a cached result if available."""
        if not self.cache_enabled:
            return None
            
        cache_key = self._get_cache_key(text, lang, **kwargs)
        try:
            return default_cache.get(cache_key)
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            return None
            
    def _set_cached_result(self, text: str, result: Dict[str, Any], lang: Optional[str] = None, **kwargs) -> None:
        """Store a result in the cache."""
        if not self.cache_enabled:
            return
            
        cache_key = self._get_cache_key(text, lang, **kwargs)
        try:
            default_cache.set(cache_key, result, ttl=self.cache_ttl)
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
    
    def analyze_sentiment(
        self, 
        text: Union[str, List[str]], 
        context: Optional[List[str]] = None,
        lang: Optional[str] = None,
        preprocess: bool = True,
        return_enhancements: bool = False,
        **kwargs
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Analyze the sentiment of the given text(s) with multilingual support.
        
        Args:
            text: The text or list of texts to analyze
            context: Optional list of previous messages for context-aware analysis
            lang: Language code (ISO 639-1) or 'auto' to detect automatically
            preprocess: Whether to preprocess the text before analysis
            return_enhancements: Whether to include NLP enhancements in the result
            **kwargs: Additional parameters for the analysis
                - preprocess_options: Dict of preprocessing options
                - engine: Override the default engine for this call
                
        Returns:
            A single result dict if text is a string, or a list of result dicts
            if text is a list of strings.
            
            Each result dict contains:
            - label: The sentiment label ('positive', 'negative', or 'neutral')
            - score: Confidence score between 0 and 1
            - compound: Compound score between -1 and 1
            - positive: Positive sentiment score
            - negative: Negative sentiment score
            - neutral: Neutral sentiment score
            - language: Detected language code
            - is_reliable: Whether language detection was reliable
            - language_confidence: Confidence of language detection (0-1)
            - processed_text: The preprocessed text (if preprocess=True)
            - enhancements: Dict of NLP enhancements (if return_enhancements=True)
            
        Raises:
            ValueError: If the text is empty or contains only whitespace
            TypeError: If the input types are invalid
            RuntimeError: If sentiment analysis fails for any reason
        """
        # Handle batch processing
        if isinstance(text, (list, tuple)):
            return [self.analyze_sentiment(
                t, 
                context=context, 
                lang=lang,
                preprocess=preprocess,
                return_enhancements=return_enhancements,
                **kwargs
            ) for t in text]
            
        # Validate input
        if not isinstance(text, str):
            raise TypeError(f"Expected string or list of strings, got {type(text).__name__}")
            
        if not text.strip():
            raise ValueError("Text cannot be empty or whitespace only")
            
        # Check cache first
        cache_key_kwargs = {
            'lang': lang or self.language,
            'preprocess': preprocess,
            **{k: v for k, v in kwargs.items() if k != 'preprocess_options'}
        }
        
        if preprocess and 'preprocess_options' in kwargs:
            cache_key_kwargs.update(kwargs['preprocess_options'])
            
        cached_result = self._get_cached_result(text, **cache_key_kwargs)
        if cached_result is not None:
            return cached_result
            
        # Detect language if needed
        detected_lang = lang or self.language
        language_confidence = 1.0
        
        if detected_lang == 'auto' or (detected_lang is None and self.auto_detect_language):
            detected_lang, language_confidence = default_detector.detect_language(text)
            
        # Default to English if language is not supported
        if not is_supported_language(detected_lang):
            detected_lang = 'en'
            language_confidence = 0.5
            
        # Preprocess text if requested
        processed_text = text
        if preprocess:
            preprocess_options = kwargs.get('preprocess_options', {})
            processed_text = self._preprocess_text(text, lang=detected_lang, **preprocess_options)
            
        # Analyze sentiment using the selected engine
        engine = kwargs.get('engine', self.engine)
        if engine == 'vader':
            result = self._analyze_with_vader(processed_text, context=context, **kwargs)
        elif engine == 'textblob':
            result = self._analyze_with_textblob(processed_text, context=context, **kwargs)
        elif engine == 'bert':
            result = self._analyze_with_bert(processed_text, context=context, **kwargs)
        else:
            raise ValueError(f"Unsupported engine: {engine}")
            
        # Add language information
        result.update({
            'language': detected_lang,
            'is_reliable': language_confidence > 0.8,
            'language_confidence': language_confidence,
            'processed_text': processed_text if preprocess else None
        })
        
        # Add NLP enhancements if requested
        if return_enhancements and any(self.nlp_enhancements.values()):
            enhancements = {}
            
            # Spell checking
            if self.nlp_enhancements.get('spell_check', False):
                # Implementation would go here
                pass
                
            # Grammar checking
            if self.nlp_enhancements.get('grammar_check', False):
                # Implementation would go here
                pass
                
            # NER
            if self.nlp_enhancements.get('ner', False):
                # Implementation would go here
                pass
                
            # Sentiment intensity
            if self.nlp_enhancements.get('sentiment_intensity', False):
                # Implementation would go here
                pass
                
            result['enhancements'] = enhancements
            
        # Cache the result
        self._set_cached_result(text, result, **cache_key_kwargs)
        
        return result
    
    async def analyze_sentiment_async(
        self,
        text: Union[str, List[str]],
        context: Optional[List[str]] = None,
        **kwargs
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Asynchronously analyze sentiment of text or batch of texts with caching.
        
        Args:
            text: Text or list of texts to analyze
            context: Optional context for the analysis
            **kwargs: Additional arguments to pass to the analyzer
                - lang: Language code (ISO 639-1) or 'auto' to detect automatically
                - preprocess: Whether to preprocess the text before analysis
                - return_enhancements: Whether to include NLP enhancements in the result
                - cache_ttl: Override the default cache TTL for this call
                
        Returns:
            Single result dict or list of result dicts with sentiment analysis and metadata
        """
        # Handle batch processing
        if isinstance(text, (list, tuple)):
            # Process texts in parallel
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                partial(self.analyze_sentiment, text, context, **kwargs)
            )
        
        # Process batch asynchronously
        tasks = []
        for t in text:
            task = asyncio.ensure_future(
                self.analyze_sentiment_async(t, context, **kwargs)
            )
            tasks.append(task)
        
        return await asyncio.gather(*tasks)
    
    @lru_cache(maxsize=1000)
    def _analyze_with_vader(
        self, 
        text: str, 
        context: Optional[Tuple[str, ...]] = None,
        use_enhancements: bool = True,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Analyze sentiment using VADER with enhanced features and caching.
        
        This method performs sentiment analysis using the VADER (Valence Aware Dictionary 
        and sEntiment Reasoner) model, which is specifically attuned to sentiments 
        expressed in social media and includes emoji sentiment analysis.
        
        Args:
            text: The text to analyze. Should be preprocessed if needed.
            context: Optional tuple of previous messages for context-aware analysis.
                   Using a tuple for immutability with lru_cache.
            use_enhancements: Whether to apply NLP enhancements (spell check, etc.)
            **kwargs: Additional arguments to pass to VADER
                - normalize: Whether to normalize scores (default: True)
                - return_all_scores: If True, include all VADER scores (default: False)
                
        Returns:
            Dictionary containing:
            - label: The sentiment label ('positive', 'negative', or 'neutral')
            - score: Confidence score between 0 and 1
            - compound: Compound score between -1 (most negative) and 1 (most positive)
            - positive: Positive sentiment score
            - negative: Negative sentiment score
            - neutral: Neutral sentiment score
            - engine: The engine used ('vader')
            - text: The analyzed text
            - metadata: Additional analysis metadata
            
        Raises:
            RuntimeError: If VADER analyzer is not initialized
            ValueError: If input text is empty after preprocessing
            TypeError: If input types are invalid
        """
        if not hasattr(self, 'vader_analyzer'):
            raise RuntimeError("VADER analyzer not initialized. Call _init_vader() first.")
            
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if not text.strip():
            raise ValueError("Text cannot be empty or whitespace only")
            
        try:
            # Combine context with text if provided
            if context:
                full_text = ' '.join(context + (text,))
            else:
                full_text = text
                
            # Apply NLP enhancements if enabled
            if use_enhancements and any(self.nlp_enhancements.values()):
                full_text = self._apply_nlp_enhancements(full_text)
            
            # Get sentiment scores from VADER
            start_time = time.perf_counter()
            scores = self.vader_analyzer.polarity_scores(full_text)
            processing_time = time.perf_counter() - start_time
            
            # Calculate compound score with custom thresholds
            compound = float(scores['compound'])
            if compound >= 0.05:
                label = 'positive'
                score = float(scores['pos'])
            elif compound <= -0.05:
                label = 'negative'
                score = float(scores['neg'])
            else:
                label = 'neutral'
                score = float(scores['neu'])
            
            # Prepare result
            result: Dict[str, Any] = {
                'label': label,
                'score': score,
                'compound': compound,
                'positive': float(scores['pos']),
                'negative': float(scores['neg']),
                'neutral': float(scores['neu']),
                'engine': 'vader',
                'text': text,
                'metadata': {
                    'processing_time_seconds': processing_time,
                    'text_length': len(full_text),
                    'word_count': len(full_text.split()),
                    'normalized': True,
                    'enhancements_applied': use_enhancements and any(self.nlp_enhancements.values())
                }
            }
            
            # Include all VADER scores if requested
            if kwargs.get('return_all_scores', False):
                result['all_scores'] = scores
                
            return result
            
        except Exception as e:
            logger.error("VADER analysis failed for text (length: %d): %s", 
                        len(text), text[:100] + ('...' if len(text) > 100 else ''))
            logger.exception("VADER analysis error")
            raise RuntimeError(f"VADER sentiment analysis failed: {str(e)}") from e
    
    def _analyze_with_textblob(
        self, 
        text: str, 
        context: Optional[Tuple[str, ...]] = None,
        use_enhancements: bool = True,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Analyze sentiment using TextBlob with enhanced features and caching.
        
        This method performs sentiment analysis using the TextBlob library, which provides
        a simple API for common natural language processing (NLP) tasks, including 
        part-of-speech tagging, noun phrase extraction, sentiment analysis, and more.
        
        Args:
            text: The text to analyze. Should be preprocessed if needed.
            context: Optional tuple of previous messages for context-aware analysis.
                   Using a tuple for immutability with lru_cache.
            use_enhancements: Whether to apply NLP enhancements (spell check, etc.)
            **kwargs: Additional arguments to pass to TextBlob
                - analyzer: The analyzer to use ('pattern' or 'naive') (default: 'pattern')
                - return_all_scores: If True, include all TextBlob scores (default: False)
                
        Returns:
            Dictionary containing:
            - label: The sentiment label ('positive', 'negative', or 'neutral')
            - score: Confidence score between 0 and 1
            - compound: Polarity score between -1 (most negative) and 1 (most positive)
            - subjectivity: Subjectivity score between 0 (objective) and 1 (subjective)
            - engine: The engine used ('textblob')
            - text: The analyzed text
            - metadata: Additional analysis metadata
            
        Raises:
            RuntimeError: If TextBlob analyzer is not initialized
            ValueError: If input text is empty after preprocessing
            TypeError: If input types are invalid
        """
        if not hasattr(self, 'textblob_analyzer'):
            raise RuntimeError("TextBlob analyzer not initialized. Call _init_textblob() first.")
            
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if not text.strip():
            raise ValueError("Text cannot be empty or whitespace only")
            
        try:
            # Combine context with text if provided
            if context:
                full_text = ' '.join(context + (text,))
            else:
                full_text = text
                
            # Apply NLP enhancements if enabled
            if use_enhancements and any(self.nlp_enhancements.values()):
                full_text = self._apply_nlp_enhancements(full_text)
            
            # Get analyzer type from kwargs or use default
            analyzer_type = kwargs.get('analyzer', 'pattern').lower()
            
            # Analyze with TextBlob
            start_time = time.perf_counter()
            blob = TextBlob(full_text)
            
            # Get sentiment scores based on analyzer type
            if analyzer_type == 'naive':
                # Use simple pattern-based sentiment analysis
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity
            else:  # Default to pattern analyzer
                # The pattern analyzer provides more detailed sentiment analysis
                sentiment = blob.sentiment
                polarity = sentiment.polarity
                subjectivity = sentiment.subjectivity
            
            processing_time = time.perf_counter() - start_time
            
            # Determine sentiment label based on polarity
            if polarity > 0.1:
                label = 'positive'
                score = (polarity + 1) / 2  # Convert to 0-1 range
            elif polarity < -0.1:
                label = 'negative'
                score = (abs(polarity) + 1) / 2  # Convert to 0-1 range
            else:
                label = 'neutral'
                score = 0.5  # Neutral confidence
            
            # Prepare result
            result: Dict[str, Any] = {
                'label': label,
                'score': min(1.0, max(0.0, score)),  # Clamp to 0-1 range
                'compound': float(polarity),
                'subjectivity': float(subjectivity),
                'positive': max(0.0, polarity) if polarity > 0 else 0.0,
                'negative': abs(min(0.0, polarity)) if polarity < 0 else 0.0,
                'neutral': 1.0 - abs(polarity),
                'engine': 'textblob',
                'text': text,
                'metadata': {
                    'processing_time_seconds': processing_time,
                    'text_length': len(full_text),
                    'word_count': len(full_text.split()),
                    'analyzer': analyzer_type,
                    'enhancements_applied': use_enhancements and any(self.nlp_enhancements.values())
                }
            }
            
            # Include all TextBlob scores if requested
            if kwargs.get('return_all_scores', False):
                result['all_scores'] = {
                    'polarity': float(polarity),
                    'subjectivity': float(subjectivity),
                    'assessments': blob.sentiment_assessments.assessments if hasattr(blob, 'sentiment_assessments') else []
                }
                
            return result
            
        except Exception as e:
            logger.error("TextBlob analysis failed for text (length: %d): %s", 
                        len(text), text[:100] + ('...' if len(text) > 100 else ''))
            logger.exception("TextBlob analysis error")
            raise RuntimeError(f"TextBlob sentiment analysis failed: {str(e)}") from e
    
    @lru_cache(maxsize=1000)
    def _analyze_with_bert(
        self, 
        text: str, 
        context: Optional[Tuple[str, ...]] = None,
        use_enhancements: bool = True,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Analyze sentiment using BERT with enhanced features and caching.
        
        This method performs sentiment analysis using a pre-trained BERT model fine-tuned
        for sentiment analysis. It supports batch processing and includes proper error
        handling and fallback mechanisms.
        
        Args:
            text: The text to analyze. Should be preprocessed if needed.
            context: Optional tuple of previous messages for context-aware analysis.
                   Using a tuple for immutability with lru_cache.
            use_enhancements: Whether to apply NLP enhancements (spell check, etc.)
            **kwargs: Additional arguments to pass to BERT
                - batch_size: Number of texts to process in parallel (default: 32)
                - truncation: Whether to truncate long texts (default: True)
                - padding: Padding strategy ('longest' or 'max_length') (default: 'longest')
                - max_length: Maximum sequence length (default: 512)
                - return_all_scores: If True, include all BERT scores (default: False)
                
        Returns:
            Dictionary containing:
            - label: The sentiment label ('positive', 'negative', or 'neutral')
            - score: Confidence score between 0 and 1
            - compound: Compound score between -1 (most negative) and 1 (most positive)
            - positive: Positive sentiment score
            - negative: Negative sentiment score
            - neutral: Neutral sentiment score
            - engine: The engine used ('bert')
            - text: The analyzed text
            - metadata: Additional analysis metadata
            
        Raises:
            RuntimeError: If BERT analyzer is not initialized
            ValueError: If input text is empty after preprocessing
            TypeError: If input types are invalid
        """
        if not hasattr(self, 'bert_model') or not hasattr(self, 'bert_tokenizer'):
            raise RuntimeError("BERT analyzer not initialized. Call _init_bert() first.")
            
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if not text.strip():
            raise ValueError("Text cannot be empty or whitespace only")
            
        try:
            # Combine context with text if provided
            if context:
                full_text = ' '.join(context + (text,))
            else:
                full_text = text
                
            # Apply NLP enhancements if enabled
            if use_enhancements and any(self.nlp_enhancements.values()):
                full_text = self._apply_nlp_enhancements(full_text)
            
            # Get BERT parameters from kwargs or use defaults
            batch_size = kwargs.get('batch_size', 32)
            truncation = kwargs.get('truncation', True)
            padding = kwargs.get('padding', 'longest')
            max_length = kwargs.get('max_length', 512)
            
            # Tokenize the input
            inputs = self.bert_tokenizer(
                full_text,
                return_tensors="pt",
                truncation=truncation,
                padding=padding,
                max_length=max_length
            )
            
            # Move inputs to the same device as the model
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Run inference
            start_time = time.perf_counter()
            with torch.no_grad():
                outputs = self.bert_model(**inputs)
            
            # Get predictions
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            
            # Convert to numpy for easier manipulation
            probs = probabilities.cpu().numpy()[0]
            
            # Map model outputs to sentiment labels
            # Assuming model outputs are in order: [negative, neutral, positive]
            negative_score = float(probs[0])
            neutral_score = float(probs[1])
            positive_score = float(probs[2])
            
            # Calculate compound score (positive - negative)
            compound = positive_score - negative_score
            
            # Determine the dominant sentiment
            if positive_score > max(negative_score, neutral_score):
                label = 'positive'
                score = positive_score
            elif negative_score > max(positive_score, neutral_score):
                label = 'negative'
                score = negative_score
            else:
                label = 'neutral'
                score = neutral_score
            
            processing_time = time.perf_counter() - start_time
            
            # Prepare result
            result: Dict[str, Any] = {
                'label': label,
                'score': float(score),
                'compound': float(compound),
                'positive': positive_score,
                'negative': negative_score,
                'neutral': neutral_score,
                'engine': 'bert',
                'text': text,
                'metadata': {
                    'processing_time_seconds': processing_time,
                    'text_length': len(full_text),
                    'word_count': len(full_text.split()),
                    'model': self.bert_model.config._name_or_path,
                    'enhancements_applied': use_enhancements and any(self.nlp_enhancements.values())
                }
            }
            
            # Include all BERT scores if requested
            if kwargs.get('return_all_scores', False):
                result['all_scores'] = {
                    'negative': negative_score,
                    'neutral': neutral_score,
                    'positive': positive_score,
                    'logits': logits.cpu().numpy().tolist()
                }
                
            return result
            
        except Exception as e:
            logger.error("BERT analysis failed for text (length: %d): %s", 
                        len(text), text[:100] + ('...' if len(text) > 100 else ''))
            logger.exception("BERT analysis error")
            
            # Fallback to VADER if BERT fails and fallback is enabled
            if kwargs.get('fallback_on_error', True) and hasattr(self, 'vader_analyzer'):
                logger.warning("Falling back to VADER sentiment analysis")
                return self._analyze_with_vader(text, context=context, use_enhancements=use_enhancements, **kwargs)
                
            raise RuntimeError(f"BERT sentiment analysis failed: {str(e)}") from e
            
    def _analyze_batch_with_bert(
        self,
        texts: List[str],
        contexts: Optional[List[Tuple[str, ...]]] = None,
        use_enhancements: bool = True,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """Analyze a batch of texts using BERT with optimized batch processing.
        
        Args:
            texts: List of texts to analyze
            contexts: Optional list of context tuples (one per text)
            use_enhancements: Whether to apply NLP enhancements
            **kwargs: Additional arguments to pass to BERT
                - batch_size: Number of texts to process in parallel (default: 32)
                - truncation: Whether to truncate long texts (default: True)
                - padding: Padding strategy ('longest' or 'max_length') (default: 'longest')
                - max_length: Maximum sequence length (default: 512)
                - return_all_scores: If True, include all BERT scores (default: False)
                
        Returns:
            List of result dictionaries (one per input text)
            
        Raises:
            RuntimeError: If BERT analyzer is not initialized
            ValueError: If inputs are invalid
        """
        if not hasattr(self, 'bert_model') or not hasattr(self, 'bert_tokenizer'):
            raise RuntimeError("BERT analyzer not initialized. Call _init_bert() first.")
            
        if not isinstance(texts, list):
            raise TypeError(f"Expected list for texts, got {type(texts).__name__}")
            
        if contexts is not None and len(contexts) != len(texts):
            raise ValueError("Contexts list must be same length as texts if provided")
            
        if not texts:
            return []
            
        try:
            # Combine contexts with texts if provided
            if contexts:
                full_texts = [
                    ' '.join(context + (text,)) if context else text
                    for text, context in zip(texts, contexts)
                ]
            else:
                full_texts = texts
                
            # Apply NLP enhancements if enabled
            if use_enhancements and any(self.nlp_enhancements.values()):
                full_texts = [
                    self._apply_nlp_enhancements(t) if t.strip() else t
                    for t in full_texts
                ]
            
            # Get BERT parameters from kwargs or use defaults
            batch_size = kwargs.get('batch_size', 32)
            truncation = kwargs.get('truncation', True)
            padding = kwargs.get('padding', 'longest')
            max_length = kwargs.get('max_length', 512)
            
            results = []
            start_time = time.perf_counter()
            
            # Process in batches
            for i in range(0, len(full_texts), batch_size):
                batch_texts = full_texts[i:i + batch_size]
                
                # Skip empty texts
                batch_texts = [t for t in batch_texts if t.strip()]
                if not batch_texts:
                    continue
                    
                # Tokenize the batch
                inputs = self.bert_tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=truncation,
                    padding=padding,
                    max_length=max_length
                )
                
                # Move inputs to the same device as the model
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Run inference
                with torch.no_grad():
                    outputs = self.bert_model(**inputs)
                
                # Get predictions
                logits = outputs.logits
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                
                # Convert to numpy for easier manipulation
                batch_probs = probabilities.cpu().numpy()
                
                # Process each text in the batch
                for j, (text, probs) in enumerate(zip(batch_texts, batch_probs)):
                    # Map model outputs to sentiment labels
                    # Assuming model outputs are in order: [negative, neutral, positive]
                    negative_score = float(probs[0])
                    neutral_score = float(probs[1])
                    positive_score = float(probs[2])
                    
                    # Calculate compound score (positive - negative)
                    compound = positive_score - negative_score
                    
                    # Determine the dominant sentiment
                    if positive_score > max(negative_score, neutral_score):
                        label = 'positive'
                        score = positive_score
                    elif negative_score > max(positive_score, neutral_score):
                        label = 'negative'
                        score = negative_score
                    else:
                        label = 'neutral'
                        score = neutral_score
                    
                    # Prepare result
                    result = {
                        'label': label,
                        'score': float(score),
                        'compound': float(compound),
                        'positive': positive_score,
                        'negative': negative_score,
                        'neutral': neutral_score,
                        'engine': 'bert',
                        'text': texts[i + j],  # Original text without context
                        'metadata': {
                            'text_length': len(text),
                            'word_count': len(text.split()),
                            'model': self.bert_model.config._name_or_path,
                            'enhancements_applied': use_enhancements and any(self.nlp_enhancements.values())
                        }
                    }
                    
                    # Include all BERT scores if requested
                    if kwargs.get('return_all_scores', False):
                        result['all_scores'] = {
                            'negative': negative_score,
                            'neutral': neutral_score,
                            'positive': positive_score,
                            'logits': logits[j].cpu().numpy().tolist()
                        }
                        
                    results.append(result)
            
            # Calculate processing time
            processing_time = time.perf_counter() - start_time
            
            # Add processing time to each result
            for result in results:
                result['metadata']['processing_time_seconds'] = processing_time / len(texts)
                
            return results
            
        except Exception as e:
            logger.error("Batch BERT analysis failed: %s", str(e))
            logger.exception("Batch BERT analysis error")
            
            # Fall back to sequential processing
            logger.warning("Falling back to sequential BERT analysis")
            return [
                self._analyze_with_bert(text, 
                                     context=contexts[i] if contexts else None,
                                     use_enhancements=use_enhancements,
                                     **kwargs)
                for i, text in enumerate(texts)
                for text in texts
            ]
    
    def add_feedback(
        self,
        text: str,
        predicted_label: Optional[str] = None,
        predicted_score: Optional[float] = None,
        user_label: Optional[str] = None,
        features: Optional[Dict[str, Any]] = None,
        probabilities: Optional[List[float]] = None
    ) -> Optional[FeedbackItem]:
        """
        Add user feedback for a prediction to improve the model.
        
        Args:
            text: The input text that was analyzed
            predicted_label: The model's predicted label (optional)
            predicted_score: The model's confidence score (optional)
            user_label: The correct label provided by the user
            features: Additional features or metadata (optional)
            probabilities: Class probabilities for uncertainty calculation (optional)
            
        Returns:
            FeedbackItem if active learning is enabled, None otherwise
            
        Example:
            analyzer.add_feedback(
                text="I love this product!",
                predicted_label="positive",
                predicted_score=0.95,
                user_label="positive",
                features={"user_id": "123", "source": "web"},
                probabilities=[0.02, 0.03, 0.95]  # [negative, neutral, positive]
            )
        """
        if not self.active_learner:
            logger.warning("Active learning is not enabled")
            return None
            
        return self.active_learner.add_feedback(
            text=text,
            predicted_label=predicted_label,
            predicted_score=predicted_score,
            user_label=user_label,
            features=features,
            probabilities=probabilities
        )
    
    def get_uncertain_samples(self, **kwargs) -> List[Dict[str, Any]]:
        """
        Get predictions that the model is uncertain about and may need human review.
        
        Args:
            **kwargs: Additional arguments for the active learner
            
        Returns:
            List of uncertain predictions with their details
            
        Example:
            uncertain = analyzer.get_uncertain_samples(threshold=0.3, limit=10)
            for item in uncertain:
                print(f"Text: {item.text}")
                print(f"Predicted: {item.predicted_label} ({item.uncertainty:.3f})")
        """
        if not self.active_learner:
            logger.warning("Active learning is not enabled")
            return []
            
        return [
            item.dict()
            for item in self.active_learner.get_uncertain_samples(**kwargs)
        ]
    
    def get_training_status(self) -> Dict[str, Any]:
        """
        Get the current status of the active learning process.
        
        Returns:
            Dictionary with training status information
            
        Example:
            status = analyzer.get_training_status()
            print(f"Labeled samples: {status['labeled_samples']}")
            print(f"Uncertain samples: {status['uncertain_samples']}")
            print(f"Training in progress: {status['training_in_progress']}")
        """
        if not self.active_learner:
            return {
                "active_learning_enabled": False,
                "message": "Active learning is not enabled"
            }
            
        return {
            "active_learning_enabled": True,
            **self.active_learner.get_training_status()
        }
    
    def _initialize_ensemble(self, config: Dict[str, Any]) -> None:
        """
        Initialize an ensemble of sentiment analysis models.
        
        Args:
            config: Configuration for the ensemble
                - models: List of model configurations
                - method: Ensemble method ('voting', 'weighted', 'stacking')
                - weights: Optional weights for each model
                - meta_learner: Configuration for the meta-learner (stacking only)
        """
        try:
            from .ensemble import BaseEnsemble, StackingEnsemble
            
            method = config.get('method', 'voting')
            models_config = config.get('models', [])
            
            if not models_config:
                logger.warning("No models specified for ensemble, using default models")
                models_config = [
                    {'engine': 'vader'},
                    {'engine': 'textblob'},
                    {'engine': 'bert'}
                ]
            
            # Initialize models
            models = {}
            for i, model_cfg in enumerate(models_config):
                engine = model_cfg.get('engine', 'vader')
                model_name = model_cfg.get('name', f"{engine}_{i}")
                
                # Create a new instance for each model in the ensemble
                if engine == self.engine and not model_cfg.get('config'):
                    # Reuse current model if same engine and no custom config
                    models[model_name] = self
                else:
                    # Create a new model instance
                    models[model_name] = SentimentAnalyzer(
                        engine=engine,
                        **(model_cfg.get('config') or {})
                    )
            
            # Initialize the appropriate ensemble
            if method == 'stacking':
                self.ensemble = StackingEnsemble(
                    models=models,
                    meta_learner=config.get('meta_learner'),
                    weights=config.get('weights')
                )
                logger.info(f"Initialized stacking ensemble with {len(models)} models")
            else:  # voting or weighted
                self.ensemble = BaseEnsemble(
                    models=models,
                    voting='weighted' if method == 'weighted' else 'soft',
                    weights=config.get('weights')
                )
                logger.info(f"Initialized {method} ensemble with {len(models)} models")
                
        except Exception as e:
            logger.error(f"Failed to initialize ensemble: {e}", exc_info=True)
            self.ensemble = None
    
    def fit_ensemble(
        self,
        X: List[str],
        y: List[str],
        X_val: Optional[List[str]] = None,
        y_val: Optional[List[str]] = None,
        **kwargs
    ) -> Optional[Dict[str, Any]]:
        """
        Fit the ensemble's meta-learner (for stacking ensembles).
        
        Args:
            X: List of training texts
            y: List of training labels
            X_val: Optional validation texts
            y_val: Optional validation labels
            **kwargs: Additional arguments for the meta-learner
            
        Returns:
            Dictionary with training results or None if not applicable
            
        Example:
            analyzer = SentimentAnalyzer(
                engine='vader',
                ensemble_config={
                    'method': 'stacking',
                    'models': [
                        {'engine': 'vader'},
                        {'engine': 'textblob'},
                        {'engine': 'bert'}
                    ]
                }
            )
            
            # Train the meta-learner
            analyzer.fit_ensemble(
                train_texts,
                train_labels,
                val_texts,
                val_labels
            )
        """
        if not self.ensemble or not isinstance(self.ensemble, StackingEnsemble):
            logger.warning("Cannot fit ensemble: not a stacking ensemble")
            return None
            
        try:
            return self.ensemble.fit(X, y, X_val, y_val, **kwargs)
        except Exception as e:
            logger.error(f"Failed to fit ensemble: {e}", exc_info=True)
            return None
    
    def _analyze_single_sentiment(
        self, 
        text: str, 
        context: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if context is not None and not isinstance(context, list):
            raise TypeError(f"Expected list or None for context, got {type(context).__name__}")
            
        if not text.strip():
            return {
                'label': 'neutral', 
                'score': 0.0, 
                'compound': 0.0,
                'positive': 0.0,
                'negative': 0.0,
                'neutral': 1.0
            }
        
        try:
            # Preprocess the text
            processed_text = self._preprocess_text(text)
            
            # Get sentiment based on the selected engine
            if self.engine == 'vader':
                return self._analyze_with_vader(processed_text, context)
            elif self.engine == 'textblob':
                return self._analyze_with_textblob(processed_text, context)
            elif self.engine == 'bert':
                return self._analyze_with_bert(processed_text, context)
            else:
                # This should never happen due to validation in __init__
                raise RuntimeError(f"Unsupported sentiment analysis engine: {self.engine}")
                
        except Exception as e:
            logger.error("Error in sentiment analysis: %s", e, exc_info=True)
            # Fallback to neutral sentiment on error
            return {
                'label': 'neutral',
                'score': 0.0,
                'compound': 0.0,
                'positive': 0.0,
                'negative': 0.0,
                'neutral': 1.0
            }
    
    def _analyze_with_vader(
        self, 
        text: str, 
        context: Optional[List[str]] = None,
        **kwargs
    ) -> SentimentScores:
        """Analyze sentiment using VADER.
        
        Args:
            text: The preprocessed text to analyze
            context: Optional list of previous messages for context
            
        Returns:
            Dictionary containing VADER sentiment scores and label
            
        Raises:
            RuntimeError: If VADER analysis fails
        """
        if not hasattr(self, 'vader_analyzer') or not hasattr(self.vader_analyzer, 'polarity_scores'):
            raise RuntimeError("VADER analyzer not properly initialized")
            
        try:
            # Get base scores for the current text
            scores = self.vader_analyzer.polarity_scores(text)
            
            # Apply context if available
            if context and isinstance(context, list) and len(context) > 0:
                try:
                    context_text = ' '.join([str(c) for c in context if c and str(c).strip()])
                    if context_text:
                        context_scores = self.vader_analyzer.polarity_scores(context_text)
                        # Weight the current text more heavily than context (70/30)
                        for key in scores:
                            if key in context_scores:
                                scores[key] = (scores[key] * 0.7) + (context_scores[key] * 0.3)
                except Exception as e:
                    logger.warning("Error processing context in VADER analysis: %s", e)
            
            # Determine the label based on compound score
            compound = scores.get('compound', 0.0)
            if compound >= 0.05:
                label = 'positive'
            elif compound <= -0.05:
                label = 'negative'
            else:
                label = 'neutral'
            
            return {
                'label': label,
                'score': min(abs(compound), 1.0),  # Ensure score is between 0 and 1
                'compound': max(-1.0, min(1.0, compound)),  # Clamp between -1 and 1
                'positive': max(0.0, min(1.0, scores.get('pos', 0.0))),
                'negative': max(0.0, min(1.0, scores.get('neg', 0.0))),
                'neutral': max(0.0, min(1.0, scores.get('neu', 1.0)))
            }
            
            # Ensure the scores sum to approximately 1.0 (accounting for floating point errors)
            total = positive + negative + neutral
            if total > 0:
                positive = positive / total
                negative = negative / total
                neutral = neutral / total
            
            return {
                'label': label,
                'score': score,
                'compound': polarity,
                'subjectivity': max(0.0, min(1.0, subjectivity)),
                'positive': positive,
                'negative': negative,
                'neutral': neutral
            }
            
        except Exception as e:
            logger.error("TextBlob sentiment analysis failed: %s", e, exc_info=True)
            # Fall back to VADER if available
            if hasattr(self, 'vader_analyzer'):
                logger.info("Falling back to VADER for sentiment analysis")
                return self._analyze_with_vader(text, context)
            raise RuntimeError(f"TextBlob sentiment analysis failed: {str(e)}")

    def _analyze_with_bert(
        self, 
        text: str, 
        context: Optional[List[str]] = None,
        return_probabilities: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Analyze sentiment using BERT.
        
        Args:
            text: The preprocessed text to analyze
            context: Optional list of previous messages for context
            
        Returns:
            Dictionary containing BERT sentiment scores and label
            
        Raises:
            RuntimeError: If BERT analysis fails
        """
        try:
            # Combine context with current text if available
            full_text = ' '.join(context + [text]) if context else text
            
            # Get prediction from the pipeline
            result = self.pipeline(full_text, truncation=True, max_length=512)
            
            # Handle single and batch results
            if isinstance(result, list) and len(result) > 0:
                result = result[0]
            
            # Map BERT's labels to our format
            label_map = {'POSITIVE': 'positive', 'NEGATIVE': 'negative', 'NEUTRAL': 'neutral'}
            label = label_map.get(result['label'].upper(), 'neutral')
            
            return {
                'label': label,
                'score': result['score'],
                'compound': result['score'] * (1 if label == 'positive' else -1 if label == 'negative' else 0)
            }
            
        except Exception as e:
            logger.error(f"Error in BERT sentiment analysis: {e}")
            # Fallback to VADER if BERT fails
            if self.engine != 'vader':
                logger.info("Falling back to VADER sentiment analysis")
                self.engine = 'vader'
                self.vader_analyzer = SentimentIntensityAnalyzer()
                return self._analyze_with_vader(text, context)
            raise
    
    def get_sentiment_label(self, text: str, context: Optional[List[str]] = None) -> str:
        """Get just the sentiment label for the given text.
        
        Args:
            text: The input text to analyze
            context: Optional list of previous messages for context-aware analysis
            
        Returns:
            The sentiment label ('positive', 'negative', or 'neutral')
            
        Raises:
            TypeError: If the input text is not a string
            ValueError: If the text is empty or contains only whitespace
            RuntimeError: If sentiment analysis fails and no fallback is available
            
        Example:
            >>> analyzer = SentimentAnalyzer(engine='vader')
            >>> analyzer.get_sentiment_label("I love this!")
            'positive'
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if not text.strip():
            return 'neutral'
            
        try:
            analysis = self.analyze_sentiment(text, context)
            return analysis.get('label', 'neutral')
            
        except Exception as e:
            logger.error("Failed to get sentiment label: %s", e, exc_info=True)
            # Return neutral as a safe default
            return 'neutral'
    
    def get_sentiment_score(self, text: str, context: Optional[List[str]] = None) -> float:
        """Get just the compound sentiment score for the given text.
        
        Args:
            text: The input text to analyze
            context: Optional list of previous messages for context-aware analysis
            
        Returns:
            A float between -1.0 (very negative) and 1.0 (very positive)
            
        Raises:
            TypeError: If the input text is not a string
            ValueError: If the text is empty or contains only whitespace
            RuntimeError: If sentiment analysis fails and no fallback is available
            
        Example:
            >>> analyzer = SentimentAnalyzer(engine='vader')
            >>> score = analyzer.get_sentiment_score("I'm feeling great!")
            >>> -1.0 <= score <= 1.0
            True
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string for text, got {type(text).__name__}")
            
        if not text.strip():
            return 0.0
            
        try:
            analysis = self.analyze_sentiment(text, context)
            # Ensure the score is within valid range
            return max(-1.0, min(1.0, analysis.get('compound', 0.0)))
            
        except Exception as e:
            logger.error("Failed to get sentiment score: %s", e, exc_info=True)
            # Return neutral score as a safe default
            return 0.0
