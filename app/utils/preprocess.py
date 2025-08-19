"""
Text preprocessing utilities for multilingual support.
"""

import re
import string
import unicodedata
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import nltk
import spacy
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from .language import LanguageDetector, default_detector

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Language-specific resources
LANGUAGE_STEMMERS = {
    'en': SnowballStemmer('english'),
    'es': SnowballStemmer('spanish'),
    'fr': SnowballStemmer('french'),
    'de': SnowballStemmer('german'),
    'it': SnowballStemmer('italian'),
    'pt': SnowballStemmer('portuguese'),
    'ru': SnowballStemmer('russian'),
}

# Initialize spaCy models
SPACY_MODELS = {
    'en': 'en_core_web_sm',
    'es': 'es_core_news_sm',
    'fr': 'fr_core_news_sm',
    'de': 'de_core_news_sm',
    'it': 'it_core_news_sm',
    'pt': 'pt_core_news_sm',
}

# Load spaCy models on demand
nlp_models = {}

def get_spacy_model(lang: str = 'en'):
    """Get or load spaCy model for the specified language."""
    if lang not in nlp_models:
        try:
            model_name = SPACY_MODELS.get(lang, 'en_core_web_sm')
            nlp_models[lang] = spacy.load(model_name, disable=['parser', 'ner'])
        except OSError:
            # Fallback to English if the specified model is not available
            nlp_models[lang] = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    return nlp_models[lang]

class TextPreprocessor:
    """Text preprocessing pipeline with language-specific handling."""
    
    def __init__(self, language: str = 'en', detect_language: bool = True):
        """
        Initialize the text preprocessor.
        
        Args:
            language: Default language code (ISO 639-1)
            detect_language: Whether to auto-detect language if not specified
        """
        self.default_lang = language
        self.detect_language = detect_language
        self.language_detector = default_detector
        self._stopwords_cache = {}
    
    def preprocess(
        self,
        text: str,
        lang: Optional[str] = None,
        lower: bool = True,
        remove_punct: bool = True,
        remove_numbers: bool = True,
        remove_stopwords: bool = True,
        stem: bool = True,
        lemmatize: bool = False,
        remove_emojis: bool = True,
        remove_special_chars: bool = True,
        min_word_length: int = 2,
    ) -> Tuple[str, str]:
        """
        Preprocess the input text with the specified options.
        
        Args:
            text: Input text to preprocess
            lang: Language code (ISO 639-1), if None will be detected
            lower: Convert to lowercase
            remove_punct: Remove punctuation
            remove_numbers: Remove numbers
            remove_stopwords: Remove stopwords
            stem: Apply stemming
            lemmatize: Apply lemmatization (overrides stemming if both are True)
            remove_emojis: Remove emoji characters
            remove_special_chars: Remove special characters
            min_word_length: Minimum word length to keep
            
        Returns:
            Tuple of (processed_text, detected_language)
        """
        if not text or not isinstance(text, str):
            return "", self.default_lang
        
        # Detect language if not specified
        detected_lang = lang or (self.default_lang if not self.detect_language else None)
        if detected_lang is None:
            detected_lang, _ = self.language_detector.detect_language(text)
        
        # Apply preprocessing steps
        processed = text
        
        if lower:
            processed = processed.lower()
        
        if remove_emojis:
            processed = self._remove_emojis(processed)
        
        if remove_special_chars:
            processed = self._remove_special_chars(processed)
        
        if remove_punct:
            processed = self._remove_punctuation(processed)
        
        if remove_numbers:
            processed = self._remove_numbers(processed)
        
        # Tokenize
        tokens = word_tokenize(processed, language=detected_lang)
        
        # Apply language-specific processing
        if remove_stopwords:
            tokens = self._remove_stopwords(tokens, detected_lang)
        
        if lemmatize:
            tokens = self._lemmatize(tokens, detected_lang)
        elif stem:
            tokens = self._stem(tokens, detected_lang)
        
        # Filter by word length
        if min_word_length > 1:
            tokens = [word for word in tokens if len(word) >= min_word_length]
        
        return ' '.join(tokens), detected_lang
    
    def _get_stopwords(self, lang: str) -> Set[str]:
        """Get stopwords for the specified language with caching."""
        if lang not in self._stopwords_cache:
            try:
                nltk.download('stopwords', quiet=True)
                self._stopwords_cache[lang] = set(stopwords.words(lang))
            except Exception as e:
                # Fallback to English stopwords if the language is not supported
                self._stopwords_cache[lang] = set(stopwords.words('english'))
        return self._stopwords_cache[lang]
    
    def _remove_stopwords(self, tokens: List[str], lang: str) -> List[str]:
        """Remove stopwords from tokens."""
        stop_words = self._get_stopwords(lang)
        return [word for word in tokens if word.lower() not in stop_words]
    
    def _stem(self, tokens: List[str], lang: str) -> List[str]:
        """Apply stemming to tokens."""
        stemmer = LANGUAGE_STEMMERS.get(lang, LANGUAGE_STEMMERS['en'])
        return [stemmer.stem(word) for word in tokens]
    
    def _lemmatize(self, tokens: List[str], lang: str) -> List[str]:
        """Apply lemmatization to tokens."""
        nlp = get_spacy_model(lang)
        doc = nlp(' '.join(tokens))
        return [token.lemma_ for token in doc]
    
    @staticmethod
    def _remove_emojis(text: str) -> str:
        """Remove emoji characters from text."""
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "]+", flags=re.UNICODE)
        return emoji_pattern.sub(r'', text)
    
    @staticmethod
    def _remove_punctuation(text: str) -> str:
        """Remove punctuation from text."""
        return text.translate(str.maketrans('', '', string.punctuation))
    
    @staticmethod
    def _remove_numbers(text: str) -> str:
        """Remove numbers from text."""
        return re.sub(r'\d+', '', text)
    
    @staticmethod
    def _remove_special_chars(text: str) -> str:
        """Remove special characters from text."""
        # Keep only alphanumeric characters and basic punctuation
        return re.sub(r'[^\w\s.,!?]', '', text)

# Default preprocessor instance
default_preprocessor = TextPreprocessor()

def preprocess_text(text: str, **kwargs) -> Tuple[str, str]:
    """
    Preprocess text using the default preprocessor.
    
    Args:
        text: Input text to preprocess
        **kwargs: Additional arguments for TextPreprocessor.preprocess()
        
    Returns:
        Tuple of (processed_text, detected_language)
    """
    return default_preprocessor.preprocess(text, **kwargs)
