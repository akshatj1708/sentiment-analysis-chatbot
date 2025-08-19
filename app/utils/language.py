"""
Language detection and processing utilities for multilingual support.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import fasttext
import langdetect
from langdetect import DetectorFactory, LangDetectException

# Ensure consistent language detection
DetectorFactory.seed = 0

# Language code mapping to full names
LANGUAGE_NAMES = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'zh': 'Chinese',
    'ja': 'Japanese',
    'ko': 'Korean',
    'ar': 'Arabic',
    'hi': 'Hindi',
}

# Supported languages for sentiment analysis
SUPPORTED_LANGUAGES = list(LANGUAGE_NAMES.keys())

# Initialize fasttext language detection model
fasttext_model = None
try:
    fasttext_model = fasttext.load_model('lid.176.ftz')
    FASTTEXT_AVAILABLE = True
except Exception as e:
    logging.warning(f"FastText language detection not available: {e}")
    FASTTEXT_AVAILABLE = False

class LanguageDetector:
    """Detect language of input text with fallback mechanisms."""
    
    def __init__(self, method: str = 'fasttext'):
        """
        Initialize language detector.
        
        Args:
            method: Detection method ('fasttext' or 'langdetect')
        """
        self.method = method.lower()
        if self.method == 'fasttext' and not FASTTEXT_AVAILABLE:
            logging.warning("FastText not available, falling back to langdetect")
            self.method = 'langdetect'
    
    def detect_language(self, text: str) -> Tuple[str, float]:
        """
        Detect the language of the given text.
        
        Args:
            text: Input text to detect language for
            
        Returns:
            Tuple of (language_code, confidence_score)
        """
        if not text or not isinstance(text, str) or len(text.strip()) < 3:
            return 'en', 0.0  # Default to English for very short or empty text
        
        text = text.strip()
        
        try:
            if self.method == 'fasttext' and FASTTEXT_AVAILABLE:
                return self._detect_with_fasttext(text)
            else:
                return self._detect_with_langdetect(text)
        except Exception as e:
            logging.error(f"Language detection failed: {e}")
            return 'en', 0.5  # Default fallback
    
    def _detect_with_fasttext(self, text: str) -> Tuple[str, float]:
        """Detect language using FastText model."""
        predictions = fasttext_model.predict(text, k=1)
        lang_code = predictions[0][0].replace('__label__', '')
        confidence = float(predictions[1][0])
        return lang_code, confidence
    
    def _detect_with_langdetect(self, text: str) -> Tuple[str, float]:
        """Detect language using langdetect library."""
        try:
            lang = langdetect.detect(text)
            # Map to supported languages if needed
            if lang not in SUPPORTED_LANGUAGES:
                # Try to find closest match (e.g., 'en-US' -> 'en')
                lang = lang.split('-')[0]
            return lang, 0.9  # langdetect doesn't provide confidence
        except LangDetectException:
            return 'en', 0.5  # Default fallback
    
    def is_language_supported(self, lang_code: str) -> bool:
        """Check if a language code is supported."""
        return lang_code in SUPPORTED_LANGUAGES
    
    def get_language_name(self, lang_code: str) -> str:
        """Get full language name from code."""
        return LANGUAGE_NAMES.get(lang_code, f"Unknown ({lang_code})")

# Default language detector instance
default_detector = LanguageDetector()

def detect_language(text: str) -> Tuple[str, float]:
    """
    Detect the language of the given text using the default detector.
    
    Args:
        text: Input text to detect language for
        
    Returns:
        Tuple of (language_code, confidence_score)
    """
    return default_detector.detect_language(text)

def is_supported_language(lang_code: str) -> bool:
    """Check if a language code is supported."""
    return default_detector.is_language_supported(lang_code)
