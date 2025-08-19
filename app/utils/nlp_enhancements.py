"""
Advanced NLP enhancements including spell checking, grammar correction, and NER.
"""

import re
from typing import Dict, List, Optional, Tuple, Union

import language_tool_python
import spacy
from spacy import Language
from spacy.tokens import Doc, Span
from symspellpy import SymSpell, Verbosity

from .language import default_detector, is_supported_language
from .preprocess import default_preprocessor

class NLPToolkit:
    """A toolkit for advanced NLP tasks including spell checking and grammar correction."""
    
    def __init__(self, 
                 enable_spell_check: bool = True,
                 enable_grammar_check: bool = True,
                 enable_ner: bool = True):
        """
        Initialize the NLP toolkit.
        
        Args:
            enable_spell_check: Enable spell checking
            enable_grammar_check: Enable grammar checking
            enable_ner: Enable named entity recognition
        """
        self.enable_spell_check = enable_spell_check
        self.enable_grammar_check = enable_grammar_check
        self.enable_ner = enable_ner
        
        # Initialize spell checker
        self.spell_checkers = {}
        
        # Initialize grammar checker (supports multiple languages)
        self.grammar_checkers = {}
        
        # Initialize NER models (lazy-loaded)
        self.ner_models = {}
        
        # Initialize SymSpell for fast spelling correction
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        
    def get_spell_checker(self, lang: str = 'en'):
        """Get or create a spell checker for the specified language."""
        if lang not in self.spell_checkers:
            # Initialize a spell checker for the language
            # This is a simplified version - in practice, you'd load a dictionary
            # for each supported language
            self.spell_checkers[lang] = {
                'dictionary_loaded': False,
                'suggestions': {}
            }
            
            # In a real implementation, you would load a dictionary here
            # For example, using symspellpy's dictionary loading:
            # dictionary_path = f"path/to/{lang}_dictionary.txt"
            # self.sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
            
            self.spell_checkers[lang]['dictionary_loaded'] = True
            
        return self.spell_checkers[lang]
    
    def get_grammar_checker(self, lang: str = 'en') -> language_tool_python.LanguageTool:
        """Get or create a grammar checker for the specified language."""
        if lang not in self.grammar_checkers:
            try:
                self.grammar_checkers[lang] = language_tool_python.LanguageTool(lang)
            except Exception as e:
                # Fallback to English if the language is not supported
                if lang != 'en':
                    return self.get_grammar_checker('en')
                raise RuntimeError(f"Failed to initialize grammar checker: {e}")
        return self.grammar_checkers[lang]
    
    def get_ner_model(self, lang: str = 'en') -> Language:
        """Get or load a spaCy NER model for the specified language."""
        if lang not in self.ner_models:
            try:
                # Try to load the model
                self.ner_models[lang] = spacy.load(f"{lang}_core_news_sm")
            except OSError:
                # Fallback to English if the model is not available
                if lang != 'en':
                    return self.get_ner_model('en')
                raise RuntimeError(f"Failed to load NER model for language: {lang}")
        return self.ner_models[lang]
    
    def correct_spelling(self, text: str, lang: str = 'en') -> str:
        """
        Correct spelling in the given text.
        
        Args:
            text: Input text
            lang: Language code (ISO 639-1)
            
        Returns:
            Text with corrected spelling
        """
        if not self.enable_spell_check:
            return text
            
        # Get or create spell checker for the language
        self.get_spell_checker(lang)
        
        # Simple implementation - in practice, you'd use the spell checker's suggestions
        # This is just a placeholder that returns the text as-is
        # In a real implementation, you would:
        # 1. Tokenize the text
        # 2. Check each word against the dictionary
        # 3. Replace misspelled words with the best suggestion
        
        return text
    
    def check_grammar(self, text: str, lang: str = 'en') -> List[Dict]:
        """
        Check grammar in the given text.
        
        Args:
            text: Input text
            lang: Language code (ISO 639-1)
            
        Returns:
            List of grammar issues found
        """
        if not self.enable_grammar_check:
            return []
            
        try:
            tool = self.get_grammar_checker(lang)
            matches = tool.check(text)
            
            # Convert matches to a list of dicts
            return [{
                'message': match.message,
                'context': match.context,
                'offset': match.offset,
                'error_length': match.errorLength,
                'category': match.ruleId,
                'replacements': match.replacements[:5]  # Limit to top 5 replacements
            } for match in matches]
            
        except Exception as e:
            print(f"Grammar check failed: {e}")
            return []
    
    def correct_grammar(self, text: str, lang: str = 'en') -> str:
        """
        Correct grammar in the given text.
        
        Args:
            text: Input text
            lang: Language code (ISO 639-1)
            
        Returns:
            Text with corrected grammar
        """
        if not self.enable_grammar_check:
            return text
            
        try:
            tool = self.get_grammar_checker(lang)
            return tool.correct(text)
        except Exception as e:
            print(f"Grammar correction failed: {e}")
            return text
    
    def extract_entities(self, text: str, lang: str = 'en') -> List[Dict]:
        """
        Extract named entities from the given text.
        
        Args:
            text: Input text
            lang: Language code (ISO 639-1)
            
        Returns:
            List of extracted entities with their types
        """
        if not self.enable_ner:
            return []
            
        try:
            nlp = self.get_ner_model(lang)
            doc = nlp(text)
            
            return [{
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char,
                'confidence': 1.0  # spaCy doesn't provide confidence scores by default
            } for ent in doc.ents]
            
        except Exception as e:
            print(f"NER failed: {e}")
            return []
    
    def analyze_text(self, text: str, lang: Optional[str] = None) -> Dict:
        """
        Perform comprehensive text analysis including spell checking, 
        grammar checking, and NER.
        
        Args:
            text: Input text
            lang: Language code (ISO 639-1), if None will be detected
            
        Returns:
            Dictionary with analysis results
        """
        # Detect language if not provided
        if lang is None:
            lang, _ = default_detector.detect_language(text)
        
        # Preprocess text
        preprocessed_text, _ = default_preprocessor.preprocess(
            text,
            lang=lang,
            lower=False,
            remove_punct=False
        )
        
        # Perform analysis
        analysis = {
            'language': lang,
            'original_text': text,
            'preprocessed_text': preprocessed_text,
            'spelling': {},
            'grammar': {},
            'entities': []
        }
        
        # Spell checking
        if self.enable_spell_check:
            analysis['spelling'] = {
                'corrected_text': self.correct_spelling(text, lang)
            }
        
        # Grammar checking
        if self.enable_grammar_check:
            analysis['grammar'] = {
                'issues': self.check_grammar(text, lang),
                'corrected_text': self.correct_grammar(text, lang)
            }
        
        # Named Entity Recognition
        if self.enable_ner:
            analysis['entities'] = self.extract_entities(text, lang)
        
        return analysis

# Default instance
default_nlp_toolkit = NLPToolkit()

def analyze_text(text: str, lang: Optional[str] = None, **kwargs) -> Dict:
    """
    Perform comprehensive text analysis.
    
    Args:
        text: Input text
        lang: Language code (ISO 639-1), if None will be detected
        **kwargs: Additional arguments for NLPToolkit
        
    Returns:
        Dictionary with analysis results
    """
    toolkit = NLPToolkit(**kwargs)
    return toolkit.analyze_text(text, lang)
