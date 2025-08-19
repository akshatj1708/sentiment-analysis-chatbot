import random
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class ResponseGenerator:
    """
    Generates appropriate responses based on sentiment and conversation context.
    """
    
    def __init__(self, response_templates: Dict = None):
        """
        Initialize the response generator with response templates.
        
        Args:
            response_templates: Optional custom response templates
        """
        self.templates = response_templates or self._get_default_templates()
        self.fallback_responses = [
            "I'm not quite sure how to respond to that. Could you rephrase?",
            "I want to make sure I understand. Could you provide more details?",
            "I'm still learning. Could you try saying that differently?",
            "I'm not sure I follow. Could you clarify?",
            "I want to help with that. Could you give me more information?"
        ]
    
    def _get_default_templates(self) -> Dict:
        """Get the default response templates."""
        return {
            'greeting': [
                "Hello! How can I assist you today?",
                "Hi there! What can I help you with?",
                "Greetings! How may I be of service?"
            ],
            'positive': {
                'acknowledge': [
                    "I'm glad to hear that!",
                    "That's wonderful to hear!",
                    "I'm happy that's the case!"
                ],
                'continue': [
                    "What else would you like to know?",
                    "Is there anything specific you'd like to explore further?",
                    "How else can I assist you with this?"
                ]
            },
            'negative': {
                'empathy': [
                    "I'm sorry to hear you're experiencing this.",
                    "I understand this must be frustrating.",
                    "I can see why you'd feel that way."
                ],
                'solution': [
                    "Let me help you resolve this issue.",
                    "I'll do my best to assist you with this.",
                    "Let's work together to find a solution."
                ]
            },
            'neutral': {
                'acknowledge': [
                    "I understand.",
                    "I see.",
                    "Got it.",
                    "I'm following."
                ],
                'continue': [
                    "What would you like to know more about?",
                    "How can I assist you with this?",
                    "Is there something specific you'd like to discuss?"
                ]
            },
            'farewell': [
                "Goodbye! Have a great day!",
                "Thank you for chatting with us. Goodbye!",
                "Take care! Feel free to return if you have more questions."
            ],
            'confused': [
                "I'm not sure I understand. Could you rephrase that?",
                "I want to make sure I get this right. Could you explain in a different way?",
                "I'm still learning. Could you try saying that differently?"
            ],
            'escalate': [
                "I'm going to connect you with a human specialist who can better assist with this.",
                "Let me transfer you to a customer service representative for more personalized help.",
                "I think this would be best handled by one of our support agents. Let me connect you."
            ]
        }
    
    def generate_response(
        self,
        message: str,
        sentiment: Dict,
        conversation_context: Dict,
        message_history: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        Generate a response based on the message and context.
        
        Args:
            message: The user's message
            sentiment: Sentiment analysis results
            conversation_context: Current conversation context
            message_history: Optional message history for context
            
        Returns:
            A dictionary containing the response and metadata
        """
        # Check for greetings
        if self._is_greeting(message):
            return self._generate_greeting_response(conversation_context)
        
        # Check for farewells
        if self._is_farewell(message):
            return self._generate_farewell_response(conversation_context)
        
        # Get sentiment-based response
        sentiment_label = sentiment.get('label', 'neutral')
        
        # Check if we need to escalate to human
        if self._requires_human_escalation(message, sentiment, conversation_context):
            return self._generate_escalation_response(conversation_context)
        
        # Generate appropriate response based on sentiment
        response_parts = []
        
        # Add sentiment-appropriate acknowledgment
        if sentiment_label in self.templates:
            if sentiment_label in ['positive', 'negative']:
                # For strong sentiments, use both acknowledgment and follow-up
                response_parts.append(random.choice(self.templates[sentiment_label]['acknowledge']))
                response_parts.append(random.choice(self.templates[sentiment_label]['continue']))
            else:
                # For neutral, just use acknowledgment
                response_parts.append(random.choice(self.templates[sentiment_label]['acknowledge']))
        
        # If we couldn't generate a response, use a fallback
        if not response_parts:
            response_parts.append(random.choice(self.fallback_responses))
        
        # Combine response parts
        response_text = ' '.join(response_parts)
        
        return {
            'text': response_text,
            'sentiment': sentiment_label,
            'confidence': sentiment.get('score', 0.5),
            'response_type': 'standard',
            'suggested_responses': self._generate_suggested_responses(conversation_context)
        }
    
    def _is_greeting(self, message: str) -> bool:
        """Check if the message is a greeting."""
        greetings = ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening']
        return any(greeting in message.lower() for greeting in greetings)
    
    def _is_farewell(self, message: str) -> bool:
        """Check if the message is a farewell."""
        farewells = ['goodbye', 'bye', 'see you', 'farewell', 'have a good', 'take care']
        return any(farewell in message.lower() for farewell in farewells)
    
    def _requires_human_escalation(
        self,
        message: str,
        sentiment: Dict,
        context: Dict
    ) -> bool:
        """
        Determine if the conversation should be escalated to a human.
        
        Args:
            message: The user's message
            sentiment: Sentiment analysis results
            context: Conversation context
            
        Returns:
            bool: True if escalation is needed, False otherwise
        """
        # Check for explicit escalation requests
        if any(word in message.lower() for word in ['speak to human', 'talk to person', 'real person', 'agent']):
            return True
        
        # Check for strong negative sentiment
        if sentiment.get('label') == 'negative' and sentiment.get('score', 0) > 0.7:
            return True
        
        # Check for multiple confused responses
        if context.get('confused_count', 0) > 2:
            return True
        
        return False
    
    def _generate_greeting_response(self, context: Dict) -> Dict[str, Any]:
        """Generate a greeting response."""
        context['greeting_shown'] = True
        return {
            'text': random.choice(self.templates['greeting']),
            'response_type': 'greeting',
            'suggested_responses': [
                "What can you help me with?",
                "I have a question",
                "I need help with an issue"
            ]
        }
    
    def _generate_farewell_response(self, context: Dict) -> Dict[str, Any]:
        """Generate a farewell response."""
        return {
            'text': random.choice(self.templates['farewell']),
            'response_type': 'farewell',
            'end_conversation': True
        }
    
    def _generate_escalation_response(self, context: Dict) -> Dict[str, Any]:
        """Generate a response for when escalation is needed."""
        context['escalated'] = True
        return {
            'text': random.choice(self.templates['escalate']),
            'response_type': 'escalation',
            'escalate_to_human': True
        }
    
    def _generate_suggested_responses(self, context: Dict) -> List[str]:
        """Generate suggested quick responses based on context."""
        # This could be enhanced based on conversation history and context
        return [
            "Tell me more",
            "That's helpful, thanks",
            "I have another question"
        ]
    
    def load_templates_from_file(self, file_path: str) -> bool:
        """
        Load response templates from a JSON file.
        
        Args:
            file_path: Path to the JSON file containing templates
            
        Returns:
            bool: True if loaded successfully, False otherwise
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                templates = json.load(f)
                self.templates.update(templates)
                return True
        except Exception as e:
            logger.error(f"Failed to load templates from {file_path}: {e}")
            return False
    
    def add_template(self, intent: str, variations: List[str]) -> None:
        """
        Add or update response templates for a specific intent.
        
        Args:
            intent: The intent to add templates for
            variations: List of possible response variations
        """
        self.templates[intent] = variations
    
    def add_fallback_response(self, response: str) -> None:
        """
        Add a fallback response to be used when no other response matches.
        
        Args:
            response: The fallback response text
        """
        self.fallback_responses.append(response)
