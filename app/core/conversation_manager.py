import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import logging
from collections import deque

logger = logging.getLogger(__name__)

class ConversationManager:
    """
    Manages conversation history, context, and user state.
    """
    
    def __init__(self, max_history: int = 20, ttl_hours: int = 24):
        """
        Initialize the conversation manager.
        
        Args:
            max_history: Maximum number of messages to keep in history
            ttl_hours: Time-to-live for conversation data in hours
        """
        self.conversations: Dict[str, Dict] = {}
        self.max_history = max_history
        self.ttl_seconds = ttl_hours * 3600
        
        # Initialize caches
        self._response_cache: Dict[str, Any] = {}
        self._user_preferences: Dict[str, Dict] = {}
    
    def _cleanup_old_conversations(self):
        """Remove conversations that have exceeded the TTL."""
        current_time = time.time()
        expired = [
            conv_id for conv_id, data in self.conversations.items()
            if current_time - data.get('last_activity', 0) > self.ttl_seconds
        ]
        
        for conv_id in expired:
            self.end_conversation(conv_id)
    
    def start_conversation(self, conversation_id: str, user_id: str = None, **metadata) -> str:
        """
        Start a new conversation.
        
        Args:
            conversation_id: Unique identifier for the conversation
            user_id: Optional user identifier
            **metadata: Additional metadata to store with the conversation
            
        Returns:
            The conversation ID
        """
        current_time = time.time()
        
        self.conversations[conversation_id] = {
            'id': conversation_id,
            'user_id': user_id,
            'created_at': current_time,
            'last_activity': current_time,
            'messages': [],
            'context': {},
            'metadata': metadata or {}
        }
        
        logger.info(f"Started new conversation: {conversation_id}")
        return conversation_id
    
    def end_conversation(self, conversation_id: str):
        """End a conversation and clean up resources."""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
            logger.info(f"Ended conversation: {conversation_id}")
    
    def add_message(
        self,
        conversation_id: str,
        message: str,
        role: str = 'user',
        metadata: Dict = None,
        sentiment: Dict = None
    ) -> Dict:
        """
        Add a message to the conversation.
        
        Args:
            conversation_id: The conversation ID
            message: The message text
            role: 'user' or 'assistant'
            metadata: Additional metadata for the message
            sentiment: Pre-computed sentiment analysis
            
        Returns:
            The message object that was added
        """
        if conversation_id not in self.conversations:
            self.start_conversation(conversation_id)
        
        message_data = {
            'id': f"msg_{len(self.conversations[conversation_id]['messages']) + 1}",
            'text': message,
            'role': role,
            'timestamp': time.time(),
            'metadata': metadata or {},
            'sentiment': sentiment
        }
        
        self.conversations[conversation_id]['messages'].append(message_data)
        self.conversations[conversation_id]['last_activity'] = time.time()
        
        # Trim message history if needed
        if len(self.conversations[conversation_id]['messages']) > self.max_history:
            self.conversations[conversation_id]['messages'].pop(0)
        
        logger.debug(f"Added {role} message to {conversation_id}")
        return message_data
    
    def get_conversation_history(
        self,
        conversation_id: str,
        limit: int = None,
        include_metadata: bool = False
    ) -> List[Dict]:
        """
        Get the conversation history.
        
        Args:
            conversation_id: The conversation ID
            limit: Maximum number of messages to return (most recent first)
            include_metadata: Whether to include message metadata
            
        Returns:
            List of message objects
        """
        if conversation_id not in self.conversations:
            return []
        
        messages = self.conversations[conversation_id]['messages']
        
        # Apply limit (most recent first)
        if limit and limit > 0:
            messages = messages[-limit:]
        
        # Filter metadata if needed
        if not include_metadata:
            return [
                {k: v for k, v in msg.items() if k != 'metadata'}
                for msg in messages
            ]
        
        return messages
    
    def get_conversation_context(self, conversation_id: str) -> Dict:
        """Get the current context for a conversation."""
        if conversation_id not in self.conversations:
            return {}
        
        return self.conversations[conversation_id].get('context', {})
    
    def update_conversation_context(
        self,
        conversation_id: str,
        updates: Dict,
        merge: bool = True
    ) -> Dict:
        """
        Update the conversation context.
        
        Args:
            conversation_id: The conversation ID
            updates: Dictionary of updates to apply
            merge: If True, merge with existing context (default). If False, replace.
            
        Returns:
            The updated context
        """
        if conversation_id not in self.conversations:
            self.start_conversation(conversation_id)
        
        if merge:
            self.conversations[conversation_id]['context'].update(updates)
        else:
            self.conversations[conversation_id]['context'] = updates
        
        return self.conversations[conversation_id]['context']
    
    def get_conversation_summary(self, conversation_id: str) -> Dict:
        """Get a summary of the conversation."""
        if conversation_id not in self.conversations:
            return {}
        
        conv = self.conversations[conversation_id]
        messages = conv.get('messages', [])
        
        # Calculate some basic stats
        user_msgs = [m for m in messages if m.get('role') == 'user']
        assistant_msgs = [m for m in messages if m.get('role') == 'assistant']
        
        # Calculate average sentiment if available
        sentiments = [m.get('sentiment', {}).get('compound', 0) for m in messages if m.get('sentiment')]
        avg_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0
        
        return {
            'id': conversation_id,
            'user_id': conv.get('user_id'),
            'start_time': conv.get('created_at'),
            'last_activity': conv.get('last_activity'),
            'message_count': len(messages),
            'user_message_count': len(user_msgs),
            'assistant_message_count': len(assistant_msgs),
            'average_sentiment': avg_sentiment,
            'duration_seconds': conv.get('last_activity', 0) - conv.get('created_at', 0)
        }
    
    def cache_response(self, key: str, data: Any, ttl_seconds: int = 3600) -> None:
        """Cache a response with an optional TTL."""
        self._response_cache[key] = {
            'data': data,
            'expires_at': time.time() + ttl_seconds
        }
    
    def get_cached_response(self, key: str) -> Any:
        """Get a cached response if it exists and hasn't expired."""
        cached = self._response_cache.get(key)
        
        if cached and cached['expires_at'] > time.time():
            return cached['data']
        
        if key in self._response_cache:
            del self._response_cache[key]
        
        return None
    
    def update_user_preferences(
        self,
        user_id: str,
        preferences: Dict,
        merge: bool = True
    ) -> Dict:
        """
        Update user preferences.
        
        Args:
            user_id: The user ID
            preferences: Dictionary of preferences to update
            merge: If True, merge with existing preferences. If False, replace.
            
        Returns:
            The updated preferences
        """
        if merge:
            self._user_preferences.setdefault(user_id, {}).update(preferences)
        else:
            self._user_preferences[user_id] = preferences
            
        return self._user_preferences[user_id]
    
    def get_user_preferences(self, user_id: str) -> Dict:
        """Get user preferences."""
        return self._user_preferences.get(user_id, {})
