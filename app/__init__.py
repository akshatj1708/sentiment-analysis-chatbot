from flask import Flask, jsonify, request, session
from flask_cors import CORS
from flask_caching import Cache
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import json

from .core.sentiment_analyzer import SentimentAnalyzer
from .core.conversation_manager import ConversationManager
from .core.response_generator import ResponseGenerator
from config import get_config

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load configuration
config = get_config()
app.config.from_object(config)

# Set up logging
os.makedirs('logs', exist_ok=True)
file_handler = RotatingFileHandler(
    'logs/chatbot.log',
    maxBytes=1024 * 1024,
    backupCount=10
)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
))
file_handler.setLevel(logging.INFO)
app.logger.addHandler(file_handler)
app.logger.setLevel(logging.INFO)

# Initialize cache
cache = Cache(app)

# Initialize rate limiter
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=[config.RATELIMIT_DEFAULT],
    storage_uri=app.config.get('CACHE_REDIS_URL', 'memory://')
)

# Initialize core components
sentiment_analyzer = SentimentAnalyzer(engine=config.SENTIMENT_ENGINE)
conversation_manager = ConversationManager()
response_generator = ResponseGenerator()

# Load custom response templates if they exist
custom_templates_path = Path('config/response_templates.json')
if custom_templates_path.exists():
    response_generator.load_templates_from_file(custom_templates_path)

@app.route('/api/chat', methods=['POST'])
@limiter.limit("10 per minute")  # Rate limiting
@cache.cached(timeout=60, query_string=True)  # Cache responses for 60 seconds
def chat():
    """Main chat endpoint that processes messages and returns responses."""
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        conversation_id = data.get('conversation_id')
        user_id = data.get('user_id')
        
        # Validate input
        if not message:
            return jsonify({
                'error': 'Message is required',
                'status': 'error'
            }), 400
        
        # Get or create conversation
        if not conversation_id or conversation_id not in conversation_manager.conversations:
            conversation_id = conversation_manager.start_conversation(
                conversation_id=conversation_id or None,
                user_id=user_id,
                metadata={
                    'user_agent': request.headers.get('User-Agent'),
                    'ip_address': request.remote_addr
                }
            )
        
        # Get conversation context
        context = conversation_manager.get_conversation_context(conversation_id)
        
        # Analyze sentiment
        sentiment = sentiment_analyzer.analyze_sentiment(message, context.get('previous_messages', []))
        
        # Generate response
        response = response_generator.generate_response(
            message=message,
            sentiment=sentiment,
            conversation_context=context,
            message_history=conversation_manager.get_conversation_history(conversation_id)
        )
        
        # Add user message to conversation
        conversation_manager.add_message(
            conversation_id=conversation_id,
            message=message,
            role='user',
            sentiment=sentiment
        )
        
        # Add bot response to conversation
        bot_message = conversation_manager.add_message(
            conversation_id=conversation_id,
            message=response['text'],
            role='assistant',
            metadata={
                'response_type': response.get('response_type', 'standard'),
                'suggested_responses': response.get('suggested_responses', [])
            }
        )
        
        # Update conversation context
        conversation_manager.update_conversation_context(
            conversation_id=conversation_id,
            updates={
                'last_interaction': message,
                'last_sentiment': sentiment,
                'previous_messages': [
                    msg['text']
                    for msg in conversation_manager.get_conversation_history(conversation_id, limit=5)
                    if msg['role'] == 'user'
                ]
            }
        )
        
        # Prepare response
        response_data = {
            'conversation_id': conversation_id,
            'response': response['text'],
            'response_id': bot_message['id'],
            'timestamp': bot_message['timestamp'],
            'sentiment': sentiment,
            'suggested_responses': response.get('suggested_responses', []),
            'status': 'success'
        }
        
        # Add additional data if needed
        if response.get('escalate_to_human'):
            response_data['escalation'] = {
                'required': True,
                'reason': 'complex_query' if 'complex' in response['text'].lower() else 'user_request'
            }
        
        return jsonify(response_data)
    
    except Exception as e:
        app.logger.error(f"Error in chat endpoint: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'An error occurred while processing your request',
            'status': 'error'
        }), 500

@app.route('/api/conversation/<conversation_id>', methods=['GET'])
def get_conversation(conversation_id):
    """Get conversation history."""
    try:
        history = conversation_manager.get_conversation_history(
            conversation_id,
            include_metadata=True
        )
        
        if not history:
            return jsonify({
                'error': 'Conversation not found',
                'status': 'error'
            }), 404
        
        return jsonify({
            'conversation_id': conversation_id,
            'messages': history,
            'status': 'success'
        })
    
    except Exception as e:
        app.logger.error(f"Error getting conversation: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Failed to retrieve conversation',
            'status': 'error'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'version': '1.0.0',
        'services': {
            'sentiment_analyzer': 'operational',
            'conversation_manager': 'operational',
            'response_generator': 'operational'
        }
    })

# Error handlers
@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        'error': 'Rate limit exceeded',
        'status': 'error'
    }), 429

@app.errorhandler(404)
def not_found_handler(e):
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'error'
    }), 404

# Initialize the app
if __name__ == '__main__':
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    # Run the app
    app.run(host='0.0.0.0', port=5000, debug=config.DEBUG)
