# Sentiment Analysis Chatbot

<div align="center">
  <p>
    <a href="#">
      <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python Version">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/Flask-2.3.3-green" alt="Flask Version">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
    </a>
  </p>
</div>

A lightweight yet powerful sentiment analysis chatbot that understands and responds to user messages based on emotional tone. Built with Python and Flask, this application provides real-time sentiment analysis with a simple web interface.

## ✨ Features

- **Real-time Sentiment Analysis**: Instantly analyzes text for positive, negative, or neutral sentiment
- **Dual Analysis Engines**: Supports both VADER and TextBlob for comprehensive sentiment analysis
- **Interactive Web Interface**: Clean, responsive chat interface for easy interaction
- **RESTful API**: Simple HTTP endpoints for easy integration with other applications
- **Lightweight & Fast**: Minimal dependencies for quick deployment and execution
- **Multi-language Support**: Built-in support for multiple languages
- **Emoji Interpretation**: Properly understands and processes emojis in messages

## 🌟 Features

### Core Functionality
- **Real-time Sentiment Analysis**: Analyzes user messages to detect emotional tone (positive, negative, neutral)
- **Context-Aware Responses**: Maintains conversation context for more natural interactions
- **Multi-language Support**: Detects and processes multiple languages
- **Active Learning**: Improves over time by learning from user feedback
- **Emoji Support**: Properly handles and interprets emojis in messages

### Technical Features
- **Modular Architecture**: Clean separation of concerns with distinct components
- **RESTful API**: Built with Flask for easy integration
- **Rate Limiting**: Prevents abuse with configurable rate limits
- **Caching**: Implements caching for better performance
- **Logging**: Comprehensive logging for debugging and monitoring
- **Thread-Safe**: Handles concurrent requests efficiently

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git (optional, for version control)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/sentiment-chatbot.git
   cd sentiment-chatbot
   ```

2. **Set up a virtual environment**
   ```bash
   # Create virtual environment
   python -m venv venv
   
   # Activate virtual environment
   # Windows:
   venv\Scripts\activate
   # Unix or MacOS:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python run.py
   ```

5. **Access the web interface**
   Open your browser and go to [http://localhost:5000](http://localhost:5000)

### First Run
On first launch, the application will automatically download required NLTK data and create necessary directories.

### Using Docker

1. Build and start the services:
   ```bash
   docker-compose up --build
   ```

2. The application will be available at `http://localhost:5000`

## 🚀 Deployment

### Heroku

[![Deploy](https://www.herokucdn.com/deploy/button.svg)](https://heroku.com/deploy?template=https://github.com/yourusername/sentiment-chatbot)

1. Install the [Heroku CLI](https://devcenter.heroku.com/articles/heroku-cli)
2. Login to Heroku:
   ```bash
   heroku login
   ```
3. Create a new Heroku app:
   ```bash
   heroku create your-app-name
   ```
4. Deploy your code:
   ```bash
   git push heroku main
   ```

### AWS Elastic Beanstalk

1. Install the [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
2. Configure your AWS credentials:
   ```bash
   aws configure
   ```
3. Deploy using the EB CLI:
   ```bash
   eb init -p python-3.8 sentiment-chatbot
   eb create sentiment-chatbot-env
   ```
   ```bash
   python -m app.core.download_models
   ```

## 🛠 Usage

### Basic Usage

```python
from app.core.sentiment_analyzer import SentimentAnalyzer

# Initialize with default settings (VADER)
analyzer = SentimentAnalyzer()

# Analyze sentiment
result = analyzer.analyze_sentiment("I love this product! It's amazing!")
print(f"Sentiment: {result['label']} (Score: {result['score']:.2f})")
```

### Using Different Engines

```python
# Use TextBlob
analyzer = SentimentAnalyzer(engine='textblob')

# Use BERT (requires transformers)
analyzer = SentimentAnalyzer(engine='bert', model_path='distilbert-base-uncased')
```

### Ensemble Analysis

```python
# Create an ensemble of models
analyzer = SentimentAnalyzer(
    ensemble_config={
        'method': 'weighted',  # or 'voting', 'stacking'
        'weights': 'confidence',  # or 'uniform', 'performance', 'adaptive'
        'models': [
            {'engine': 'vader'},
            {'engine': 'textblob'},
            {'engine': 'bert', 'config': {'model_path': 'distilbert-base-uncased'}}
        ]
    }
)
```

### Web API

Start the FastAPI server:

```bash
uvicorn app.api.fastapi_app:app --reload
```

API Endpoints:
- `POST /analyze`: Analyze single text
- `POST /analyze/batch`: Analyze multiple texts
- `GET /health`: Service health check

## 📊 Model Performance

### Supported Engines

| Engine | Speed | Accuracy | Best For |
|--------|-------|----------|-----------|
| VADER | ⚡⚡⚡⚡⚡ | ⚡⚡⚡ | Social media, short texts |
| TextBlob | ⚡⚡⚡⚡ | ⚡⚡ | General purpose |
| BERT | ⚡ | ⚡⚡⚡⚡⚡ | High-accuracy analysis |
| Ensemble | ⚡⚡ | ⚡⚡⚡⚡⚡ | Production use |

## 🧠 Advanced Features

### Active Learning

Enable continuous learning from user feedback:

```python
analyzer = SentimentAnalyzer(
    engine='bert',
    enable_active_learning=True,
    active_learning_config={
        'feedback_threshold': 100,  # Train after 100 feedbacks
        'retrain_interval': 3600,  # 1 hour between retraining
        'uncertainty_threshold': 0.3  # Only keep uncertain samples
    }
)

# Add feedback
analyzer.add_feedback(
    text="This product is okay, I guess.",
    label='neutral',
    predicted_label='positive',
    confidence=0.8
)
```

### Custom Model Training

Fine-tune BERT on your dataset:

```python
from app.core.model_training import ModelTrainer

trainer = ModelTrainer(
    model_name='distilbert-base-uncased',
    output_dir='./models/custom_model'
)

# Train on your dataset
trainer.train(
    train_texts=["I love this", "I hate that"],
    train_labels=['positive', 'negative'],
    eval_texts=["It's okay"],
    eval_labels=['neutral']
)
```

## 📦 Project Structure

```
sentiment-chatbot/
├── app/
│   ├── __init__.py         # Flask application factory and routes
│   ├── api/
│   │   └── fastapi_app.py  # Alternative FastAPI implementation
│   ├── core/
│   │   ├── __init__.py
│   │   ├── active_learning.py  # Active learning implementation
│   │   ├── conversation_manager.py  # Manages conversation state
│   │   ├── response_generator.py    # Generates context-aware responses
│   │   └── sentiment_analyzer.py    # Core sentiment analysis logic
│   └── templates/
│       └── index.html      # Web interface
├── config.py               # Configuration settings
├── requirements.txt        # Production dependencies
├── requirements-dev.txt    # Development dependencies
└── run.py                 # Application entry point
```

## 📚 API Documentation

### Base URL
All API endpoints are relative to `http://localhost:5000/api` when running locally.

### Endpoints

#### Analyze Text
```
POST /api/analyze
```
Analyzes the sentiment of the provided text.

**Request:**
```http
POST /api/analyze
Content-Type: application/json

{
  "text": "I love this product! It's amazing!"
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "text": "I love this product! It's amazing!",
    "sentiment": "positive",
    "confidence": 0.95,
    "engine": "vader"
  }
}
```

#### Chat Endpoint
```
POST /api/chat
```
Engages in a conversation with context awareness.

**Request:**
```http
POST /api/chat
Content-Type: application/json

{
  "message": "How are you?",
  "conversation_id": "optional-conversation-id"
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "response": "I'm doing well, thank you for asking!",
    "sentiment": "positive",
    "conversation_id": "generated-or-provided-id"
  }
}
```

#### Process Chat Message
```
POST /api/chat
```
Process a chat message and get a sentiment-based response.

**Request:**
```json
{
  "message": "I'm feeling great today!",
  "conversation_id": "optional-conversation-id"
}
```

**Response:**
```json
{
  "response": "I'm glad to hear you're feeling great!",
  "sentiment": "positive",
  "confidence": 0.95,
  "conversation_id": "generated-or-provided-id"
}
```

#### Get Conversation History
```
GET /api/conversation/<conversation_id>
```
Retrieve the history of a conversation.

**Response:**
```json
{
  "conversation_id": "conversation-123",
  "messages": [
    {
      "text": "Hello!",
      "sentiment": "neutral",
      "timestamp": "2023-01-01T12:00:00Z"
    },
    {
      "text": "I'm feeling great!",
      "sentiment": "positive",
      "confidence": 0.95,
      "timestamp": "2023-01-01T12:00:05Z"
    }
  ]
}
```

#### Health Check
```
GET /api/health
```
Check if the API is running.

**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "timestamp": "2023-01-01T12:00:00Z"
}
```

### Error Responses

#### 400 Bad Request
```json
{
  "error": "Invalid request",
  "message": "Message cannot be empty"
}
```

#### 401 Unauthorized
```json
{
  "error": "Unauthorized",
  "message": "API key is missing or invalid"
}
```

#### 429 Too Many Requests
```json
{
  "error": "Rate limit exceeded",
  "message": "100 requests per day allowed"
}
```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the root directory with the following variables:

```env
# Application Settings
FLASK_ENV=development
SECRET_KEY=your-secret-key-here

# Sentiment Analysis
SENTIMENT_ENGINE=vader  # Options: vader, textblob
LOG_LEVEL=INFO

# Rate Limiting (optional)
RATE_LIMIT=100 per day;20 per hour
```

### Configuration Options

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `FLASK_ENV` | string | `development` | Application environment (`development` or `production`) |
| `SECRET_KEY` | string | Randomly generated | Secret key for session security |
| `SENTIMENT_ENGINE` | string | `vader` | Sentiment analysis engine (`vader` or `textblob`) |
| `LOG_LEVEL` | string | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `RATE_LIMIT` | string | `100 per day;20 per hour` | Rate limiting configuration |

| Variable | Description | Default |
|----------|-------------|---------|
| `FLASK_ENV` | Environment (development/production) | `development` |
| `SECRET_KEY` | Secret key for session management | Randomly generated |
| `SENTIMENT_ENGINE` | Sentiment analysis engine (`vader` or `textblob`) | `vader` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `RATE_LIMIT` | Rate limit for API requests | `100 per day;20 per hour` |
| `CACHE_TYPE` | Cache type (`SimpleCache`, `RedisCache`, etc.) | `SimpleCache` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379/0` |
| `SUPPORTED_LANGUAGES` | Comma-separated list of supported languages | `en,es,fr,de` |
| `DEFAULT_LANGUAGE` | Default language | `en` |

### Configuration Files

- `config.py`: Main configuration file with default settings
- `.env`: Environment-specific settings (not version controlled)
- `.env.example`: Example environment file (copy to `.env` and customize)

### Environment Variables

```env
# Model Settings
MODEL_PATH=./models/bert-base-uncased
MAX_SEQ_LENGTH=128
BATCH_SIZE=32

# API Settings
HOST=0.0.0.0
PORT=8000
DEBUG=True

# Caching
REDIS_URL=redis://localhost:6379/0
CACHE_TTL=3600
```

## 🚀 Deployment

### Docker

```bash
docker build -t sentiment-analyzer .
docker run -p 8000:8000 sentiment-analyzer
```

### Kubernetes

```bash
kubectl apply -f k8s/
```

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details.

## 📄 Documentation

For full documentation, see [docs/](docs/).

## 📧 Contact

For questions or support, please open an issue or contact [akshatj1705@gmail.com](mailto:akshatj1705@gmail.com).
