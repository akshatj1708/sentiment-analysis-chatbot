#!/usr/bin/env python3
"""
Main entry point for the Sentiment Analysis Chatbot application.
"""
import os
import sys
import logging
from pathlib import Path
from app import app, config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/app.log')
    ]
)

def ensure_directories():
    """Ensure required directories exist."""
    directories = ['logs', 'cache', 'data']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def check_requirements():
    """Check if all required dependencies are installed."""
    try:
        import torch
        import flask
        import nltk
        # Add more imports as needed
        return True
    except ImportError as e:
        logging.error(f"Missing required dependency: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('vader_lexicon', quiet=True)
        return True
    except Exception as e:
        logging.error(f"Failed to download NLTK data: {e}")
        return False

def main():
    """Main function to run the application."""
    # Ensure required directories exist
    ensure_directories()
    
    # Check requirements
    if not check_requirements():
        print("Error: Some required dependencies are missing. Please install them using:")
        print("pip install -r requirements.txt")
        return 1
    
    # Download NLTK data
    print("Downloading NLTK data...")
    if not download_nltk_data():
        print("Warning: Failed to download some NLTK data. Some features may not work correctly.")
    
    # Print startup information
    print("\n" + "="*50)
    print(f"Starting Sentiment Analysis Chatbot (v1.0.0)")
    print(f"Environment: {config.ENV}")
    print(f"Debug mode: {config.DEBUG}")
    print(f"Sentiment Engine: {config.SENTIMENT_ENGINE}")
    print("="*50 + "\n")
    
    # Run the Flask app
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG,
        use_reloader=config.DEBUG
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
