from textblob import TextBlob
import random
import nltk
from nltk.corpus import stopwords
from typing import Dict, Tuple, List

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')

class SentimentChatbot:
    def __init__(self):
        # Initialize stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Define responses based on sentiment
        self.responses = {
            'positive': [
                "I'm glad you're feeling positive! How can I assist you further?",
                "That's wonderful to hear! What else can I help you with?",
                "Great! Is there anything specific you'd like to know?"
            ],
            'negative': [
                "I'm sorry to hear that. Let me help you with your concern.",
                "I understand this might be frustrating. Let's see how we can resolve this.",
                "I apologize for the inconvenience. Could you tell me more about what's bothering you?"
            ],
            'neutral': [
                "I see. How can I assist you today?",
                "Got it. What would you like to know more about?",
                "I understand. How may I help you further?"
            ]
        }
    
    def analyze_sentiment(self, text: str) -> Tuple[float, str]:
        """
        Analyze the sentiment of the input text.
        Returns a tuple of (polarity, sentiment_label)
        """
        analysis = TextBlob(text)
        
        # Get polarity score (-1 to 1)
        polarity = analysis.sentiment.polarity
        
        # Categorize sentiment
        if polarity > 0.2:
            return polarity, 'positive'
        elif polarity < -0.2:
            return polarity, 'negative'
        else:
            return polarity, 'neutral'
    
    def get_response(self, user_input: str) -> str:
        """
        Generate a response based on the sentiment of the user's input.
        """
        # Clean and preprocess the input
        cleaned_input = ' '.join([word.lower() for word in user_input.split() 
                                if word.lower() not in self.stop_words])
        
        # Get sentiment
        polarity, sentiment = self.analyze_sentiment(cleaned_input)
        
        # Select a random response based on sentiment
        response = random.choice(self.responses[sentiment])
        
        return {
            'response': response,
            'sentiment': sentiment,
            'polarity': round(polarity, 2)
        }

def main():
    # Initialize the chatbot
    chatbot = SentimentChatbot()
    
    print("Welcome to the Sentiment-Aware Chatbot!")
    print("Type 'quit' to exit the conversation.\n")
    
    while True:
        # Get user input
        user_input = input("You: ")
        
        # Check for exit condition
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Chatbot: Goodbye! Have a great day!")
            break
        
        # Get and display response
        result = chatbot.get_response(user_input)
        print(f"\n[Sentiment: {result['sentiment'].upper()} (Score: {result['polarity']})]")
        print(f"Chatbot: {result['response']}\n")

if __name__ == "__main__":
    main()
