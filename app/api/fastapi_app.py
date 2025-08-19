"""
FastAPI integration for the sentiment analyzer.

This module provides a FastAPI application that exposes the sentiment analyzer
as a RESTful API with support for both synchronous and asynchronous endpoints.
"""

from typing import Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.sentiment_analyzer import SentimentAnalyzer, SentimentScores

# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="REST API for sentiment analysis with support for multiple engines",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the analyzer with default settings
analyzer = SentimentAnalyzer()

# Request/Response Models
class SentimentRequest(BaseModel):
    """Request model for sentiment analysis."""
    text: Union[str, List[str]] = Field(
        ...,
        description="Text or list of texts to analyze"
    )
    context: Optional[List[str]] = Field(
        None,
        description="Optional context for the analysis"
    )
    engine: Optional[str] = Field(
        None,
        description="Sentiment analysis engine to use (vader, textblob, bert)"
    )
    batch_size: Optional[int] = Field(
        None,
        description="Batch size for processing multiple texts"
    )

class SentimentResponse(BaseModel):
    """Response model for sentiment analysis."""
    text: str
    sentiment: SentimentScores

class BatchSentimentResponse(BaseModel):
    """Response model for batch sentiment analysis."""
    results: List[SentimentResponse]

# API Endpoints
@app.get("/")
async def root() -> Dict[str, str]:
    """Root endpoint with API information."""
    return {
        "name": "Sentiment Analysis API",
        "version": "1.0.0",
        "available_engines": ["vader", "textblob", "bert"],
        "current_engine": analyzer.engine,
    }

@app.post("/analyze", response_model=Union[SentimentResponse, BatchSentimentResponse])
async def analyze_sentiment(request: SentimentRequest):
    """
    Analyze sentiment of the provided text(s).
    
    Supports both single text and batch processing.
    """
    try:
        # Get the appropriate analyzer instance
        current_analyzer = analyzer
        if request.engine and request.engine != analyzer.engine:
            current_analyzer = SentimentAnalyzer(engine=request.engine)
        
        # Process the request
        if isinstance(request.text, str):
            # Single text analysis
            sentiment = current_analyzer.analyze_sentiment(
                request.text,
                context=request.context
            )
            return {
                "text": request.text,
                "sentiment": sentiment
            }
        else:
            # Batch processing
            results = []
            sentiments = current_analyzer.analyze_sentiment_batch(
                request.text,
                context=request.context,
                batch_size=request.batch_size
            )
            
            for text, sentiment in zip(request.text, sentiments):
                results.append({
                    "text": text,
                    "sentiment": sentiment
                })
            
            return {"results": results}
            
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/engines/{engine}/health")
async def check_engine_health(engine: str) -> Dict[str, bool]:
    """Check if the specified engine is available and healthy."""
    try:
        # Try to initialize the engine
        test_analyzer = SentimentAnalyzer(engine=engine, warmup=False)
        return {"available": True, "engine": engine}
    except Exception as e:
        return {"available": False, "engine": engine, "error": str(e)}

# Add startup event to warm up the model
@app.on_event("startup")
async def startup_event():
    """Warm up the model on startup."""
    try:
        analyzer.warmup()
    except Exception as e:
        print(f"Warning: Model warmup failed: {e}")

# Add health check endpoint
@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}

# Example usage:
# uvicorn app.api.fastapi_app:app --reload --host 0.0.0.0 --port 8000
