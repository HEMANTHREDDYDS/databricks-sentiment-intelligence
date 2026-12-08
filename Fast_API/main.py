import os
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from databricks.sdk import WorkspaceClient

app = FastAPI(
    title="Sentiment Intelligence API",
    description="Customer Sentiment Analysis using Databricks",
    version="2.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

workspace = WorkspaceClient()

ENDPOINT_NAME = os.environ.get("SERVING_ENDPOINT", "replace_with_endpoint")


# Input schemas

class ReviewRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=10000
    )


class BatchRequest(BaseModel):
    reviews: list[str] = Field(
        min_length=1,
        max_length=100
    )


# Model inference function

def predict_sentiment(reviews):

    if any(
        not text.strip() or len(text) > 10000
        for text in reviews
    ):
        raise HTTPException(
            status_code=422,
            detail="Invalid review text"
        )

    try:

        response = workspace.serving_endpoints.query(
            name=ENDPOINT_NAME,
            dataframe_records=[
                {"text": text}
                for text in reviews
            ]
        )

        if not response.predictions:
            raise ValueError("Empty model response")

        return response.predictions

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=502,
            detail="Model serving request failed"
        )


# Home endpoint

@app.get("/")
def home():

    return {
        "message": "Sentiment Intelligence API",
        "version": "2.0.0"
    }


# Health endpoint

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "serving_endpoint": ENDPOINT_NAME
    }


# Single prediction

@app.post("/predict")
def predict(request: ReviewRequest):

    result = predict_sentiment(
        [request.text]
    )

    return result[0]


# Batch prediction

@app.post("/predict/batch")
def batch_predict(request: BatchRequest):

    results = predict_sentiment(
        request.reviews
    )

    return {
        "total_reviews": len(results),
        "predictions": results
    }