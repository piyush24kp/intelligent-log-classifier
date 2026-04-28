"""FastAPI backend for the hybrid log classifier."""
from __future__ import annotations
import os
import sys
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from pipeline.hybrid_classifier import HybridClassifier, ClassificationResult

app = FastAPI(
    title="Log Classifier API",
    description="Hybrid Regex + ML + LLM log classifier",
    version="1.0.0",
)

_classifier: HybridClassifier | None = None


def get_classifier() -> HybridClassifier:
    global _classifier
    if _classifier is None:
        _classifier = HybridClassifier()
    return _classifier


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    method: Literal["regex", "ml", "llm"]


class BatchClassifyRequest(BaseModel):
    texts: list[str]


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    result: ClassificationResult = get_classifier().classify(req.text)
    return ClassifyResponse(
        label=result.label,
        confidence=round(result.confidence, 4),
        method=result.method,
    )


@app.post("/classify/batch", response_model=BatchClassifyResponse)
def classify_batch(req: BatchClassifyRequest):
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    if len(req.texts) > 500:
        raise HTTPException(status_code=422, detail="Maximum 500 texts per batch")
    results = get_classifier().classify_batch(req.texts)
    return BatchClassifyResponse(
        results=[
            ClassifyResponse(label=r.label, confidence=round(r.confidence, 4), method=r.method)
            for r in results
        ]
    )
