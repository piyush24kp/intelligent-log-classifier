"""Hybrid orchestrator: Regex → ML → LLM."""
from __future__ import annotations
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import ML_CONFIDENCE_THRESHOLD
from classifiers.regex_classifier import RegexClassifier
from classifiers.ml_classifier import MLClassifier
from classifiers.llm_classifier import LLMClassifier


@dataclass
class ClassificationResult:
    label: str
    confidence: float  # 1.0 for regex/llm, actual prob for ML
    method: str        # "regex" | "ml" | "llm"


class HybridClassifier:
    def __init__(self, ml_threshold: float = ML_CONFIDENCE_THRESHOLD):
        self._regex = RegexClassifier()
        self._ml = MLClassifier()
        self._llm: LLMClassifier | None = None  # lazy-init (requires API key)
        self._threshold = ml_threshold

    def _get_llm(self) -> LLMClassifier:
        if self._llm is None:
            self._llm = LLMClassifier()
        return self._llm

    def classify(self, text: str) -> ClassificationResult:
        # Tier 1: Regex
        label = self._regex.classify(text)
        if label is not None:
            return ClassificationResult(label=label, confidence=1.0, method="regex")

        # Tier 2: ML
        label, confidence = self._ml.classify(text)
        if confidence >= self._threshold:
            return ClassificationResult(label=label, confidence=confidence, method="ml")

        # Tier 3: LLM fallback
        label = self._get_llm().classify(text)
        return ClassificationResult(label=label, confidence=1.0, method="llm")

    def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        results = []
        # Split by what can go through regex first
        remaining_indices = []
        remaining_texts = []

        for i, text in enumerate(texts):
            label = self._regex.classify(text)
            if label is not None:
                results.append((i, ClassificationResult(label=label, confidence=1.0, method="regex")))
            else:
                remaining_indices.append(i)
                remaining_texts.append(text)

        # Batch ML for non-regex texts
        if remaining_texts:
            ml_results = self._ml.classify_batch(remaining_texts)
            llm_indices = []
            llm_texts = []

            for idx, (text, (label, conf)) in zip(remaining_indices, zip(remaining_texts, ml_results)):
                if conf >= self._threshold:
                    results.append((idx, ClassificationResult(label=label, confidence=conf, method="ml")))
                else:
                    llm_indices.append(idx)
                    llm_texts.append(text)

            # LLM for low-confidence texts (one at a time — API calls)
            for idx, text in zip(llm_indices, llm_texts):
                label = self._get_llm().classify(text)
                results.append((idx, ClassificationResult(label=label, confidence=1.0, method="llm")))

        # Sort by original order
        results.sort(key=lambda x: x[0])
        return [r for _, r in results]


if __name__ == "__main__":
    clf = HybridClassifier()
    samples = [
        "Multiple login failures occurred on user 9052 account",
        "[instance: bf8a4] Total memory: 64172 MB, used: 512.00 MB",
        "Escalation rule execution failed for ticket ID 9807 - undefined escalation level",
        "CPU at 95% on server-12",
        "Something about a failed process that doesn't match any pattern clearly",
    ]
    print(f"{'Method':<8} {'Confidence':>10}  {'Label':<20}  Log")
    print("-" * 90)
    for s in samples:
        r = clf.classify(s)
        print(f"{r.method:<8} {r.confidence:>10.2%}  {r.label:<20}  {s}")
