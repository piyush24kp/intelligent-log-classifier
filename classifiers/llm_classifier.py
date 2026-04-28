"""LLM fallback classifier using Groq (Deepseek or Qwen)."""
import os
import re
import sys
from groq import Groq

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import GROQ_API_KEY, GROQ_MODEL, CLASSES

_SYSTEM_PROMPT = """You are an expert log classification system. Classify the given log message into exactly one of these categories:

1. Security Alert — logs related to unauthorized access, login failures, intrusion attempts, brute force attacks, suspicious activity, privilege escalation, DDoS, firewall events, or any security threat.

2. Resource Usage — logs reporting system resource metrics such as CPU, memory (RAM), disk, network bandwidth, I/O, cache, heap, GPU utilization, container limits, or performance thresholds.

3. Workflow Error — logs indicating a failed or errored business process: job failures, pipeline aborts, escalation rule failures, deployment rollbacks, SLA breaches, task assignment failures, integration errors, or any workflow/orchestration problem.

Examples:
- "Multiple login failures on user 9052" → Security Alert
- "phys_ram=64172MB used_ram=512MB phys_disk=15GB" → Resource Usage
- "Escalation rule execution failed for ticket ID 9807 - undefined escalation level" → Workflow Error
- "CPU at 95% on server-12" → Resource Usage
- "Unauthorized access attempt from 192.168.1.5" → Security Alert
- "Deployment pipeline-3 rolled back due to health check failure" → Workflow Error

Respond with ONLY the category name, nothing else. Do not explain or add punctuation."""


class LLMClassifier:
    def __init__(self):
        self._client = Groq(api_key=GROQ_API_KEY)

    def classify(self, text: str) -> str:
        """Return the predicted label. Falls back to 'Workflow Error' on parse failure."""
        response = self._client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": f"Log message: {text}"},
            ],
            temperature=0.0,
            max_tokens=20,
        )
        raw = response.choices[0].message.content.strip()
        return _parse_label(raw)


def _parse_label(raw: str) -> str:
    for cls in CLASSES:
        if cls.lower() in raw.lower():
            return cls
    # Fuzzy fallback by keyword
    lower = raw.lower()
    if any(k in lower for k in ["security", "alert", "intrusion", "login", "auth"]):
        return "Security Alert"
    if any(k in lower for k in ["resource", "memory", "cpu", "disk", "usage"]):
        return "Resource Usage"
    return "Workflow Error"


if __name__ == "__main__":
    clf = LLMClassifier()
    samples = [
        "Something unusual happened on the auth server yesterday evening",
        "The JVM heap is consuming 97% of available memory on node-5",
        "The approval process for request WF-442 has been stalled for 3 days",
    ]
    for s in samples:
        label = clf.classify(s)
        print(f"{label:20s} | {s}")
