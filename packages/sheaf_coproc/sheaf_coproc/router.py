"""
Zero-dependency OpenAI-compatible Semantic Action Router for SheafCoProcessor.
Works out-of-the-box with local LM Studio (http://localhost:1234/v1), Ollama,
vLLM, or OpenAI APIs using Python's standard library urllib.
"""

import json
import urllib.request
from typing import Optional, Sequence


class OpenAICompatibleRouter:
    """Routes plain-English sentences into discrete operator labels via any OpenAI-compatible LLM endpoint."""

    def __init__(
        self,
        labels: Sequence[str],
        base_url: str = "http://localhost:1234/v1",
        model: str = "local-model",
        api_key: Optional[str] = None,
        default_label: Optional[str] = None,
        timeout_sec: float = 30.0,
    ):
        self.labels = [lbl.upper() for lbl in labels]
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "not-needed"
        self.default_label = (default_label or self.labels[-1]).upper()
        self.timeout_sec = timeout_sec
        self.system_prompt = (
            "Classify the user's sentence into EXACTLY ONE of these labels:\n"
            + ", ".join(self.labels)
            + "\nReply with ONLY the single label."
        )

    def parse_response(self, raw_text: str) -> str:
        cleaned = raw_text.strip().upper()
        for lbl in self.labels:
            if lbl in cleaned:
                return lbl
        return self.default_label

    def classify(self, sentence: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 12,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": sentence},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return self.parse_response(content)
