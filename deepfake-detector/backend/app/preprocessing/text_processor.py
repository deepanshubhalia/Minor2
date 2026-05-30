"""Text Preprocessing Module - Tokenization and feature extraction"""
import numpy as np
import re
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

SUSPICIOUS_PATTERNS = [
    r'\b(breaking|exclusive|shocking|bombshell|urgent|leaked|exposed|secret|hidden|proof|confirmed)\b',
    r'\b(never before|you won\'t believe|share before deleted|they don\'t want you to know)\b',
    r'\b(100%|absolutely|definitely|always|never|everyone|nobody|completely)\b',
    r'[A-Z]{4,}',  # excessive caps
    r'(!{2,}|\?{2,})',  # multiple punctuation
]

class TextProcessor:
    def __init__(self):
        self.max_length = 512
        self.vocab_size = 30522  # BERT vocab size
        logger.info("TextProcessor initialized")

    def process(self, text: str) -> Dict:
        cleaned = self._clean(text)
        tokens = self._tokenize(cleaned)
        embedding = self._get_embedding(cleaned)
        suspicious = self._detect_suspicious(text)
        return {
            "original": text,
            "cleaned": cleaned,
            "tokens": tokens[:100],
            "embedding": embedding,
            "suspicious_phrases": suspicious,
            "length": len(tokens),
            "has_excessive_caps": bool(re.search(r'[A-Z]{4,}', text)),
            "exclamation_count": text.count('!')
        }

    def _clean(self, text: str) -> str:
        text = re.sub(r'http\S+', '[URL]', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b\w+\b|[^\w\s]', text.lower())
        return tokens[:self.max_length]

    def _get_embedding(self, text: str) -> np.ndarray:
        # Deterministic embedding based on text hash (in production: BERT encoder)
        seed = hash(text) % (2**31)
        rng = np.random.RandomState(abs(seed))
        return rng.randn(768).astype(np.float32)

    def _detect_suspicious(self, text: str) -> List[str]:
        found = []
        for pattern in SUSPICIOUS_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            found.extend(matches[:3])
        return list(set(found))[:10]
