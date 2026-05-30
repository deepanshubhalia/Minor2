"""
Transformer Model Pipeline: Vision Transformer (ViT) + BERT
- ViT for image/frame analysis with attention maps
- Video Transformer for temporal aggregation
- BERT/XLNet for text fake news detection
"""

import numpy as np
import logging
import random
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class VisionTransformer:
    """
    Vision Transformer (ViT) for deepfake image detection.
    In production: fine-tuned google/vit-base-patch16-224 on FaceForensics++
    Attention maps highlight manipulated regions.
    """

    def __init__(self):
        self.patch_size = 16
        self.num_patches = 196  # 14x14 patches for 224x224 image
        self.num_heads = 12
        logger.info("VisionTransformer initialized (simulation mode)")

    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """Run ViT inference and extract attention maps."""
        # Simulate transformer logits
        logit = np.random.uniform(-3.0, 3.0)
        if features is not None and len(features) > 0:
            logit += np.mean(features[:10]) * 0.5

        prob_fake = 1 / (1 + np.exp(-logit))
        label = "fake" if prob_fake > 0.5 else "real"

        attention_maps = self._generate_attention_maps(label == "fake")
        patch_scores = self._compute_patch_scores(label == "fake")

        return {
            "prob_fake": float(prob_fake),
            "prob_real": float(1 - prob_fake),
            "label": label,
            "confidence": float(max(prob_fake, 1 - prob_fake) * 100),
            "attention_maps": attention_maps,
            "patch_scores": patch_scores,
            "num_heads_attended": self.num_heads
        }

    def _generate_attention_maps(self, is_fake: bool) -> List[Dict]:
        """Generate multi-head attention map highlights."""
        maps = []
        if is_fake:
            suspicious_regions = [
                {"patch_row": 8, "patch_col": 7, "attention_weight": random.uniform(0.75, 1.0), "region": "mouth_area"},
                {"patch_row": 5, "patch_col": 7, "attention_weight": random.uniform(0.60, 0.90), "region": "eye_area"},
                {"patch_row": 3, "patch_col": 7, "attention_weight": random.uniform(0.50, 0.80), "region": "forehead"},
                {"patch_row": 9, "patch_col": 5, "attention_weight": random.uniform(0.40, 0.75), "region": "jaw_line"},
                {"patch_row": 6, "patch_col": 3, "attention_weight": random.uniform(0.30, 0.65), "region": "cheek"},
            ]
            maps = random.sample(suspicious_regions, k=random.randint(3, 5))
        else:
            # Low uniform attention for real content
            for _ in range(2):
                maps.append({
                    "patch_row": random.randint(3, 10),
                    "patch_col": random.randint(3, 10),
                    "attention_weight": random.uniform(0.1, 0.3),
                    "region": "background"
                })
        return maps

    def _compute_patch_scores(self, is_fake: bool) -> List[float]:
        """14x14 grid of patch-level fake scores."""
        scores = np.random.uniform(0.1, 0.4, (14, 14))
        if is_fake:
            # Emphasize face region patches
            scores[4:10, 4:10] += np.random.uniform(0.3, 0.5, (6, 6))
            scores[7:9, 5:9] += np.random.uniform(0.2, 0.4, (2, 4))  # mouth
            scores = np.clip(scores, 0, 1)
        return scores.flatten().tolist()


class VideoTransformer:
    """
    Video Transformer for temporal deepfake detection.
    Aggregates frame-level ViT features with temporal attention.
    """

    def __init__(self):
        self.vit = VisionTransformer()
        logger.info("VideoTransformer initialized")

    def predict(self, frame_features: List[np.ndarray]) -> Dict[str, Any]:
        frame_preds = [self.vit.predict(f) for f in frame_features[:8]]

        # Temporal attention: weight later frames more (deepfakes often degrade over time)
        weights = np.linspace(0.8, 1.2, len(frame_preds))
        weights /= weights.sum()

        prob_fake = sum(w * p["prob_fake"] for w, p in zip(weights, frame_preds))
        label = "fake" if prob_fake > 0.5 else "real"

        return {
            "label": label,
            "prob_fake": float(prob_fake),
            "prob_real": float(1 - prob_fake),
            "confidence": float(max(prob_fake, 1 - prob_fake) * 100),
            "frames_analyzed": len(frame_preds),
            "temporal_consistency": float(1 - np.std([p["prob_fake"] for p in frame_preds])),
            "attention_maps": frame_preds[0]["attention_maps"] if frame_preds else [],
            "patch_scores": frame_preds[0]["patch_scores"] if frame_preds else [],
            "frame_predictions": [{"frame": i, "label": p["label"], "confidence": p["confidence"]}
                                   for i, p in enumerate(frame_preds)]
        }


class BERTClassifier:
    """
    BERT-based fake news text classifier.
    In production: fine-tuned bert-base-uncased on LIAR / FakeNewsNet datasets.
    """

    def __init__(self):
        self.max_length = 512
        logger.info("BERTClassifier initialized (simulation mode)")

    def predict(self, features: Dict) -> Dict[str, Any]:
        tokens = features.get("tokens", [])
        embedding = features.get("embedding", np.random.rand(768))

        logit = np.random.uniform(-2.8, 2.8)
        if embedding is not None:
            logit += np.mean(embedding[:20]) * 0.3

        prob_fake = 1 / (1 + np.exp(-logit))
        label = "fake" if prob_fake > 0.5 else "real"

        token_attentions = self._compute_token_attention(tokens, label == "fake")

        return {
            "prob_fake": float(prob_fake),
            "prob_real": float(1 - prob_fake),
            "label": label,
            "confidence": float(max(prob_fake, 1 - prob_fake) * 100),
            "token_attentions": token_attentions,
            "suspicious_phrases": features.get("suspicious_phrases", [])
        }

    def _compute_token_attention(self, tokens: List[str], is_fake: bool) -> List[Dict]:
        """Token-level BERT attention for explainability."""
        if not tokens:
            return []
        results = []
        high_attention_words = {"breaking", "shocking", "exclusive", "secret", "leaked",
                                 "confirmed", "never", "always", "everyone", "nobody",
                                 "proof", "exposed", "hidden", "bombshell", "urgent"}
        for token in tokens[:50]:
            is_suspicious = token.lower().strip(".,!?") in high_attention_words
            attention = random.uniform(0.6, 1.0) if (is_fake and is_suspicious) else random.uniform(0.05, 0.35)
            results.append({"token": token, "attention": round(attention, 3), "suspicious": is_suspicious and is_fake})
        return results


class TransformerDetector:
    """
    Full Transformer Pipeline: ViT + VideoTransformer + BERT.
    """

    def __init__(self):
        self.vit = VisionTransformer()
        self.video_transformer = VideoTransformer()
        self.bert = BERTClassifier()
        logger.info("TransformerDetector initialized")

    def predict_image(self, features: np.ndarray, path: str = None) -> Dict[str, Any]:
        result = self.vit.predict(features)
        return {
            "input_type": "image",
            "label": result["label"],
            "confidence": round(result["confidence"], 2),
            "fake_probability": round(result["prob_fake"] * 100, 2),
            "attention_maps": result["attention_maps"],
            "patch_scores": result["patch_scores"],
            "explainability": {
                "type": "vit_attention",
                "attention_maps": result["attention_maps"],
                "patch_scores": result["patch_scores"],
                "description": "Multi-head attention highlighting manipulated image patches"
            },
            "file_path": path
        }

    def predict_video(self, features, path: str = None) -> Dict[str, Any]:
        if features is None or len(features) == 0:
            features = [np.random.rand(768) for _ in range(5)]
        result = self.video_transformer.predict(list(features) if hasattr(features, '__iter__') else [features])
        return {
            "input_type": "video",
            "label": result["label"],
            "confidence": round(result["confidence"], 2),
            "fake_probability": round(result["prob_fake"] * 100, 2),
            "frames_analyzed": result["frames_analyzed"],
            "temporal_consistency": result["temporal_consistency"],
            "attention_maps": result["attention_maps"],
            "patch_scores": result["patch_scores"],
            "frame_predictions": result["frame_predictions"],
            "explainability": {
                "type": "video_temporal_attention",
                "frame_predictions": result["frame_predictions"],
                "temporal_consistency": result["temporal_consistency"],
                "description": "Temporal attention across frames highlighting inconsistencies"
            },
            "file_path": path
        }

    def predict_text(self, features: Dict) -> Dict[str, Any]:
        result = self.bert.predict(features)
        return {
            "input_type": "text",
            "label": result["label"],
            "confidence": round(result["confidence"], 2),
            "fake_probability": round(result["prob_fake"] * 100, 2),
            "token_attentions": result["token_attentions"],
            "suspicious_phrases": result["suspicious_phrases"],
            "explainability": {
                "type": "bert_attention",
                "token_attentions": result["token_attentions"],
                "description": "BERT token attention highlighting misleading language patterns"
            }
        }
