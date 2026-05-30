"""
Hybrid Model Pipeline: Autoencoder + CNN
- Autoencoder detects anomalies via reconstruction error
- CNN refines classification
- Fusion: final_score = w1 * AE_score + w2 * CNN_score
"""

import numpy as np
import logging
import os
import time
import random
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

# Weights for fusion
W_AUTOENCODER = 0.45
W_CNN = 0.55
RECONSTRUCTION_THRESHOLD = 0.035


class Autoencoder:
    """
    Convolutional Autoencoder for anomaly detection.
    Trained on real faces; high reconstruction error → fake.
    In production: load saved PyTorch/TF weights.
    """

    def __init__(self):
        self.threshold = RECONSTRUCTION_THRESHOLD
        logger.info("Autoencoder initialized (simulation mode)")

    def reconstruct(self, features: np.ndarray) -> Dict[str, Any]:
        """Compute reconstruction error and anomaly score."""
        # Simulate reconstruction error (in production: actual model inference)
        base_error = np.random.uniform(0.01, 0.08)
        # Add feature-based perturbation for realism
        if features is not None and len(features) > 0:
            feature_mean = np.mean(np.abs(features))
            base_error = base_error * (1.0 + feature_mean * 0.3)

        is_anomaly = base_error > self.threshold
        anomaly_score = min(base_error / (self.threshold * 2), 1.0)

        # Generate heatmap coordinates (regions of high reconstruction error)
        heatmap_regions = self._generate_heatmap(is_anomaly)

        return {
            "reconstruction_error": float(base_error),
            "threshold": self.threshold,
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": float(anomaly_score),
            "heatmap_regions": heatmap_regions
        }

    def _generate_heatmap(self, is_fake: bool) -> List[Dict]:
        """Simulate Grad-CAM / reconstruction error heatmap regions."""
        regions = []
        if is_fake:
            # Focus on facial manipulation zones
            zones = [
                {"region": "mouth", "x": 0.35, "y": 0.65, "w": 0.30, "h": 0.15, "intensity": random.uniform(0.7, 1.0)},
                {"region": "eyes", "x": 0.20, "y": 0.35, "w": 0.60, "h": 0.15, "intensity": random.uniform(0.5, 0.9)},
                {"region": "jaw", "x": 0.25, "y": 0.80, "w": 0.50, "h": 0.12, "intensity": random.uniform(0.4, 0.8)},
            ]
            for zone in random.sample(zones, k=random.randint(2, 3)):
                regions.append(zone)
        return regions


class CNNClassifier:
    """
    CNN-based deepfake classifier.
    In production: EfficientNet/ResNet fine-tuned on FaceForensics++
    """

    def __init__(self):
        logger.info("CNN Classifier initialized (simulation mode)")

    def classify(self, features: np.ndarray) -> Dict[str, Any]:
        """Binary classification: real vs fake."""
        # Simulate CNN output (in production: actual inference)
        logit = np.random.uniform(-2.5, 2.5)
        prob_fake = 1 / (1 + np.exp(-logit))  # sigmoid

        # Feature influence
        if features is not None and len(features) > 0:
            feature_influence = np.clip(np.mean(features) * 0.15, -0.2, 0.2)
            prob_fake = np.clip(prob_fake + feature_influence, 0.01, 0.99)

        label = "fake" if prob_fake > 0.5 else "real"
        gradcam_regions = self._generate_gradcam(label == "fake")

        return {
            "prob_fake": float(prob_fake),
            "prob_real": float(1 - prob_fake),
            "label": label,
            "confidence": float(max(prob_fake, 1 - prob_fake) * 100),
            "gradcam_regions": gradcam_regions
        }

    def _generate_gradcam(self, is_fake: bool) -> List[Dict]:
        """Simulate Grad-CAM activation maps."""
        regions = []
        if is_fake:
            base_regions = [
                {"region": "forehead", "x": 0.30, "y": 0.10, "w": 0.40, "h": 0.20, "intensity": random.uniform(0.3, 0.7)},
                {"region": "cheek_left", "x": 0.05, "y": 0.45, "w": 0.25, "h": 0.25, "intensity": random.uniform(0.4, 0.8)},
                {"region": "cheek_right", "x": 0.70, "y": 0.45, "w": 0.25, "h": 0.25, "intensity": random.uniform(0.4, 0.8)},
                {"region": "lips", "x": 0.35, "y": 0.68, "w": 0.30, "h": 0.10, "intensity": random.uniform(0.6, 1.0)},
            ]
            regions = random.sample(base_regions, k=random.randint(2, 4))
        return regions


class HybridDetector:
    """
    Full Hybrid Pipeline: Autoencoder + CNN with weighted fusion.
    """

    def __init__(self):
        self.autoencoder = Autoencoder()
        self.cnn = CNNClassifier()
        logger.info("HybridDetector initialized")

    def _fuse(self, ae_result: Dict, cnn_result: Dict) -> Dict[str, Any]:
        """Weighted fusion of Autoencoder and CNN predictions."""
        ae_score = ae_result["anomaly_score"]  # 0=real, 1=fake
        cnn_score = cnn_result["prob_fake"]    # 0=real, 1=fake

        final_score = W_AUTOENCODER * ae_score + W_CNN * cnn_score
        label = "fake" if final_score > 0.5 else "real"
        confidence = abs(final_score - 0.5) * 200  # scale to 0-100

        return {
            "label": label,
            "confidence": round(min(confidence, 99.9), 2),
            "fake_probability": round(final_score * 100, 2),
            "autoencoder_score": round(ae_score * 100, 2),
            "cnn_score": round(cnn_score * 100, 2),
            "reconstruction_error": ae_result["reconstruction_error"],
            "heatmap_regions": ae_result["heatmap_regions"] + cnn_result["gradcam_regions"],
            "explainability": {
                "autoencoder": {
                    "type": "reconstruction_heatmap",
                    "regions": ae_result["heatmap_regions"],
                    "error": ae_result["reconstruction_error"],
                    "threshold": ae_result["threshold"]
                },
                "cnn": {
                    "type": "grad_cam",
                    "regions": cnn_result["gradcam_regions"]
                }
            }
        }

    def predict_image(self, features: np.ndarray, path: str = None) -> Dict[str, Any]:
        ae_result = self.autoencoder.reconstruct(features)
        cnn_result = self.cnn.classify(features)
        result = self._fuse(ae_result, cnn_result)
        result["input_type"] = "image"
        result["file_path"] = path
        return result

    def predict_video(self, features: np.ndarray, path: str = None) -> Dict[str, Any]:
        # Process multiple frames
        frame_results = []
        n_frames = min(len(features), 8) if features is not None else 5
        for i in range(n_frames):
            frame_feat = features[i] if features is not None and i < len(features) else np.random.rand(512)
            ae = self.autoencoder.reconstruct(frame_feat)
            cnn = self.cnn.classify(frame_feat)
            frame_results.append(self._fuse(ae, cnn))

        # Temporal aggregation: majority vote + avg confidence
        fake_votes = sum(1 for r in frame_results if r["label"] == "fake")
        avg_confidence = np.mean([r["confidence"] for r in frame_results])
        label = "fake" if fake_votes > len(frame_results) / 2 else "real"

        return {
            "input_type": "video",
            "label": label,
            "confidence": round(float(avg_confidence), 2),
            "fake_probability": round(fake_votes / len(frame_results) * 100, 2),
            "frames_analyzed": n_frames,
            "fake_frames": fake_votes,
            "frame_results": frame_results[:3],  # return first 3 for UI
            "heatmap_regions": frame_results[0]["heatmap_regions"] if frame_results else [],
            "explainability": frame_results[0]["explainability"] if frame_results else {},
            "file_path": path
        }

    def predict_text(self, features: Dict) -> Dict[str, Any]:
        """Text fake news detection using Autoencoder anomaly + CNN classifier."""
        text_vec = features.get("embedding", np.random.rand(768))
        ae_result = self.autoencoder.reconstruct(text_vec)
        cnn_result = self.cnn.classify(text_vec)
        result = self._fuse(ae_result, cnn_result)
        result["input_type"] = "text"
        result["tokens"] = features.get("tokens", [])
        result["suspicious_phrases"] = features.get("suspicious_phrases", [])
        return result
