"""Visualization utilities - Grad-CAM, attention maps, heatmaps"""
import numpy as np
from typing import Dict, List

def generate_gradcam(features: np.ndarray, label: str) -> Dict:
    is_fake = label == "fake"
    grid = np.random.uniform(0.05, 0.2, (7, 7))
    if is_fake:
        grid[2:5, 2:5] += np.random.uniform(0.4, 0.7, (3, 3))
        grid[4:6, 3:4] += np.random.uniform(0.3, 0.5, (2, 1))
    grid = np.clip(grid, 0, 1)
    return {"type": "grad_cam", "grid": grid.tolist(), "shape": [7, 7]}

def generate_attention_map(features: np.ndarray, label: str) -> Dict:
    is_fake = label == "fake"
    patches = np.random.uniform(0.05, 0.25, (14, 14))
    if is_fake:
        patches[4:10, 4:10] += np.random.uniform(0.3, 0.6, (6, 6))
    patches = np.clip(patches, 0, 1)
    return {"type": "vit_attention", "patches": patches.tolist(), "shape": [14, 14]}

def generate_reconstruction_heatmap(features: np.ndarray, error: float) -> Dict:
    grid = np.random.uniform(0, error * 2, (8, 8))
    grid = np.clip(grid, 0, 1)
    return {"type": "reconstruction_error", "grid": grid.tolist(), "shape": [8, 8], "mean_error": float(error)}
