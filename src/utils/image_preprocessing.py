import numpy as np
from src.configurations.experiment_configurations import PIXEL_MAX_VALUE


def preprocess_images(x_images: np.ndarray) -> np.ndarray:
    x_images_float = x_images.astype(np.float32)
    x_images_normalized = x_images_float / PIXEL_MAX_VALUE

    return x_images_normalized.reshape(x_images_normalized.shape[0], -1)
