import numpy as np

from src.configurations.pipeline_contracts import ImageDataset

def convert_to_standard_form(
    x_images: np.ndarray, 
    y_labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
    y_labels = y_labels.ravel()

    if x_images.ndim == 4:
        x_images = (
            x_images @ 
            [
                0.299, 
                0.587, 
                0.114
            ]
        ).astype("uint8")

    return x_images, y_labels


def load_image_dataset(
    dataset_name: str, 
    loaded_data: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]], 
    class_names: tuple[str, ...]
) -> ImageDataset:
    (x_train_images_raw, y_train_labels_raw), (x_test_images_raw, y_test_labels_raw) = loaded_data
    x_train_images, y_train_labels = convert_to_standard_form(x_train_images_raw, y_train_labels_raw)
    x_test_images, y_test_labels = convert_to_standard_form(x_test_images_raw, y_test_labels_raw)
    
    return ImageDataset(
        dataset_name=dataset_name,
        class_names=class_names,
        x_train_images=x_train_images,
        y_train_labels=y_train_labels,
        x_test_images=x_test_images,
        y_test_labels=y_test_labels,
    )
