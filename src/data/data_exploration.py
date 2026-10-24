import numpy as np
import matplotlib.pyplot as plt


def compute_class_counts(
    y_labels: np.ndarray,
    class_names: tuple[str, ...]
) -> np.ndarray:
    return np.array([np.sum(y_labels == i) for i in range(len(class_names))])


def plot_class_distribution(
    y_labels: np.ndarray,
    class_names: tuple[str, ...],
    title: str
) -> None:
    class_counts = compute_class_counts(y_labels, class_names)

    plt.figure(figsize=(10, 6))
    plt.bar(class_names, class_counts)
    plt.title(title)
    plt.xlabel('Class Names')
    plt.ylabel('Number of Samples')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def plot_sample_images(
    x_images: np.ndarray,
    y_labels: np.ndarray,
    class_names: tuple[str, ...]
) -> None:
    n_rows = 2
    n_cols = (len(class_names) + 1) // 2
    figsize = (12, 5)

    num_classes = len(class_names)
    figure, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    flatten_axes = axes.ravel()

    for class_index, axis in enumerate(flatten_axes):
        axis.axis('off')

        if class_index >= num_classes:
            continue

        first_matching_index = np.where(y_labels == class_index)[0][0]
        sample_image = x_images[first_matching_index]
        current_class_name = class_names[class_index]

        axis.imshow(sample_image, cmap='gray')
        axis.set_title(current_class_name)

    figure.suptitle('Sample Images from Each Class', fontsize=16)
    plt.tight_layout()
    plt.show()
