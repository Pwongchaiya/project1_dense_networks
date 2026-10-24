from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ImageDataset:
    dataset_name: str
    class_names: tuple[str, ...]
    x_train_images: np.ndarray
    y_train_labels: np.ndarray
    x_test_images: np.ndarray
    y_test_labels: np.ndarray

@dataclass(frozen=True)
class ModelConfigurations:
    model_name: str
    hidden_layer_sizes: tuple[int, ...]
    activation_function: str

@dataclass(frozen=True)
class TrainingConfigurations:
    epoch_cap: int
    early_stopping_patience: int
    validation_split: float

@dataclass(frozen=True)
class TrainingResults:
    training_history: dict[str, list[float]]
    number_of_epochs_trained: int

@dataclass(frozen=True)
class EvaluationResults:
    test_loss: float
    test_accuracy: float
    y_test_predicted_labels: np.ndarray
    confusion_matrix: np.ndarray
    classification_report: dict

@dataclass(frozen=True)
class ModelRunResults:
    model_configurations: ModelConfigurations
    training_results: TrainingResults
    evaluation_results: EvaluationResults
