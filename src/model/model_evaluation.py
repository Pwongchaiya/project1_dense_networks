import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from src.configurations.pipeline_contracts import EvaluationResults


def evaluate_model(
    model: keras.Model,
    x_images: np.ndarray,
    y_labels: np.ndarray,
    class_names: tuple[str, ...],
) -> EvaluationResults:
    test_loss, test_accuracy = model.evaluate(x_images, y_labels, verbose=0)
    y_test_predicted_probabilities  = model.predict(x_images, verbose=0)
    y_test_predicted_labels = np.argmax(y_test_predicted_probabilities, axis=1)
    confusion_mat = confusion_matrix(y_labels, y_test_predicted_labels)

    classification_rep = classification_report(
        y_labels,
        y_test_predicted_labels,
        target_names=list(class_names),
        output_dict=True,
    )

    return EvaluationResults(
        test_loss=test_loss,
        test_accuracy=test_accuracy,
        y_test_predicted_labels=y_test_predicted_labels,
        confusion_matrix=confusion_mat,
        classification_report=classification_rep,
    )
