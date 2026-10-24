from unittest.mock import MagicMock

import numpy as np
from conftest import generate_random_integer
from tensorflow import keras
from src.model.model_evaluation import evaluate_model


def test_evaluate_model_returns_scores_argmax_labels_and_report_from_test_data():
    ## Given
    input_num_classes = generate_random_integer(2, 6)
    input_num_samples = generate_random_integer(20, 50)
    input_x_images = np.random.rand(input_num_samples, generate_random_integer(10, 20))

    input_y_labels = np.concatenate([
        np.arange(input_num_classes),
        np.random.randint(0, input_num_classes, size=input_num_samples - input_num_classes),
    ])

    input_class_names = tuple(f"class_{index}" for index in range(input_num_classes))
    expected_test_loss = np.random.rand()
    expected_test_accuracy = np.random.rand()
    mocked_probabilities = np.random.rand(input_num_samples, input_num_classes)
    expected_predicted_labels = np.argmax(mocked_probabilities, axis=1)

    input_model = MagicMock(spec=keras.Model)
    input_model.evaluate.return_value = [expected_test_loss, expected_test_accuracy]
    input_model.predict.return_value = mocked_probabilities

    ## When
    actual_evaluation_results = evaluate_model(
        input_model, input_x_images, input_y_labels, input_class_names
    )

    ## Then
    assert actual_evaluation_results.test_loss == expected_test_loss
    assert actual_evaluation_results.test_accuracy == expected_test_accuracy
    assert np.array_equal(actual_evaluation_results.y_test_predicted_labels, expected_predicted_labels)
    assert actual_evaluation_results.confusion_matrix.shape == (input_num_classes, input_num_classes)
    assert actual_evaluation_results.confusion_matrix.sum() == input_num_samples
    assert set(input_class_names) <= set(actual_evaluation_results.classification_report)
    assert input_model.evaluate.call_args.args[0] is input_x_images
    assert input_model.evaluate.call_args.args[1] is input_y_labels
