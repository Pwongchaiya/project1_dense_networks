from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from conftest import generate_random_integer
from tensorflow import keras
from src.configurations.pipeline_contracts import TrainingConfigurations, TrainingResults
from src.model.model_training import train_model


def test_train_model_fits_with_early_stopping_and_returns_history_from_fit():
    ## Given
    input_num_samples = generate_random_integer(100, 200)
    input_x_images = np.random.rand(input_num_samples, generate_random_integer(10, 20))
    input_y_labels = np.random.randint(0, 3, size=input_num_samples)
    input_training_configurations = TrainingConfigurations(
        epoch_cap=generate_random_integer(5, 50),
        early_stopping_patience=generate_random_integer(1, 5),
        validation_split=generate_random_integer(1, 5) / 10.0,
    )

    expected_number_of_epochs_trained = generate_random_integer(1, input_training_configurations.epoch_cap)
    expected_training_history = {
        "loss": [np.random.rand() for _ in range(expected_number_of_epochs_trained)],
        "val_loss": [np.random.rand() for _ in range(expected_number_of_epochs_trained)],
    }
    expected_training_results = TrainingResults(
        training_history=expected_training_history,
        number_of_epochs_trained=expected_number_of_epochs_trained,
    )

    input_model = MagicMock(spec=keras.Model)
    input_model.fit.return_value = SimpleNamespace(history=expected_training_history)

    ## When
    actual_training_results = train_model(
        input_model, input_x_images, input_y_labels, input_training_configurations
    )

    ## Then
    actual_fit_kwargs = input_model.fit.call_args.kwargs
    actual_early_stopping_callback = actual_fit_kwargs["callbacks"][0]

    assert actual_training_results == expected_training_results
    assert actual_fit_kwargs["epochs"] == input_training_configurations.epoch_cap
    assert actual_fit_kwargs["validation_split"] == input_training_configurations.validation_split
    assert actual_fit_kwargs["x"] is input_x_images
    assert actual_fit_kwargs["y"] is input_y_labels
    assert isinstance(actual_early_stopping_callback, keras.callbacks.EarlyStopping)
    assert actual_early_stopping_callback.monitor == "val_loss"
    assert actual_early_stopping_callback.patience == input_training_configurations.early_stopping_patience
    assert actual_early_stopping_callback.restore_best_weights is True
