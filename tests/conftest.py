import random
import numpy as np
from tensorflow import keras
from src.configurations.pipeline_contracts import TrainingConfigurations, TrainingResults

def generate_random_layer_inputs() -> tuple[int, ...]:
    num_layers = random.randint(1, 5)
    return tuple(random.randint(1, 100) for _ in range(num_layers))

def generate_random_layer_name() -> str:
    random_string = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=5))
    return f"layer_{random_string}"

def generate_random_integer(min_value: int, max_value: int) -> int:
    return random.randint(min_value, max_value)

def create_mock_keras_model(
    expected_input_dimensions: int,
    expected_layer_specifications: list[tuple[int, str]],
) -> keras.Model:
    expected_keras_model = keras.Sequential([keras.layers.Input(shape=(expected_input_dimensions,))])
    for units, activation_function in expected_layer_specifications:
        expected_keras_model.add(keras.layers.Dense(units=units, activation=activation_function))
    return expected_keras_model

def create_mock_training_model(
    expected_input_dimensions: int,
    expected_layer_specifications: list[tuple[int, str]],
    expected_optimizer: str,
    expected_loss: str,
    expected_metrics: list[str],
) -> keras.Model:
    mock_model = create_mock_keras_model(expected_input_dimensions, expected_layer_specifications)
    compile_mock_classifier_model(mock_model, expected_optimizer, expected_loss, expected_metrics)
    return mock_model

def mock_training_model_with_history(
    input_model: keras.Model,
    input_x_images: np.ndarray,
    input_y_labels: np.ndarray,
    input_training_configurations: TrainingConfigurations,
) -> tuple[keras.Model, dict[str, list[float]]]:

    input_epoch_cap, input_early_stopping_patience, input_validation_split = (
        input_training_configurations.epoch_cap,
        input_training_configurations.early_stopping_patience,
        input_training_configurations.validation_split,
    )

    input_model.fit(
        x=input_x_images,
        y=input_y_labels,
        epochs=input_epoch_cap,
        validation_split=input_validation_split,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=input_early_stopping_patience,
            restore_best_weights=True
        )],
        verbose=0
    )
    return input_model.history.history

def compile_mock_classifier_model(
    input_classifier_model: keras.Model,
    input_optimizer: str,
    input_loss: str,
    input_metrics: list[str],
):
    input_classifier_model.compile(optimizer=input_optimizer, loss=input_loss, metrics=input_metrics)

def describe_layers(model: keras.Model) -> list[tuple[int, str]]:
    return [
        (layer.units, layer.activation.__name__)
        for layer in model.layers
        if isinstance(layer, keras.layers.Dense)
    ]
