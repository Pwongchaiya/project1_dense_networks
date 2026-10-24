from tensorflow import keras
from src.configurations.pipeline_contracts import ModelConfigurations

from src.configurations.experiment_configurations import (
    ACTIVATION_DISPLAY_NAMES,
    ACTIVATION_FUNCTIONS,
    DROPOUT_RATE,
    LOSS_FUNCTION_NAME,
    METRIC_NAMES,
    OPTIMIZER_NAME,
    TEMPLATE_HIDDEN_LAYER_SIZES,
)

def build_model_configurations() -> list[ModelConfigurations]:
    return [
        ModelConfigurations(
            model_name=f"{template_name}_{activation_function}",
            hidden_layer_sizes=hidden_layer_sizes,
            activation_function=activation_function,
        )
        for template_name, hidden_layer_sizes in TEMPLATE_HIDDEN_LAYER_SIZES.items()
        for activation_function in ACTIVATION_FUNCTIONS
    ]

def build_dense_classifier_model(
    model_configurations: ModelConfigurations,
    input_dimensions: int,
    num_classes: int
) -> keras.Model:
    input_layer = keras.layers.Input(shape=(input_dimensions,))
    classifier_model = keras.Sequential([input_layer])
    hidden_layer_sizes = model_configurations.hidden_layer_sizes
    activation_function = model_configurations.activation_function


    for hidden_units in hidden_layer_sizes:
        dense_layer = keras.layers.Dense(units=hidden_units, activation=activation_function)
        classifier_model.add(dense_layer)
        classifier_model.add(keras.layers.Dropout(DROPOUT_RATE))

    output_layer = keras.layers.Dense(units=num_classes, activation='softmax')
    classifier_model.add(output_layer)

    return classifier_model

def compile_model(
    model: keras.Model,
    optimizer: str = OPTIMIZER_NAME,
    loss: str = LOSS_FUNCTION_NAME,
    metrics: tuple[str, ...] = METRIC_NAMES
    ) -> None:
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=list(metrics)
    )

def format_model_label(model_configurations: ModelConfigurations) -> str:
    template_name = model_configurations.model_name.split('_')[0]
    activation_display_name = ACTIVATION_DISPLAY_NAMES[model_configurations.activation_function]
    return f"{template_name.capitalize()} · {activation_display_name}"