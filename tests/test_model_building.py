from unittest.mock import patch

import pytest
from tensorflow import keras
from conftest import (
    compile_mock_classifier_model,
    create_mock_keras_model,
    describe_layers,
    generate_random_integer,
    generate_random_layer_inputs,
    generate_random_layer_name,
)
from src.configurations.experiment_configurations import DROPOUT_RATE
from src.configurations.pipeline_contracts import ModelConfigurations
from src.model.model_building import (
    build_dense_classifier_model,
    compile_model,
    build_model_configurations,
    format_model_label,
)


@patch("src.model.model_building.ACTIVATION_FUNCTIONS", new_callable=list)
@patch("src.model.model_building.TEMPLATE_HIDDEN_LAYER_SIZES", new_callable=dict)
def test_build_model_configurations_returns_one_configuration_per_template_and_activation(
    mock_template_hidden_layer_sizes,
    mock_activation_functions,
):
    ## Given
    input_template_hidden_layer_sizes = {
        generate_random_layer_name(): generate_random_layer_inputs(),
        generate_random_layer_name(): generate_random_layer_inputs(),
    }
    input_activation_functions = ["relu", "tanh", "sigmoid"]
    mock_template_hidden_layer_sizes.update(input_template_hidden_layer_sizes)
    mock_activation_functions.extend(input_activation_functions)

    expected_num_model_configurations = len(input_template_hidden_layer_sizes) * len(input_activation_functions)
    expected_model_configurations = [
        ModelConfigurations(
            model_name=f"{template_name}_{activation_function}",
            hidden_layer_sizes=hidden_layer_sizes,
            activation_function=activation_function,
        )
        for template_name, hidden_layer_sizes in input_template_hidden_layer_sizes.items()
        for activation_function in input_activation_functions
    ]
    expected_model_names = {config.model_name for config in expected_model_configurations}

    ## When
    actual_model_configurations = build_model_configurations()
    actual_model_names = {config.model_name for config in actual_model_configurations}

    ## Then
    assert len(actual_model_configurations) == expected_num_model_configurations
    assert actual_model_names == expected_model_names
    assert actual_model_configurations == expected_model_configurations

@pytest.mark.parametrize(
    "input_configurations",
    [
        ModelConfigurations(
            model_name=generate_random_layer_name(), 
            hidden_layer_sizes=generate_random_layer_inputs(), 
            activation_function="relu"
        ),

        ModelConfigurations(
            model_name=generate_random_layer_name(), 
            hidden_layer_sizes=generate_random_layer_inputs(), 
            activation_function="tanh"
        ),
    ],
    ids=lambda configurations: configurations.model_name,
)
def test_build_dense_classifier_model_matches_expected_keras_model(input_configurations):
    ## Given
    input_dimensions = generate_random_integer(10, 100)
    input_num_classes = generate_random_integer(2, 10)

    expected_input_dimensions = input_dimensions
    expected_hidden_layer_sizes = input_configurations.hidden_layer_sizes
    expected_hidden_activation_function = input_configurations.activation_function
    expected_output_layer_units = input_num_classes
    expected_output_layer_activation_function = "softmax"

    expected_layer_specifications = [
        (units, expected_hidden_activation_function)
        for units in expected_hidden_layer_sizes
    ] + [(expected_output_layer_units, expected_output_layer_activation_function)]

    expected_classifier_model = create_mock_keras_model(
        expected_input_dimensions=expected_input_dimensions,
        expected_layer_specifications=expected_layer_specifications,
    )

    ## When
    actual_classifier_model = build_dense_classifier_model(
        model_configurations=input_configurations,
        input_dimensions=input_dimensions,
        num_classes=input_num_classes,
    )

    ## Then
    assert describe_layers(actual_classifier_model) == describe_layers(expected_classifier_model)
    assert actual_classifier_model.input_shape == expected_classifier_model.input_shape
    assert actual_classifier_model.output_shape == expected_classifier_model.output_shape
    actual_dropout_rates = [
        layer.rate for layer in actual_classifier_model.layers
        if isinstance(layer, keras.layers.Dropout)
    ]
    assert actual_dropout_rates == [DROPOUT_RATE] * len(expected_hidden_layer_sizes)

@pytest.mark.parametrize(
    "input_optimizer, input_loss, input_metrics",
    [
        ("adam", "sparse_categorical_crossentropy", ["accuracy"]),
        ("sgd", "mean_squared_error", ["mae"]),
    ],
    ids=["adam_sparse_categorical_crossentropy", "sgd_mean_squared_error"],
)
def test_compile_model_applies_given_optimizer_loss_and_metrics(input_optimizer, input_loss, input_metrics):
    ## Given
    input_dimensions = generate_random_integer(10, 100)
    input_layer_specifications = [(generate_random_integer(1, 100), "relu"), (generate_random_integer(2, 10), "softmax")]

    expected_optimizer_name = input_optimizer
    expected_loss = input_loss
    expected_metrics = input_metrics
    expected_classifier_model = create_mock_keras_model(input_dimensions, input_layer_specifications)

    compile_mock_classifier_model(
        expected_classifier_model, 
        expected_optimizer_name, 
        expected_loss, 
        expected_metrics
    )

    ## When
    actual_classifier_model = create_mock_keras_model(input_dimensions, input_layer_specifications)
    
    compile_model(
        actual_classifier_model,
        optimizer=input_optimizer,
        loss=input_loss,
        metrics=input_metrics,
    )

    ## Then
    assert type(actual_classifier_model.optimizer) is type(expected_classifier_model.optimizer)
    assert actual_classifier_model.loss == expected_classifier_model.loss == expected_loss
    assert actual_classifier_model.metrics_names == expected_classifier_model.metrics_names

@pytest.mark.parametrize(
    "input_model_name, input_activation_function, expected_label",
    [
        ("shallow_relu", "relu", "Shallow · ReLU"),
        ("deep_sigmoid", "sigmoid", "Deep · Sigmoid"),
        ("deep_tanh", "tanh", "Deep · Tanh"),
    ],
    ids=["shallow_relu", "deep_sigmoid", "deep_tanh"],
)
def test_format_model_label_returns_template_and_activation_display_name(
        input_model_name, input_activation_function, expected_label
    ):
    ## Given
    random_numbers_of_hidden_layers = generate_random_layer_inputs()
    input_model_configurations = ModelConfigurations(
        model_name=input_model_name,
        hidden_layer_sizes=random_numbers_of_hidden_layers,
        activation_function=input_activation_function,
    )

    ## When
    actual_label = format_model_label(input_model_configurations)

    ## Then
    assert actual_label == expected_label 