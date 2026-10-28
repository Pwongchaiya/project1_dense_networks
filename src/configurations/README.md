# `src/configurations/`

Shared settings and data shapes. Every other package in `src/` imports from here, and this package imports nothing from the rest of `src/`.

## `experiment_configurations.py`

**Purpose:** defines every fixed value of the experiment in one place, so all six models are built and trained under identical settings (assignment §3).

**Logic:** module-level constants only, no functions. Changing the model grid, the training budget, or the dropout rate means editing this file and nothing else.

| Constant | Value | Read by |
|---|---|---|
| `RANDOM_SEED` | `42` | Notebook §2, passed to `set_random_seeds` |
| `EPOCH_CAP` | `50` | Notebook §6, passed into `TrainingConfigurations` |
| `EARLY_STOPPING_PATIENCE` | `3` | Notebook §6, passed into `TrainingConfigurations` |
| `VALIDATION_SPLIT` | `0.2` | Notebook §6, passed into `TrainingConfigurations` |
| `DROPOUT_RATE` | `0.3` | `model_building.build_dense_classifier_model` |
| `BATCH_SIZE` | `256` | `model_training.train_model` |
| `OPTIMIZER_NAME` | `'adam'` | `model_building.compile_model` |
| `LOSS_FUNCTION_NAME` | `'sparse_categorical_crossentropy'` | `model_building.compile_model` |
| `METRIC_NAMES` | `('accuracy',)` | `model_building.compile_model` |
| `ACTIVATION_FUNCTIONS` | `['relu', 'tanh', 'sigmoid']` | `model_building.build_model_configurations` |
| `ACTIVATION_DISPLAY_NAMES` | `relu` → `ReLU`, `tanh` → `Tanh`, `sigmoid` → `Sigmoid` | `model_building.format_model_label`, `result_reporting.build_results_table` |
| `TEMPLATE_HIDDEN_LAYER_SIZES` | `shallow`: `(128, 64)`, `deep`: `(256, 128, 64)` | `model_building.build_model_configurations` |
| `FASHION_MNIST_CLASS_NAMES` | The 10 class names, in label order 0–9 | Notebook §2, passed to `load_image_dataset` |
| `PIXEL_MAX_VALUE` | `255.0` | `image_preprocessing.preprocess_images` |

**Dependencies:** none.

## `pipeline_contracts.py`

**Purpose:** defines the data objects passed between the pipeline steps. Each one is a frozen dataclass, so every step's inputs and outputs have named, typed fields and cannot be changed after they are created.

**Logic:** six `@dataclass(frozen=True)` classes with no methods.

| Class | Fields | Created by | Read by |
|---|---|---|---|
| `ImageDataset` | `dataset_name`, `class_names`, `x_train_images`, `y_train_labels`, `x_test_images`, `y_test_labels` | `data_loading.load_image_dataset` | Notebook §2 |
| `ModelConfigurations` | `model_name` (for example `shallow_relu`), `hidden_layer_sizes`, `activation_function` | `model_building.build_model_configurations` | `build_dense_classifier_model`, `format_model_label`, `build_results_table` |
| `TrainingConfigurations` | `epoch_cap`, `early_stopping_patience`, `validation_split` | Notebook §6 | `model_training.train_model` |
| `TrainingResults` | `training_history` (the Keras history dictionary), `number_of_epochs_trained` | `model_training.train_model` | `result_reporting.plot_training_history` |
| `EvaluationResults` | `test_loss`, `test_accuracy`, `y_test_predicted_labels`, `confusion_matrix`, `classification_report` (dictionary) | `model_evaluation.evaluate_model` | `result_reporting` functions |
| `ModelRunResults` | `model_configurations`, `training_results`, `evaluation_results` (one complete run of one model) | Notebook §7 | `result_reporting.build_results_table`, notebook §8 |

**Dependencies:** `dataclasses` (standard library) and NumPy (for the array type hints).
