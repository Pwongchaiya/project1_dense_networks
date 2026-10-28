# `src/model/`

Building, training, and scoring the six networks (notebook §5–7). Files here import only third-party libraries and `src/configurations/`; the notebook connects them to the other packages. This is the core modeling logic, so each file has a matching test in `tests/` (`test_model_building.py`, `test_model_training.py`, `test_model_evaluation.py`).

## `model_building.py`

**Purpose:** defines the 2 × 3 model grid and turns one grid entry into a compiled Keras network (assignment §3, §5.4).

| Function | What it does |
|---|---|
| `build_model_configurations()` → `list[ModelConfigurations]` | Crosses the two templates with the three activations, giving six configurations in this order: `shallow_relu`, `shallow_tanh`, `shallow_sigmoid`, `deep_relu`, `deep_tanh`, `deep_sigmoid` |
| `build_dense_classifier_model(model_configurations, input_dimensions, num_classes)` → `keras.Model` | Builds a `Sequential` model: an `Input` of `input_dimensions` values, then for each hidden layer size a `Dense` layer with the configured activation followed by `Dropout(0.3)`, then a `Dense(num_classes, activation='softmax')` output layer. Returns it uncompiled |
| `compile_model(model, optimizer='adam', loss='sparse_categorical_crossentropy', metrics=('accuracy',))` → `None` | Compiles the model in place with the fixed optimizer, loss, and metric |
| `format_model_label(model_configurations)` → `str` | Turns a model ID into a display label, for example `shallow_relu` → `Shallow · ReLU` |

**Logic:**
- The input layer expects flat vectors (784 values for Fashion MNIST), so images must go through `preprocess_images` first.
- Layer sizes, activations, dropout rate, optimizer, loss, and metric all come from `experiment_configurations.py`, so the six models differ only in depth and activation.
- Building and compiling are separate steps, so a test can inspect the architecture without compiling.

**Dependencies:** TensorFlow (Keras). From `src/`: `ModelConfigurations` and `ACTIVATION_DISPLAY_NAMES`, `ACTIVATION_FUNCTIONS`, `DROPOUT_RATE`, `LOSS_FUNCTION_NAME`, `METRIC_NAMES`, `OPTIMIZER_NAME`, `TEMPLATE_HIDDEN_LAYER_SIZES`.

**Used in the notebook:** §5 Model building, §6 Model training, §8 Result reporting (labels).

## `model_training.py`

**Purpose:** trains one compiled model until its validation loss stops improving (assignment §5.5).

| Function | What it does |
|---|---|
| `train_model(model, x_images, y_labels, training_configurations)` → `TrainingResults` | Fits the model with early stopping and returns its training history and epoch count |

**Logic:**
1. Creates `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`.
2. Calls `model.fit` with `epochs=50` (the cap), `batch_size=256`, `validation_split=0.2`, and `verbose=0`.
3. Keras takes the validation split from the **last** 20% of the training arrays, before shuffling, so all six models are validated on the same 12,000 images.
4. Returns the history dictionary (`loss`, `accuracy`, `val_loss`, `val_accuracy` per epoch) and `number_of_epochs_trained`, the length of that history. The count includes the 3 patience epochs after the best one, but the model keeps the weights from its best epoch.

The model is trained in place: the same object passed in is the trained model afterwards.

**Dependencies:** NumPy, TensorFlow (Keras). From `src/`: `BATCH_SIZE`, `TrainingConfigurations`, `TrainingResults`.

**Used in the notebook:** §6 Model training.

## `model_evaluation.py`

**Purpose:** scores one trained model on held-out data (assignment §5.6).

| Function | What it does |
|---|---|
| `evaluate_model(model, x_images, y_labels, class_names)` → `EvaluationResults` | Computes loss, accuracy, predicted labels, confusion matrix, and classification report |

**Logic:**
1. `model.evaluate` gives the loss and accuracy.
2. `model.predict` gives a probability for each class; `argmax` picks the most likely class for each image.
3. scikit-learn's `confusion_matrix` counts true labels (rows) against predicted labels (columns).
4. scikit-learn's `classification_report(..., output_dict=True)` gives precision, recall, F1 score, and support per class, plus macro and weighted averages.

The function works with any split; the notebook passes the test set (`x_test`, `y_test`), never the validation split.

**Dependencies:** NumPy, scikit-learn, TensorFlow (Keras). From `src/`: `EvaluationResults`.

**Used in the notebook:** §7 Model evaluation.
