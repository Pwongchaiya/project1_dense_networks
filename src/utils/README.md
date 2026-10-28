# `src/utils/`

The steps around the models: seeding, preprocessing, and reporting results (notebook §2, §4, §8). Files here import only third-party libraries and `src/configurations/`; the notebook connects them to the other packages.

## `random_seeding.py`

**Purpose:** makes the run reproducible (assignment §3, §5.2).

| Function | What it does |
|---|---|
| `set_random_seeds(seed)` → `None` | Seeds Python's `random` module, NumPy (`np.random.seed`), and TensorFlow (`tf.random.set_seed`) |

**Logic:** the notebook calls it once in §2 with `RANDOM_SEED` (42), before the data is loaded and before any model is built. TensorFlow's deterministic mode is not enabled, so results can differ slightly on different hardware.

**Dependencies:** `random` (standard library), NumPy, TensorFlow. Nothing from `src/`.

**Used in the notebook:** §2 Data loading.

## `image_preprocessing.py`

**Purpose:** prepares images for a dense network (assignment §3, §4).

| Function | What it does |
|---|---|
| `preprocess_images(x_images)` → `np.ndarray` | Scales pixels to 0–1 and flattens each image into one vector |

**Logic:**
1. Converts the `uint8` pixels to `float32`.
2. Divides by `PIXEL_MAX_VALUE` (255.0), so every pixel is between 0 and 1.
3. Reshapes `(N, 28, 28)` to `(N, 784)` with `reshape(N, -1)`, which works for any image size.

The notebook applies it the same way to the training and test images.

**Dependencies:** NumPy. From `src/`: `PIXEL_MAX_VALUE`.

**Used in the notebook:** §4 Image preprocessing.

## `result_reporting.py`

**Purpose:** turns the results of the six runs into the results table and charts (assignment §5.6).

| Function | What it does |
|---|---|
| `build_results_table(model_run_results, model_labels)` → `pd.DataFrame` | One row per model with Model Label, Template, Activation, Test Accuracy, and Test Loss |
| `plot_model_results_comparison(results_table)` | Two bar charts comparing test accuracy and test loss across all models, each bar labeled to 4 decimals; the accuracy axis runs from 0.8 to 1.0 |
| `plot_training_history(training_results, model_label)` | Two line charts side by side: training vs validation accuracy, and training vs validation loss, per epoch (counted from 1) |
| `plot_confusion_matrix(confusion_matrix, class_names, model_label)` | Seaborn heatmap with the count in each cell; rows are true labels, columns are predicted labels |
| `display_classification_report(classification_report, model_label)` | Turns the report dictionary into a table and prints it |

**Logic:**
- The Template column comes from the model ID's prefix (`shallow_relu` → `Shallow`), and the Activation column from `ACTIVATION_DISPLAY_NAMES`.
- `model_labels` must be in the same order as `model_run_results`.
- `display_classification_report` drops the overall `accuracy` row, because it is a single number that pandas would otherwise repeat across every column.
- Every plotting function finishes with `plt.show()`, so the chart appears in the notebook cell that calls it.

**Dependencies:** Matplotlib, NumPy, pandas, seaborn. From `src/`: `ACTIVATION_DISPLAY_NAMES`, `ModelRunResults`, `TrainingResults`.

**Used in the notebook:** §8.1 Results table, §8.2 Six-model comparison, §8.3 Per-model curves, confusion matrix and classification report.
