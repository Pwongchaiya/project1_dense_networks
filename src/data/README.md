# `src/data/`

Getting a dataset into memory and looking at it before training (notebook §2–3). Files here import only third-party libraries and `src/configurations/`; the notebook connects them to the other packages.

## `data_loading.py`

**Purpose:** turns the raw arrays from a Keras dataset loader into one `ImageDataset` with a standard shape, so the rest of the pipeline does not depend on which dataset was loaded.

| Function | What it does |
|---|---|
| `load_image_dataset(dataset_name, loaded_data, class_names)` → `ImageDataset` | Unpacks `((x_train, y_train), (x_test, y_test))`, passes both splits through `convert_to_standard_form`, and returns them in an `ImageDataset` |
| `convert_to_standard_form(x_images, y_labels)` → `(x_images, y_labels)` | Flattens the labels to one dimension. If the images are in color (4-D: count × height × width × RGB), converts them to grayscale with the luminance weights 0.299 R + 0.587 G + 0.114 B and stores them as `uint8` |

**Logic:**
- Nothing is downloaded here. The caller passes the result of a loader such as `keras.datasets.fashion_mnist.load_data()`, so the function works with any arrays of that shape.
- Fashion MNIST is already grayscale with one-dimensional labels, so both conversions leave it unchanged. They exist for color datasets such as CIFAR-10, whose labels have shape `(N, 1)`.
- Pixel values stay in the 0–255 range; scaling happens later in `src/utils/image_preprocessing.py`.

**Dependencies:** NumPy. From `src/`: `ImageDataset` (`configurations/pipeline_contracts.py`).

**Used in the notebook:** §2 Data loading.

## `data_exploration.py`

**Purpose:** exploratory charts that show class balance and what each class looks like (assignment §5.3).

| Function | What it does |
|---|---|
| `compute_class_counts(y_labels, class_names)` → `np.ndarray` | Counts how many labels equal each class index 0 to n − 1 |
| `plot_class_distribution(y_labels, class_names, title)` | Bar chart of those counts, one bar per class name |
| `plot_sample_images(x_images, y_labels, class_names)` | Two-row grid showing the first image of each class, titled with its class name; spare grid cells are hidden |

**Logic:**
- `class_names` must be in label order, because position *i* in the tuple is used as the name for label *i*.
- `plot_sample_images` needs the unflattened images (28 × 28), so it runs on the raw data before preprocessing.
- Every plotting function finishes with `plt.show()`, so the chart appears in the notebook cell that calls it.

**Dependencies:** NumPy, Matplotlib. Nothing from `src/`.

**Used in the notebook:** §3.1 Class distribution, §3.2 Sample images.
