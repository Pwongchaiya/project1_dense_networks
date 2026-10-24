import numpy as np
from tensorflow import keras

from src.configurations.experiment_configurations import BATCH_SIZE
from src.configurations.pipeline_contracts import TrainingConfigurations, TrainingResults


def train_model(
    model: keras.Model,
    x_images: np.ndarray,
    y_labels: np.ndarray,
    training_configurations: TrainingConfigurations
) -> TrainingResults:
    """Fit with early stopping on val_loss; validation_split holds out the LAST fraction, unshuffled."""
    early_stopping_callback = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=training_configurations.early_stopping_patience,
        restore_best_weights=True
    )

    history = model.fit(
        x=x_images,
        y=y_labels,
        epochs=training_configurations.epoch_cap,
        batch_size=BATCH_SIZE,
        validation_split=training_configurations.validation_split,
        callbacks=[early_stopping_callback],
        verbose=0
    )

    return TrainingResults(
        training_history=history.history,
        number_of_epochs_trained=len(history.history['loss'])
    )