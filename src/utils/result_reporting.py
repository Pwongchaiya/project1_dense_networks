import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.configurations.experiment_configurations import ACTIVATION_DISPLAY_NAMES
from src.configurations.pipeline_contracts import ModelRunResults, TrainingResults


def build_results_table(
    model_run_results: list[ModelRunResults],
    model_labels: list[str],
) -> pd.DataFrame:
    rows = [
        {
            'Model Label': model_label,
            'Template': run.model_configurations.model_name.split('_')[0].capitalize(),
            'Activation': ACTIVATION_DISPLAY_NAMES[run.model_configurations.activation_function],
            'Test Accuracy': run.evaluation_results.test_accuracy,
            'Test Loss': run.evaluation_results.test_loss,
        }
        for run, model_label in zip(model_run_results, model_labels)
    ]
    return pd.DataFrame(rows)


def plot_training_history(
    training_results: TrainingResults,
    model_label: str,
) -> None:
    history_df = pd.DataFrame(training_results.training_history)
    history_df.index = history_df.index + 1 
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    for axis, metric_name in zip(axes, ('accuracy', 'loss')):
        history_df[[metric_name, f'val_{metric_name}']].plot(ax=axis)
        axis.set_title(f'{metric_name.capitalize()}')
        axis.set_xlabel('Epoch')
        axis.set_ylabel(metric_name.capitalize())
        axis.grid(alpha=0.3)

    figure.suptitle(f'Training and Validation Curves: {model_label}', fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: tuple[str, ...],
    model_label: str,
) -> None:
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f'Confusion Matrix: {model_label}')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def display_classification_report(
    classification_report: dict,
    model_label: str,
) -> None:
    report_df = pd.DataFrame(classification_report).transpose()
    report_df = report_df.drop(index='accuracy', errors='ignore')

    print(f"\nClassification Report for {model_label}:\n")
    print(report_df.to_string())

def plot_model_results_comparison(results_table: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    for axis, metric_name in zip(axes, ('Test Accuracy', 'Test Loss')):
        sns.barplot(
            data=results_table,
            x='Model Label',
            y=metric_name,
            ax=axis
        )

        for container in axis.containers:
            axis.bar_label(container, fmt='%.4f', label_type='edge', fontsize=8)
        
        axis.set_title(f'{metric_name} Comparison')
        axis.tick_params(axis='x', rotation=30)

    axes[0].set_ylim(0.8, 1.0)
    figure.suptitle('Model Comparison on Test Set', fontsize=16)
    plt.tight_layout()
    plt.show()
        
