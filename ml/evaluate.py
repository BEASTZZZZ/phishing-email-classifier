# Evaluate trained SVM model and generate metrics

import numpy as np
import pickle
from pathlib import Path
from scipy.sparse import csr_matrix

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Step 1: Load saved model and data
def load_model_and_data(save_dir='saved_models'):
    print("Loading model and data...")

    # Load model
    with open(Path(save_dir) / 'svm_model.pkl', 'rb') as f:
        model = pickle.load(f)

    # Load label encoder
    with open(Path(save_dir) / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    # Load test data
    data = np.load(Path(save_dir) / 'train_test_data.npz', allow_pickle=True)
    X_test = data['X_test'].item()
    y_test = data['y_test']

    print(f"Test set: {X_test.shape[0]} samples")

    return model, label_encoder, X_test, y_test


# Step 2: Generate predictions
def generate_predictions(model, X_test):
    print("\nGenerating predictions...")
    predictions = model.predict(X_test)
    return predictions


# Step 3: Calculate performance metrics
def calculate_metrics(y_test, y_pred):
    print("\nCalculating metrics...")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

    return metrics


# Step 4: Display results
def display_results(metrics, y_test, y_pred, label_encoder):
    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nAccuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall: {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score: {metrics['f1_score'] * 100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"  True Negatives: {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives: {cm[1][1]}")

    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Legitimate', 'Phishing']))


# Step 5: Visualize confusion matrix
def plot_confusion_matrix(y_test, y_pred, save_path=None):
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"\nConfusion matrix saved to: {save_path}")

    plt.show()


# Step 6: Main execution function
def main():
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    save_dir = Path('saved_models')

    # Load model and data
    model, label_encoder, X_test, y_test = load_model_and_data(save_dir)

    # Generate predictions
    y_pred = generate_predictions(model, X_test)

    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred)

    # Display results
    display_results(metrics, y_test, y_pred, label_encoder)

    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()