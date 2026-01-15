# Train SVM model for phishing email classification

import numpy as np
import pickle
from pathlib import Path
from scipy.sparse import csr_matrix

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix


# Step 1: Load preprocessed data
def load_data(save_dir='saved_models'):
    print("Loading data...")
    data = np.load(Path(save_dir) / 'train_test_data.npz', allow_pickle=True)

    X_train = data['X_train'].item()
    X_test = data['X_test'].item()
    y_train = data['y_train']
    y_test = data['y_test']

    print(f"Training: {X_train.shape[0]} samples")
    print(f"Testing: {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test


# Step 2: Train SVM classifier
def train_svm(X_train, y_train):
    print("\nTraining SVM model...")

    model = SVC(
        kernel='linear',
        C=1.0,
        random_state=42,
        verbose=True
    )

    model.fit(X_train, y_train)
    print("Training complete")

    return model


# Step 3: Evaluate model performance
def evaluate_model(model, X_train, X_test, y_train, y_test):
    print("\nEvaluating model...")

    # Training performance
    y_train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)

    # Test performance
    y_test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)

    print(f"\nTraining Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Precision: {test_prec * 100:.2f}%")
    print(f"Test Recall: {test_rec * 100:.2f}%")
    print(f"Test F1-Score: {test_f1 * 100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print("\nConfusion Matrix:")
    print(f"  True Negatives: {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives: {cm[1][1]}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=['Legitimate', 'Phishing']))

    return test_acc, y_test_pred


# Step 4: Save trained model
def save_model(model, save_dir='saved_models'):
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True, parents=True)

    with open(save_path / 'svm_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print(f"\nModel saved to: {save_path / 'svm_model.pkl'}")


# Step 5: Main execution function
def main():
    print("=" * 80)
    print("SVM MODEL TRAINING")
    print("=" * 80)

    save_dir = Path('saved_models')

    # Load data
    X_train, X_test, y_train, y_test = load_data(save_dir)

    # Train model
    model = train_svm(X_train, y_train)

    # Evaluate
    accuracy, predictions = evaluate_model(model, X_train, X_test, y_train, y_test)

    # Save model
    save_model(model, save_dir)

    print("\n" + "=" * 80)
    print(f"MODEL TRAINING COMPLETE - Accuracy: {accuracy * 100:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()