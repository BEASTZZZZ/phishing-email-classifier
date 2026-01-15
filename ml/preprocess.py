import pandas as pd
import numpy as np
import re
import pickle
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE




# Step 1: Create text preprocessing class
class TextPreprocessor:
    def __init__(self):
        # Download NLTK resources if not available
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)

        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab', quiet=True)

        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def clean_text(self, text):
        # Handle missing values
        if pd.isna(text):
            return ""

        # Convert to lowercase
        text = str(text).lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Tokenize text
        tokens = word_tokenize(text)

        # Remove stopwords and apply stemming
        tokens = [self.stemmer.stem(word) for word in tokens
                  if word not in self.stop_words and len(word) > 2]

        return ' '.join(tokens)




    # Step 2: Main preprocessing pipeline
    def preprocess_emails(data_path, save_dir='saved_models'):
        # Load dataset
        print("Loading dataset...")
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} emails")

        # Combine subject and body
        print("Combining subject and body...")
        df['text'] = df['subject'].fillna('') + " " + df['body'].fillna('')

        # Initialize preprocessor
        preprocessor = TextPreprocessor()

        # Clean all text
        print("Cleaning text...")
        df['cleaned_text'] = df['text'].apply(preprocessor.clean_text)

        # Remove empty texts
        empty_count = (df['cleaned_text'] == '').sum()
        if empty_count > 0:
            print(f"Removing {empty_count} empty texts")
            df = df[df['cleaned_text'] != ''].reset_index(drop=True)

        print(f"Final dataset: {len(df)} emails")

        return df




    # Step 3: Create TF-IDF features
    def create_tfidf_features(df):
        print("Creating TF-IDF features...")

        # Initialize vectorizer
        tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.8,
            sublinear_tf=True
        )

        # Fit and transform
        X_tfidf = tfidf_vectorizer.fit_transform(df['cleaned_text'])

        print(f"Shape: {X_tfidf.shape}")
        print(f"Features: {X_tfidf.shape[1]}")
        print(f"Sparsity: {(1 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100:.2f}%")

        return X_tfidf, tfidf_vectorizer




    # Step 4: Encode labels and split data
    def prepare_train_test_split(X_tfidf, df):
        # Encode labels
        print("Encoding labels...")
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(df['label'])

        print("Label mapping:")
        for i, label in enumerate(label_encoder.classes_):
            count = (y == i).sum()
            print(f"  {label} -> {i} ({count} samples)")

        # Train-test split
        print("\nSplitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        print(f"Training: {X_train.shape[0]} samples")
        print(f"Testing: {X_test.shape[0]} samples")

        return X_train, X_test, y_train, y_test, label_encoder




    # Step 5: Balance training data with SMOTE
    def apply_smote(X_train, y_train):
        print("Checking class balance...")
        unique, counts = np.unique(y_train, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"  Class {label}: {count}")

        imbalance_ratio = max(counts) / min(counts)
        print(f"Imbalance ratio: {imbalance_ratio:.2f}")

        if imbalance_ratio > 1.05:
            print("Applying SMOTE...")
            smote = SMOTE(random_state=42, k_neighbors=5)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

            print("After SMOTE:")
            unique, counts = np.unique(y_train_balanced, return_counts=True)
            for label, count in zip(unique, counts):
                print(f"  Class {label}: {count}")

            return X_train_balanced, y_train_balanced
        else:
            print("Classes already balanced, skipping SMOTE")
            return X_train, y_train




# Step 6: Save preprocessing objects
def save_objects(tfidf_vectorizer, label_encoder, X_train, X_test, y_train, y_test, save_dir):
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True, parents=True)

    # Save vectorizer
    with open(save_path / 'tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    print("Saved: tfidf_vectorizer.pkl")

    # Save label encoder
    with open(save_path / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("Saved: label_encoder.pkl")

    # Save train/test data
    np.savez_compressed(
        save_path / 'train_test_data.npz',
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )
    print("Saved: train_test_data.npz")

    print(f"\nAll files saved to: {save_path}")




# Step 7: Main execution function
def main():
    print("=" * 80)
    print("EMAIL PREPROCESSING PIPELINE")
    print("=" * 80)

    # File paths
    data_path = Path('../data/processed/merged_email_dataset.csv')
    save_dir = Path('saved_models')

    # Run preprocessing pipeline
    df = preprocess_emails(data_path, save_dir)

    # Create TF-IDF features
    X_tfidf, tfidf_vectorizer = create_tfidf_features(df)

    # Prepare train/test split
    X_train, X_test, y_train, y_test, label_encoder = prepare_train_test_split(X_tfidf, df)

    # Apply SMOTE
    X_train, y_train = apply_smote(X_train, y_train)

    # Save everything
    save_objects(tfidf_vectorizer, label_encoder, X_train, X_test, y_train, y_test, save_dir)

    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()