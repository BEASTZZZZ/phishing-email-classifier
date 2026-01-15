# Explain model predictions using LIME

import numpy as np
import pickle
import re
from pathlib import Path

from lime.lime_text import LimeTextExplainer

from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords


# Step 1: Text cleaning for LIME
class TextCleaner:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def clean(self, text):
        if not text:
            return ""

        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        tokens = word_tokenize(text)
        tokens = [self.stemmer.stem(word) for word in tokens
                  if word not in self.stop_words and len(word) > 2]

        return ' '.join(tokens)


# Step 2: Load saved models
def load_models(save_dir='saved_models'):
    save_path = Path(save_dir)

    with open(save_path / 'svm_model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open(save_path / 'tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    with open(save_path / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    return model, vectorizer, label_encoder


# Step 3: Create prediction function for LIME
def create_predict_function(model, vectorizer, cleaner):
    def predict_proba(texts):
        cleaned_texts = [cleaner.clean(text) for text in texts]
        vectorized = vectorizer.transform(cleaned_texts)

        # Get decision function scores
        decision_scores = model.decision_function(vectorized)

        # Convert to probabilities using sigmoid
        # For binary classification, decision_function returns 1D array
        if len(decision_scores.shape) == 1:
            # Probability for class 1 (phishing)
            prob_class_1 = 1 / (1 + np.exp(-decision_scores))
            # Probability for class 0 (legitimate)
            prob_class_0 = 1 - prob_class_1
            # Stack them together
            probs = np.column_stack([prob_class_0, prob_class_1])
        else:
            probs = decision_scores

        return probs

    return predict_proba


# Step 4: Explain single email prediction
def explain_email(email_text, num_features=10, save_dir='saved_models'):
    try:
        # Load models
        model, vectorizer, label_encoder = load_models(save_dir)

        # Initialize cleaner
        cleaner = TextCleaner()

        # Create prediction function
        predict_fn = create_predict_function(model, vectorizer, cleaner)

        # Initialize LIME explainer
        explainer = LimeTextExplainer(
            class_names=['Legitimate', 'Phishing'],
            bow=False
        )

        # Generate explanation
        explanation = explainer.explain_instance(
            email_text,
            predict_fn,
            num_features=num_features,
            num_samples=5000
        )

        # Get prediction probabilities
        probs = explanation.predict_proba
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class] * 100)

        # Get feature importance - try predicted class first, then fallback
        try:
            feature_list = explanation.as_list(label=predicted_class)
        except (KeyError, IndexError):
            # If predicted class fails, try the other class
            other_class = 1 - predicted_class
            try:
                feature_list = explanation.as_list(label=other_class)
                # Flip the weights since we're using opposite class
                feature_list = [(word, -weight) for word, weight in feature_list]
            except:
                # Last resort: return empty features
                feature_list = [("No features available", 0.0)]

        # Sort by absolute weight (importance)
        feature_list = sorted(feature_list, key=lambda x: abs(x[1]), reverse=True)

        return {
            'prediction': ['Legitimate', 'Phishing'][predicted_class],
            'confidence': confidence,
            'features': feature_list,
            'probabilities': probs.tolist()
        }

    except Exception as e:
        print(f"LIME explanation error: {str(e)}")
        import traceback
        traceback.print_exc()

        # Return basic prediction without LIME
        cleaned = cleaner.clean(email_text)
        vectorized = vectorizer.transform([cleaned])
        pred = int(model.predict(vectorized)[0])
        decision = model.decision_function(vectorized)[0]
        conf = float((1 / (1 + np.exp(-abs(decision)))) * 100)

        return {
            'prediction': ['Legitimate', 'Phishing'][pred],
            'confidence': conf,
            'features': [("LIME explanation unavailable", 0.0)],
            'probabilities': [0.5, 0.5]
        }


# Step 5: Main execution for testing
def main():
    print("=" * 60)
    print("LIME EXPLANATION TEST")
    print("=" * 60)

    # Test phishing email
    phishing_email = """
    URGENT! Your account will be closed.
    Click here to verify: http://fake-site.com
    Act immediately!
    """

    print("\n[TEST 1] Phishing Email:")
    print(phishing_email)

    result = explain_email(phishing_email, save_dir='saved_models')

    print(f"\nPrediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print("\nTop contributing words:")
    for feature, weight in result['features'][:5]:
        print(f"  {feature}: {weight:.4f}")

    # Test legitimate email
    legitimate_email = """
    Hi Team,

    Quick reminder about our project meeting tomorrow at 2 PM.
    Please review the quarterly report.

    Best regards,
    John
    """

    print("\n" + "=" * 60)
    print("\n[TEST 2] Legitimate Email:")
    print(legitimate_email)

    result2 = explain_email(legitimate_email, save_dir='saved_models')

    print(f"\nPrediction: {result2['prediction']}")
    print(f"Confidence: {result2['confidence']:.2f}%")
    print("\nTop contributing words:")
    for feature, weight in result2['features'][:5]:
        print(f"  {feature}: {weight:.4f}")

    print("\n" + "=" * 60)
    print("EXPLANATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()