# Main Flask application with authentication and database

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_bcrypt import Bcrypt
import sys
from pathlib import Path
import pickle
import numpy as np
from datetime import datetime
import pyotp
import qrcode
from io import BytesIO
import base64

# Add parent directory to import ml modules
sys.path.append(str(Path(__file__).parent.parent))

from ml.explain import explain_email
from ml.preprocess import TextPreprocessor
from models import db, User, Prediction

# Step 1: Initialize Flask application
app = Flask(__name__)
app.config['SECRET_KEY'] = 'phishing-classifier-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///phishing_classifier.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db.init_app(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


# Step 2: Load trained models
def load_models():
    model_dir = Path(__file__).parent.parent / 'ml' / 'saved_models'

    print("Loading models...")

    with open(model_dir / 'svm_model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open(model_dir / 'tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    with open(model_dir / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    print("Models loaded successfully")

    return model, vectorizer, label_encoder, model_dir


model, vectorizer, label_encoder, MODEL_DIR = load_models()
preprocessor = TextPreprocessor()


# Step 3: User loader for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Step 4: Home page route
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('classify'))
    return redirect(url_for('login'))


# Step 5: Registration route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('classify'))

    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')

        # Check if user exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))

        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('register'))

        # Create new user
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        new_user = User(username=username, email=email, password_hash=hashed_password)

        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


# Step 6: Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('classify'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if user and bcrypt.check_password_hash(user.password_hash, password):
            if user.two_fa_enabled:
                session['user_id_temp'] = user.id
                return redirect(url_for('verify_2fa'))
            else:
                login_user(user)
                flash('Login successful!', 'success')
                return redirect(url_for('classify'))
        else:
            flash('Invalid username or password', 'error')

    return render_template('login.html')


# Step 7: 2FA Setup route
@app.route('/setup-2fa', methods=['GET', 'POST'])
@login_required
def setup_2fa():
    if request.method == 'POST':
        token = request.form.get('token')

        totp = pyotp.TOTP(current_user.two_fa_secret)
        if totp.verify(token):
            current_user.two_fa_enabled = True
            db.session.commit()
            flash('2FA enabled successfully!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid token. Please try again.', 'error')

    # Generate 2FA secret
    if not current_user.two_fa_secret:
        secret = pyotp.random_base32()
        current_user.two_fa_secret = secret
        db.session.commit()

    # Generate QR code
    totp_uri = pyotp.totp.TOTP(current_user.two_fa_secret).provisioning_uri(
        name=current_user.email,
        issuer_name='Phishing Classifier'
    )

    qr = qrcode.QRCode(version=1, box_size=10, border=5)
    qr.add_data(totp_uri)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    qr_code = base64.b64encode(buffered.getvalue()).decode()

    return render_template('setup_2fa.html', qr_code=qr_code, secret=current_user.two_fa_secret)


# Step 8: 2FA Verification route
@app.route('/verify-2fa', methods=['GET', 'POST'])
def verify_2fa():
    if 'user_id_temp' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        token = request.form.get('token')
        user = User.query.get(session['user_id_temp'])

        totp = pyotp.TOTP(user.two_fa_secret)
        if totp.verify(token):
            session.pop('user_id_temp')
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('classify'))
        else:
            flash('Invalid 2FA token', 'error')

    return render_template('verify_2fa.html')


# Step 9: Classify email route
@app.route('/classify', methods=['GET', 'POST'])
@login_required
def classify():
    if request.method == 'POST':
        try:
            email_text = request.form.get('email_text', '')

            if not email_text.strip():
                flash('Please enter email text to analyze', 'error')
                return redirect(url_for('classify'))

            # Preprocess and predict
            cleaned_text = preprocessor.clean_text(email_text)
            vectorized = vectorizer.transform([cleaned_text])
            prediction = int(model.predict(vectorized)[0])

            # Calculate confidence
            decision = model.decision_function(vectorized)[0]
            confidence = 1 / (1 + np.exp(-abs(decision))) * 100

            # Get LIME explanation
            features = []
            try:
                explanation = explain_email(email_text, num_features=10,
                                            save_dir=str(MODEL_DIR))
                features = explanation['features']
            except:
                features = [("LIME explanation unavailable", 0.0)]

            # Save prediction to database
            new_prediction = Prediction(
                user_id=current_user.id,
                email_text=email_text,
                prediction=prediction,
                confidence=round(confidence, 2)
            )
            db.session.add(new_prediction)
            db.session.commit()

            result = {
                'prediction': prediction,
                'confidence': round(confidence, 2),
                'email_text': email_text,
                'features': features
            }

            return render_template('results.html', result=result)

        except Exception as e:
            flash(f'Error: {str(e)}', 'error')
            return redirect(url_for('classify'))

    return render_template('classify.html')


# Step 10: User dashboard route
@app.route('/dashboard')
@login_required
def dashboard():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()

    total_predictions = len(predictions)
    phishing_count = sum(1 for p in predictions if p.prediction == 1)
    legitimate_count = total_predictions - phishing_count

    stats = {
        'total': total_predictions,
        'phishing': phishing_count,
        'legitimate': legitimate_count
    }

    return render_template('dashboard.html', predictions=predictions, stats=stats)


# Step 11: Admin dashboard route
@app.route('/admin')
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash('Access denied. Admin only.', 'error')
        return redirect(url_for('dashboard'))

    users = User.query.all()
    all_predictions = Prediction.query.order_by(Prediction.timestamp.desc()).all()

    stats = {
        'total_users': len(users),
        'total_predictions': len(all_predictions),
        'phishing_detected': sum(1 for p in all_predictions if p.prediction == 1),
        'legitimate': sum(1 for p in all_predictions if p.prediction == 0)
    }

    return render_template('admin.html', users=users, predictions=all_predictions, stats=stats)


# Step 12: Logout route
@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully', 'success')
    return redirect(url_for('login'))


# Step 13: Initialize database
with app.app_context():
    db.create_all()
    print("Database tables created")

# Step 14: Run application
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)