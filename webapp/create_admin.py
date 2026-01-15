from app import app, db, User, bcrypt

with app.app_context():
    # Check if admin exists
    existing_admin = User.query.filter_by(username='admin').first()

    if existing_admin:
        print("Admin user already exists!")
    else:
        # Create admin user
        admin_password = bcrypt.generate_password_hash('admin123').decode('utf-8')
        admin = User(
            username='admin',
            email='admin@phishing.com',
            password_hash=admin_password,
            is_admin=True
        )
        db.session.add(admin)
        db.session.commit()
        print("Admin user created successfully!")
        print("Username: admin")
        print("Password: admin123")