import os
from flask import Flask, render_template, session
from config import Config
from models import db, Notification
from routes.main_routes import main_bp
from routes.auth_routes import auth_bp
from routes.patient_routes import patient_bp
from routes.doctor_routes import doctor_bp
from routes.admin_routes import admin_bp
from routes.appointment_routes import appointment_bp
from routes.predict_routes import predict_bp
from routes.teleconsultation_routes import teleconsultation_bp
from utils.predictor import get_predictor

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Ensure upload directory exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(os.path.join(app.config['BASE_DIR'], 'database'), exist_ok=True)

    # Initialize Database
    db.init_app(app)

    # Preload AI Disease Classifier Model
    try:
        predictor = get_predictor()
        if predictor.is_loaded:
            print(f"[AI Model] Successfully preloaded {predictor.arch} on {predictor.device}!")
        else:
            print(f"[AI Model] Checkpoint not found at {predictor.model_path}. Predictor in waiting mode.")
    except Exception as err:
        print(f"[AI Model] Warning during model initialization: {err}")

    # Register Blueprints
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(patient_bp)
    app.register_blueprint(doctor_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(appointment_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(teleconsultation_bp)

    # Global context variables for templates
    @app.context_processor
    def inject_global_context():
        unread_count = 0
        if 'user_id' in session:
            unread_count = Notification.query.filter_by(user_id=session['user_id'], is_read=False).count()
        return {
            'unread_notifications': unread_count,
            'current_year': 2026
        }

    # Error handlers
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template('base.html', error_title="404 - Page Not Found", error_msg="The requested medical resource or route could not be found."), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template('base.html', error_title="500 - Server Error", error_msg="An unexpected system anomaly occurred. Our technical staff has been notified."), 500

    return app

if __name__ == '__main__':
    app = create_app()
    with app.app_context():
        db.create_all()
    print("AI-Based Skin Disease Detection & Teleconsultation Platform Server starting on http://127.0.0.1:5000...")
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
