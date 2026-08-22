import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dermatology_ai_telemed_secret_key_2026_secure'
    
    # Base Directory
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    # Upload Configurations
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB Max upload size
    
    # Database Configuration
    # Supports MySQL URI with fallback to SQLite for seamless local running
    MYSQL_USER = os.environ.get('MYSQL_USER', 'root')
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '')
    MYSQL_HOST = os.environ.get('MYSQL_HOST', 'localhost')
    MYSQL_DB = os.environ.get('MYSQL_DB', 'skin_disease_db')
    
    # Default to MySQL string if specified in env, otherwise fallback to SQLite for immediate testing
    USE_MYSQL = os.environ.get('USE_MYSQL', 'False').lower() in ('true', '1', 't')
    
    if USE_MYSQL:
        SQLALCHEMY_DATABASE_URI = f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}/{MYSQL_DB}"
    else:
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(BASE_DIR, 'database', 'skin_disease.db')}"
        
    SQLALCHEMY_TRACK_MODIFICATIONS = False
