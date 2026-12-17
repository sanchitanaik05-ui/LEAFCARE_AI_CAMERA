import hashlib
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

# ==========================================
# DATABASE LOCATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "leafcare.db"


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


# ==========================================
# INITIALIZE & MIGRATE DATABASE
# ==========================================

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            analysis_date TEXT NOT NULL,
            source TEXT DEFAULT 'Image Upload',
            severity TEXT DEFAULT 'N/A',
            notes TEXT DEFAULT '',

            FOREIGN KEY (user_id)
            REFERENCES users(id)
            ON DELETE CASCADE
        )
    """)

    # Safely migrate existing databases created before source/severity/notes existed
    cursor.execute("PRAGMA table_info(analyses)")
    existing_columns = {row[1] for row in cursor.fetchall()}

    migrations = {
        "source": "ALTER TABLE analyses ADD COLUMN source TEXT DEFAULT 'Image Upload'",
        "severity": "ALTER TABLE analyses ADD COLUMN severity TEXT DEFAULT 'N/A'",
        "notes": "ALTER TABLE analyses ADD COLUMN notes TEXT DEFAULT ''",
    }

    for col_name, alter_sql in migrations.items():
        if col_name not in existing_columns:
            cursor.execute(alter_sql)

    connection.commit()
    connection.close()


# ==========================================
# PASSWORD HASHING
# ==========================================

def hash_password(password, salt):

    password_bytes = password.encode("utf-8")
    salt_bytes = bytes.fromhex(salt)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password_bytes,
        salt_bytes,
        310000
    )

    return password_hash.hex()


# ==========================================
# USER REGISTRATION
# ==========================================

def register_user(username, email, password):

    connection = get_connection()
    cursor = connection.cursor()

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:

        cursor.execute("""
            INSERT INTO users (
                username,
                email,
                password_hash,
                salt
            )
            VALUES (?, ?, ?, ?)
        """, (username, email, password_hash, salt))

        connection.commit()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:

        return False, "Username or email already exists."

    finally:

        connection.close()


# ==========================================
# USER LOGIN
# ==========================================

def login_user(username, password):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT password_hash, salt
        FROM users
        WHERE username = ?
    """, (username,))

    user = cursor.fetchone()
    connection.close()

    if user is None:
        return False

    stored_hash, salt = user

    entered_hash = hash_password(password, salt)

    return secrets.compare_digest(
        stored_hash,
        entered_hash
    )


# ==========================================
# GET USER ID
# ==========================================

def get_user_id(username):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id
        FROM users
        WHERE username = ?
    """, (username,))

    user = cursor.fetchone()

    connection.close()

    if user:
        return user[0]

    return None


# ==========================================
# SAVE ANALYSIS PERMANENTLY
# ==========================================

def save_analysis(
    username,
    filename,
    prediction,
    confidence,
    analysis_date=None,
    source="Image Upload",
    severity="N/A",
    notes=""
):

    user_id = get_user_id(username)

    if user_id is None:
        return False

    if analysis_date is None:
        analysis_date = datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        )

    connection = get_connection()
    cursor = connection.cursor()

    try:

        cursor.execute("""
            INSERT INTO analyses (
                user_id,
                filename,
                prediction,
                confidence,
                analysis_date,
                source,
                severity,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            filename,
            prediction,
            float(confidence),
            analysis_date,
            str(source or "Image Upload"),
            str(severity or "N/A"),
            str(notes or "").strip(),
        ))

        connection.commit()

        return True

    except sqlite3.Error:

        return False

    finally:

        connection.close()


# ==========================================
# GET USER ANALYSIS HISTORY
# ==========================================

def get_user_analyses(username):

    user_id = get_user_id(username)

    if user_id is None:
        return []

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            filename,
            prediction,
            confidence,
            analysis_date,
            COALESCE(source, 'Image Upload'),
            COALESCE(severity, 'N/A'),
            COALESCE(notes, '')
        FROM analyses
        WHERE user_id = ?
        ORDER BY id DESC
    """, (user_id,))

    rows = cursor.fetchall()

    connection.close()

    return [
        {
            "id": row[0],
            "filename": row[1],
            "prediction": row[2],
            "confidence": row[3],
            "analysis_date": row[4],
            "source": row[5],
            "severity": row[6],
            "notes": row[7],
        }
        for row in rows
    ]


# ==========================================
# DELETE USER ANALYSIS RECORD
# ==========================================

def delete_analysis(record_id, username):

    user_id = get_user_id(username)
    if user_id is None:
        return False

    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            "DELETE FROM analyses WHERE id = ? AND user_id = ?",
            (int(record_id), user_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    except sqlite3.Error:
        return False
    finally:
        connection.close()
