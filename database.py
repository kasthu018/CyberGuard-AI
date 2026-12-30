import csv
import hashlib
import hmac
import secrets
import re
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_FILE = PROJECT_DIR / "cyberguard.db"
SESSION_TIMEOUT_MINUTES = 5
PASSWORD_ITERATIONS = 240_000
VERIFICATION_CODE_MINUTES = 10
VERIFICATION_MAX_ATTEMPTS = 5


def utc_now():
    return datetime.now(timezone.utc)


def database_connection(database_file=DATABASE_FILE):
    # Keep database connections lightweight. The database is already using
    # SQLite WAL mode; changing journal_mode on every connection can require
    # a database lock and can make Streamlit appear to hang during reruns.
    connection = sqlite3.connect(database_file, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def hash_password(password, salt_hex=None):
    salt_hex = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PASSWORD_ITERATIONS,
    ).hex()
    return salt_hex, digest


def verify_password(password, salt_hex, expected_hash):
    _, calculated_hash = hash_password(password, salt_hex)
    return hmac.compare_digest(calculated_hash, expected_hash)


def initialise_database(database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                phone TEXT,
                email_verified INTEGER NOT NULL DEFAULT 0
                    CHECK (email_verified IN (0, 1)),
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysed_at TEXT NOT NULL,
                username TEXT NOT NULL,
                message TEXT NOT NULL,
                prediction TEXT NOT NULL,
                risk TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'None',
                matched_keywords TEXT NOT NULL DEFAULT '',
                cyberbullying_probability REAL NOT NULL,
                FOREIGN KEY (username) REFERENCES users(username)
                    ON UPDATE CASCADE ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS reported_cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT UNIQUE,
                reported_by TEXT NOT NULL,
                message TEXT NOT NULL,
                prediction TEXT NOT NULL,
                risk TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'None',
                matched_keywords TEXT NOT NULL DEFAULT '',
                cyberbullying_probability REAL NOT NULL,
                reported_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending Review',
                FOREIGN KEY (reported_by) REFERENCES users(username)
                    ON UPDATE CASCADE ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS generated_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id TEXT NOT NULL UNIQUE,
                generated_for TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                total_analyses INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_sessions (
                token_hash TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_activity TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (username) REFERENCES users(username)
                    ON UPDATE CASCADE ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS migration_metadata (
                migration_key TEXT PRIMARY KEY,
                completed_at TEXT NOT NULL,
                records_imported INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS verification_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                purpose TEXT NOT NULL
                    CHECK (purpose IN ('email_verification', 'password_reset')),
                code_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                consumed_at TEXT,
                FOREIGN KEY (username) REFERENCES users(username)
                    ON UPDATE CASCADE ON DELETE CASCADE
            );
            """
        )

        user_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(users)")
        }
        if "phone" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN phone TEXT")
        if "email_verified" not in user_columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN email_verified "
                "INTEGER NOT NULL DEFAULT 1"
            )

        detection_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(detection_logs)")
        }
        if "category" not in detection_columns:
            connection.execute(
                "ALTER TABLE detection_logs ADD COLUMN category "
                "TEXT NOT NULL DEFAULT 'None'"
            )
        if "matched_keywords" not in detection_columns:
            connection.execute(
                "ALTER TABLE detection_logs ADD COLUMN matched_keywords "
                "TEXT NOT NULL DEFAULT ''"
            )

        reported_case_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(reported_cases)")
        }
        if "category" not in reported_case_columns:
            connection.execute(
                "ALTER TABLE reported_cases ADD COLUMN category "
                "TEXT NOT NULL DEFAULT 'None'"
            )
        if "matched_keywords" not in reported_case_columns:
            connection.execute(
                "ALTER TABLE reported_cases ADD COLUMN matched_keywords "
                "TEXT NOT NULL DEFAULT ''"
            )

        existing_admin = connection.execute(
            "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
            ("admin",),
        ).fetchone()
        if existing_admin is None:
            salt, password_hash = hash_password("Admin1234*")
            connection.execute(
                """
                INSERT INTO users (
                    username, email, password_hash, password_salt,
                    role, created_at, email_verified
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    "admin",
                    "admin@gmail.com",
                    password_hash,
                    salt,
                    "admin",
                    utc_now().isoformat(),
                ),
            )

    # Do not resequence detection IDs during normal application startup.
    # This can be expensive when detection_logs contains many records.


def _migration_completed(connection, migration_key):
    return connection.execute(
        "SELECT 1 FROM migration_metadata WHERE migration_key = ?",
        (migration_key,),
    ).fetchone() is not None


def _mark_migration(connection, migration_key, records_imported):
    connection.execute(
        """
        INSERT OR REPLACE INTO migration_metadata (
            migration_key, completed_at, records_imported
        ) VALUES (?, ?, ?)
        """,
        (migration_key, utc_now().isoformat(), records_imported),
    )


def _read_csv_rows(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def migrate_csv_data(
    users_file,
    logs_file,
    reports_file,
    database_file=DATABASE_FILE,
):
    """Import existing CSV rows once, leaving every original CSV untouched."""
    users_file = Path(users_file)
    logs_file = Path(logs_file)
    reports_file = Path(reports_file)
    imported = {"users": 0, "logs": 0, "reports": 0}

    with database_connection(database_file) as connection:
        if users_file.exists() and not _migration_completed(
            connection, "users_csv_v1"
        ):
            for row in _read_csv_rows(users_file):
                username = str(row.get("username", "")).strip()
                email = str(row.get("email", "")).strip().lower()
                password = str(row.get("password", ""))
                role = str(row.get("role", "user")).strip().lower()
                if not username or not email or not password:
                    continue
                if role not in {"user", "admin"}:
                    role = "user"
                salt, password_hash = hash_password(password)
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO users (
                        username, email, password_hash, password_salt,
                        role, created_at, email_verified
                    ) VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        username,
                        email,
                        password_hash,
                        salt,
                        role,
                        utc_now().isoformat(),
                    ),
                )
                imported["users"] += max(cursor.rowcount, 0)
            _mark_migration(connection, "users_csv_v1", imported["users"])

        if logs_file.exists() and not _migration_completed(
            connection, "logs_csv_v1"
        ):
            for row in _read_csv_rows(logs_file):
                username = str(row.get("Username", "")).strip()
                message = str(row.get("Message", "")).strip()
                user_exists = connection.execute(
                    "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                    (username,),
                ).fetchone()
                if not username or not message or user_exists is None:
                    continue
                try:
                    probability = float(row.get("Confidence", 0))
                except (TypeError, ValueError):
                    probability = 0.0
                cursor = connection.execute(
                    """
                    INSERT INTO detection_logs (
                        analysed_at, username, message, prediction, risk,
                        category, matched_keywords, cyberbullying_probability
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(row.get("Time", "")).strip()
                        or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        username,
                        message,
                        str(row.get("Prediction", "")).strip(),
                        str(row.get("Risk", "Non-Cyberbullying")).strip()
                        or "Non-Cyberbullying",
                        str(row.get("Category", "None")).strip() or "None",
                        str(row.get("Matched Keywords", "")).strip(),
                        probability,
                    ),
                )
                imported["logs"] += max(cursor.rowcount, 0)
            _mark_migration(connection, "logs_csv_v1", imported["logs"])

        if reports_file.exists() and not _migration_completed(
            connection, "reports_csv_v1"
        ):
            for row in _read_csv_rows(reports_file):
                reported_by = str(row.get("Reported By", "")).strip()
                message = str(row.get("Message", "")).strip()
                user_exists = connection.execute(
                    "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                    (reported_by,),
                ).fetchone()
                if (
                    not reported_by
                    or not message
                    or user_exists is None
                ):
                    continue
                try:
                    probability = float(row.get("Confidence", 0))
                except (TypeError, ValueError):
                    probability = 0.0
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO reported_cases (
                        case_id, reported_by, message, prediction, risk,
                        category, matched_keywords, cyberbullying_probability,
                        reported_at, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(row.get("Case ID", "")).strip() or None,
                        reported_by,
                        message,
                        str(row.get("Prediction", "")).strip(),
                        str(row.get("Risk", "High")).strip() or "High",
                        str(row.get("Category", "None")).strip() or "None",
                        str(row.get("Matched Keywords", "")).strip(),
                        probability,
                        str(row.get("Date", "")).strip()
                        or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        str(row.get("Status", "Pending Review")).strip()
                        or "Pending Review",
                    ),
                )
                imported["reports"] += max(cursor.rowcount, 0)
            _mark_migration(
                connection,
                "reports_csv_v1",
                imported["reports"],
            )

    return imported


def get_user(username, database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        row = connection.execute(
            """
            SELECT username, email, phone, role, created_at,
                   email_verified
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        ).fetchone()
    return dict(row) if row else None


def authenticate_user(username, password, database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        row = connection.execute(
            """
            SELECT username, email, phone, role, email_verified,
                   password_hash, password_salt
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        ).fetchone()
    if row is None:
        return None
    if not verify_password(password, row["password_salt"], row["password_hash"]):
        return None
    return {
        "username": row["username"],
        "email": row["email"],
        "phone": row["phone"],
        "role": row["role"],
        "email_verified": bool(row["email_verified"]),
    }


def create_user(username, email, password, role="user", database_file=DATABASE_FILE):
    salt, password_hash = hash_password(password)
    try:
        with database_connection(database_file) as connection:
            connection.execute(
                """
                INSERT INTO users (
                    username, email, password_hash, password_salt,
                    role, created_at, email_verified
                ) VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    username,
                    email,
                    password_hash,
                    salt,
                    role,
                    utc_now().isoformat(),
                ),
            )
        return True, "Account created successfully."
    except sqlite3.IntegrityError:
        if get_user(username, database_file):
            return False, "That username already exists."
        return False, "That email has already been registered."


def list_users(database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        rows = connection.execute(
            """
            SELECT username, email, phone, role, created_at,
                   email_verified
            FROM users
            ORDER BY id
            """
        ).fetchall()
    return [dict(row) for row in rows]



def delete_user_account(
    username,
    database_file=DATABASE_FILE,
):
    """Permanently delete one normal user and all system-held data tied to it.

    Database effects:
    - Deletes the user account.
    - SQLite ON DELETE CASCADE removes detection history, reported cases,
      active sessions, and verification codes for that user.
    - Removes generated-report metadata tied directly to that user.

    File effects:
    - Removes that user's locally saved CSV/PDF export folders.
    - Removes locally saved ADMIN CSV/PDF exports because an older system-wide
      export may still contain the deleted user's historical detections.
      New reports are generated from the remaining database records only.

    Admin accounts cannot be deleted through this function.
    """
    username_text = str(username or "").strip()
    if not username_text:
        return {
            "success": False,
            "message": "Select a user account to delete.",
            "deleted_detections": 0,
            "deleted_cases": 0,
        }

    with database_connection(database_file) as connection:
        user_row = connection.execute(
            """
            SELECT username, role
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username_text,),
        ).fetchone()

        if user_row is None:
            return {
                "success": False,
                "message": "The selected account could not be found.",
                "deleted_detections": 0,
                "deleted_cases": 0,
            }

        if str(user_row["role"]).strip().lower() == "admin":
            return {
                "success": False,
                "message": "Administrator accounts cannot be deleted here.",
                "deleted_detections": 0,
                "deleted_cases": 0,
            }

        canonical_username = str(user_row["username"])

        detection_count = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM detection_logs
            WHERE username = ? COLLATE NOCASE
            """,
            (canonical_username,),
        ).fetchone()["total"]

        case_count = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM reported_cases
            WHERE reported_by = ? COLLATE NOCASE
            """,
            (canonical_username,),
        ).fetchone()["total"]

        # generated_reports is an older metadata table without a foreign key.
        # Delete any records explicitly tied to the user's username.
        connection.execute(
            """
            DELETE FROM generated_reports
            WHERE generated_for = ? COLLATE NOCASE
            """,
            (canonical_username,),
        )

        # The FK cascades remove detection_logs, reported_cases,
        # user_sessions and verification_codes.
        cursor = connection.execute(
            """
            DELETE FROM users
            WHERE username = ? COLLATE NOCASE
              AND role = 'user'
            """,
            (canonical_username,),
        )

        if cursor.rowcount != 1:
            return {
                "success": False,
                "message": "The account could not be deleted.",
                "deleted_detections": 0,
                "deleted_cases": 0,
            }

    # Remove local export files AFTER the committed database deletion.
    safe_username = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        canonical_username,
    ).strip("_") or "user"

    export_root = PROJECT_DIR / "exports"
    export_targets = [
        export_root / "pdf" / "users" / safe_username,
        export_root / "csv" / "users" / safe_username,

        # Existing system-wide exports may contain the deleted user's data.
        # Removing them guarantees the locally stored report set no longer
        # contains stale user history. New admin reports can be regenerated.
        export_root / "pdf" / "admin",
        export_root / "csv" / "admin",
    ]

    removed_export_files = 0
    export_warnings = []

    for target in export_targets:
        try:
            if target.is_dir():
                removed_export_files += sum(
                    1 for item in target.rglob("*") if item.is_file()
                )
                shutil.rmtree(target)
            elif target.is_file():
                target.unlink()
                removed_export_files += 1
        except OSError as error:
            export_warnings.append(f"{target}: {error}")

    # Re-create admin export folders so report generation still works
    # immediately after deletion.
    for admin_folder in (
        export_root / "pdf" / "admin",
        export_root / "csv" / "admin",
    ):
        try:
            admin_folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            export_warnings.append(f"{admin_folder}: {error}")

    message = (
        f"Account '{canonical_username}' deleted permanently. "
        f"{int(detection_count)} detection(s) and {int(case_count)} "
        "reported case(s) were removed."
    )
    if removed_export_files:
        message += (
            f" {removed_export_files} locally saved report/export file(s) "
            "were removed to prevent stale user data remaining in old reports."
        )
    if export_warnings:
        message += (
            " The database deletion succeeded, but some local export files "
            "could not be removed."
        )

    return {
        "success": True,
        "message": message,
        "username": canonical_username,
        "deleted_detections": int(detection_count),
        "deleted_cases": int(case_count),
        "removed_export_files": int(removed_export_files),
        "export_warnings": export_warnings,
    }



def _verification_code_hash(username, purpose, code):
    value = f"{str(username).lower()}:{purpose}:{code}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def issue_verification_code(
    username,
    purpose,
    database_file=DATABASE_FILE,
):
    """Create a six-digit, short-lived email verification code."""
    allowed_purposes = {"email_verification", "password_reset"}
    if purpose not in allowed_purposes:
        return {
            "success": False,
            "message": "Unsupported verification purpose.",
        }

    with database_connection(database_file) as connection:
        user = connection.execute(
            """
            SELECT username, email, email_verified
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        ).fetchone()
        if user is None:
            return {
                "success": False,
                "message": "Account could not be found.",
            }
        if purpose == "email_verification" and user["email_verified"]:
            return {
                "success": False,
                "message": "This email address is already verified.",
            }

        code = f"{secrets.randbelow(1_000_000):06d}"
        now = utc_now()
        expires_at = now + timedelta(minutes=VERIFICATION_CODE_MINUTES)
        connection.execute(
            """
            DELETE FROM verification_codes
            WHERE username = ? COLLATE NOCASE AND purpose = ?
            """,
            (user["username"], purpose),
        )
        connection.execute(
            """
            INSERT INTO verification_codes (
                username, purpose, code_hash, created_at, expires_at,
                attempts, consumed_at
            ) VALUES (?, ?, ?, ?, ?, 0, NULL)
            """,
            (
                user["username"],
                purpose,
                _verification_code_hash(user["username"], purpose, code),
                now.isoformat(),
                expires_at.isoformat(),
            ),
        )

    return {
        "success": True,
        "message": "Verification code created.",
        "username": user["username"],
        "email": user["email"],
        "code": code,
        "expires_minutes": VERIFICATION_CODE_MINUTES,
    }


def verify_verification_code(
    username,
    purpose,
    code,
    database_file=DATABASE_FILE,
):
    """Validate one code, applying attempt and expiry limits."""
    with database_connection(database_file) as connection:
        record = connection.execute(
            """
            SELECT id, username, code_hash, expires_at, attempts
            FROM verification_codes
            WHERE username = ? COLLATE NOCASE
              AND purpose = ?
              AND consumed_at IS NULL
            ORDER BY id DESC
            LIMIT 1
            """,
            (username, purpose),
        ).fetchone()

        if record is None:
            return False, "Request a new verification code first."
        if datetime.fromisoformat(record["expires_at"]) <= utc_now():
            return False, "The verification code has expired. Request a new one."
        if int(record["attempts"]) >= VERIFICATION_MAX_ATTEMPTS:
            return False, "Too many incorrect attempts. Request a new code."

        expected_hash = _verification_code_hash(
            record["username"],
            purpose,
            str(code).strip(),
        )
        if not hmac.compare_digest(expected_hash, record["code_hash"]):
            connection.execute(
                """
                UPDATE verification_codes
                SET attempts = attempts + 1
                WHERE id = ?
                """,
                (record["id"],),
            )
            return False, "The verification code is incorrect."

        connection.execute(
            """
            UPDATE verification_codes
            SET consumed_at = ?
            WHERE id = ?
            """,
            (utc_now().isoformat(), record["id"]),
        )
        if purpose == "email_verification":
            connection.execute(
                """
                UPDATE users
                SET email_verified = 1
                WHERE username = ? COLLATE NOCASE
                """,
                (record["username"],),
            )

    return True, "Verification completed successfully."


def set_user_password(username, new_password, database_file=DATABASE_FILE):
    """Store a new password after a separately verified reset request."""
    new_salt, new_password_hash = hash_password(new_password)
    with database_connection(database_file) as connection:
        cursor = connection.execute(
            """
            UPDATE users
            SET password_hash = ?, password_salt = ?
            WHERE username = ? COLLATE NOCASE
            """,
            (new_password_hash, new_salt, username),
        )
    if cursor.rowcount == 0:
        return False, "Account could not be found."
    return True, "Password reset successfully."


def update_user_profile(
    username,
    email,
    phone,
    database_file=DATABASE_FILE,
):
    """Update editable contact details without changing the username."""
    normalised_email = str(email).strip().lower()
    normalised_phone = str(phone).strip() or None

    try:
        with database_connection(database_file) as connection:
            existing_user = connection.execute(
                """
                SELECT email, role, email_verified
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (username,),
            ).fetchone()
            if existing_user is None:
                return False, "Profile could not be found."
            email_changed = (
                str(existing_user["email"]).lower() != normalised_email
            )
            verified_value = (
                0
                if email_changed and existing_user["role"] == "user"
                else int(existing_user["email_verified"])
            )
            cursor = connection.execute(
                """
                UPDATE users
                SET email = ?, phone = ?, email_verified = ?
                WHERE username = ? COLLATE NOCASE
                """,
                (
                    normalised_email,
                    normalised_phone,
                    verified_value,
                    username,
                ),
            )
        if cursor.rowcount == 0:
            return False, "Profile could not be found."
        return True, "Contact details updated successfully."
    except sqlite3.IntegrityError:
        return False, "That email has already been registered."


def change_user_password(
    username,
    current_password,
    new_password,
    database_file=DATABASE_FILE,
):
    """Verify the current password before securely storing a replacement."""
    with database_connection(database_file) as connection:
        row = connection.execute(
            """
            SELECT password_hash, password_salt
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        ).fetchone()

        if row is None:
            return False, "Profile could not be found."
        if not verify_password(
            current_password,
            row["password_salt"],
            row["password_hash"],
        ):
            return False, "Current password is incorrect."

        new_salt, new_password_hash = hash_password(new_password)
        connection.execute(
            """
            UPDATE users
            SET password_hash = ?, password_salt = ?
            WHERE username = ? COLLATE NOCASE
            """,
            (new_password_hash, new_salt, username),
        )

    return True, "Password updated successfully."



def resequence_detection_log_ids(database_file=DATABASE_FILE):
    """Compact detection_logs IDs to 1..N after manual/deleted rows.

    detection_logs.id is not referenced by another application table, so
    resequencing does not break reported cases or user records.
    """
    with database_connection(database_file) as connection:
        rows = connection.execute(
            "SELECT id FROM detection_logs ORDER BY id"
        ).fetchall()

        # Phase 1: move existing IDs to unique negative values to avoid
        # PRIMARY KEY collisions while compacting gaps.
        for position, row in enumerate(rows, start=1):
            connection.execute(
                "UPDATE detection_logs SET id = ? WHERE id = ?",
                (-position, int(row["id"])),
            )

        # Phase 2: assign compact positive IDs.
        for position in range(1, len(rows) + 1):
            connection.execute(
                "UPDATE detection_logs SET id = ? WHERE id = ?",
                (position, -position),
            )

        # Keep the next AUTOINCREMENT value aligned with the compacted table.
        connection.execute(
            "DELETE FROM sqlite_sequence WHERE name = 'detection_logs'"
        )
        if rows:
            connection.execute(
                "INSERT INTO sqlite_sequence(name, seq) VALUES (?, ?)",
                ("detection_logs", len(rows)),
            )


def add_detection(log_entry, database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        connection.execute(
            """
            INSERT INTO detection_logs (
                analysed_at, username, message, prediction, risk,
                category, matched_keywords, cyberbullying_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_entry["Time"],
                log_entry["Username"],
                log_entry["Message"],
                log_entry["Prediction"],
                log_entry["Risk"],
                log_entry.get("Category", "None"),
                log_entry.get("Matched Keywords", ""),
                float(log_entry["Confidence"]),
            ),
        )


def get_detections(username=None, database_file=DATABASE_FILE):
    query = """
        SELECT analysed_at AS Time,
               username AS Username,
               message AS Message,
               prediction AS Prediction,
               risk AS Risk,
               category AS Category,
               matched_keywords AS 'Matched Keywords',
               cyberbullying_probability AS Confidence
        FROM detection_logs
    """
    parameters = ()
    if username:
        query += " WHERE username = ? COLLATE NOCASE"
        parameters = (username,)
    query += " ORDER BY id"
    with database_connection(database_file) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]


def clear_detections(database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        connection.execute("DELETE FROM detection_logs")


def create_reported_case(case_data, database_file=DATABASE_FILE):
    with database_connection(database_file) as connection:
        cursor = connection.execute(
            """
            INSERT INTO reported_cases (
                case_id, reported_by, message, prediction, risk,
                category, matched_keywords, cyberbullying_probability,
                reported_at, status
            ) VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Review')
            """,
            (
                case_data["Reported By"],
                case_data["Message"],
                case_data["Prediction"],
                case_data["Risk"],
                case_data.get("Category", "None"),
                case_data.get("Matched Keywords", ""),
                float(case_data["Confidence"]),
                case_data["Date"],
            ),
        )
        case_id = f"CB-{cursor.lastrowid:04d}"
        connection.execute(
            "UPDATE reported_cases SET case_id = ? WHERE id = ?",
            (case_id, cursor.lastrowid),
        )
    return case_id


def get_reported_cases(username=None, database_file=DATABASE_FILE):
    query = """
        SELECT case_id AS 'Case ID',
               reported_by AS 'Reported By',
               message AS Message,
               prediction AS Prediction,
               risk AS Risk,
               category AS Category,
               matched_keywords AS 'Matched Keywords',
               cyberbullying_probability AS Confidence,
               reported_at AS Date,
               status AS Status
        FROM reported_cases
    """
    parameters = ()
    if username:
        query += " WHERE reported_by = ? COLLATE NOCASE"
        parameters = (username,)
    query += " ORDER BY id"
    with database_connection(database_file) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]


def update_case_status(case_id, status, database_file=DATABASE_FILE):
    allowed_statuses = {"Pending Review", "Under Review", "Resolved", "Closed"}
    if status not in allowed_statuses:
        raise ValueError("Unsupported case status.")
    with database_connection(database_file) as connection:
        connection.execute(
            "UPDATE reported_cases SET status = ? WHERE case_id = ?",
            (status, case_id),
        )


def record_generated_report(
    report_id,
    generated_for,
    filename,
    file_path,
    total_analyses,
    database_file=DATABASE_FILE,
):
    with database_connection(database_file) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO generated_reports (
                report_id, generated_for, filename, file_path,
                generated_at, total_analyses
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                generated_for,
                filename,
                str(file_path),
                utc_now().isoformat(),
                int(total_analyses),
            ),
        )


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(username, database_file=DATABASE_FILE):
    token = secrets.token_urlsafe(32)
    now = utc_now()
    expires_at = now + timedelta(minutes=SESSION_TIMEOUT_MINUTES)
    with database_connection(database_file) as connection:
        connection.execute(
            "DELETE FROM user_sessions WHERE username = ? COLLATE NOCASE",
            (username,),
        )
        connection.execute(
            """
            INSERT INTO user_sessions (
                token_hash, username, created_at, last_activity, expires_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                _token_hash(token),
                username,
                now.isoformat(),
                now.isoformat(),
                expires_at.isoformat(),
            ),
        )
    return token


def validate_session(token, database_file=DATABASE_FILE):
    if not token:
        return None, "missing"
    now = utc_now()
    token_hash = _token_hash(token)
    with database_connection(database_file) as connection:
        row = connection.execute(
            """
            SELECT s.username, s.expires_at, u.email, u.role,
                   u.email_verified
            FROM user_sessions AS s
            JOIN users AS u ON u.username = s.username
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            return None, "invalid"
        if row["role"] == "user" and not row["email_verified"]:
            connection.execute(
                "DELETE FROM user_sessions WHERE token_hash = ?",
                (token_hash,),
            )
            return None, "unverified"
        expires_at = datetime.fromisoformat(row["expires_at"])
        if expires_at <= now:
            connection.execute(
                "DELETE FROM user_sessions WHERE token_hash = ?",
                (token_hash,),
            )
            return None, "expired"
        new_expiry = now + timedelta(minutes=SESSION_TIMEOUT_MINUTES)
        connection.execute(
            """
            UPDATE user_sessions
            SET last_activity = ?, expires_at = ?
            WHERE token_hash = ?
            """,
            (now.isoformat(), new_expiry.isoformat(), token_hash),
        )
    return {
        "username": row["username"],
        "email": row["email"],
        "role": row["role"],
    }, "active"


def delete_session(token, database_file=DATABASE_FILE):
    if not token:
        return
    with database_connection(database_file) as connection:
        connection.execute(
            "DELETE FROM user_sessions WHERE token_hash = ?",
            (_token_hash(token),),
        )


def delete_user_sessions(username, database_file=DATABASE_FILE):
    """End every persistent login session for one account."""
    with database_connection(database_file) as connection:
        connection.execute(
            "DELETE FROM user_sessions WHERE username = ? COLLATE NOCASE",
            (username,),
        )
