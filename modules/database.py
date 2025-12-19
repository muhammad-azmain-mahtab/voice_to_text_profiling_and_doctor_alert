import psycopg2
from psycopg2 import pool
import datetime
import threading
from config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD

class DatabaseManager:
    _connection_pool = None
    _pool_lock = threading.Lock()
    
    def __init__(self):
        self._init_pool()
        self.create_table()
    
    @classmethod
    def _init_pool(cls):
        """Initialize connection pool (thread-safe singleton)"""
        if cls._connection_pool is None:
            with cls._pool_lock:
                if cls._connection_pool is None:
                    try:
                        cls._connection_pool = psycopg2.pool.ThreadedConnectionPool(
                            minconn=1,
                            maxconn=10,
                            host=DB_HOST,
                            port=DB_PORT,
                            database=DB_NAME,
                            user=DB_USER,
                            password=DB_PASSWORD
                        )
                        print("[DB] PostgreSQL connection pool initialized.")
                    except psycopg2.Error as e:
                        print(f"[DB ERROR] Failed to connect to PostgreSQL: {e}")
                        print("[DB ERROR] Make sure PostgreSQL is running and credentials are correct.")
                        raise
    
    def _get_connection(self):
        """Get connection from pool"""
        return self._connection_pool.getconn()
    
    def _release_connection(self, conn):
        """Return connection to pool"""
        self._connection_pool.putconn(conn)

    def create_table(self):
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS logs (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP NOT NULL,
                    transcript TEXT NOT NULL,
                    risk_level VARCHAR(10) NOT NULL,
                    alert_sent BOOLEAN DEFAULT FALSE
                )
            ''')
            # Create index for faster queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp ON logs(timestamp DESC)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_risk_level ON logs(risk_level)
            ''')
            
            # Create task_states table for state management
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS task_states (
                    file_name VARCHAR(255) PRIMARY KEY,
                    status VARCHAR(20) NOT NULL,
                    started_at TIMESTAMP NOT NULL,
                    completed_at TIMESTAMP,
                    error_message TEXT,
                    process_id INTEGER
                )
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_status ON task_states(status)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_started_at ON task_states(started_at DESC)
            ''')
            
            conn.commit()
            cursor.close()
        except psycopg2.Error as e:
            print(f"[DB ERROR] Table creation failed: {e}")
            conn.rollback()
        finally:
            self._release_connection(conn)

    def log_event(self, transcript, risk, alert_sent=False):
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO logs (timestamp, transcript, risk_level, alert_sent) VALUES (%s, %s, %s, %s)",
                (datetime.datetime.now(), transcript, risk, alert_sent)
            )
            conn.commit()
            cursor.close()
        except psycopg2.Error as e:
            print(f"[DB ERROR] Logging failed: {e}")
            conn.rollback()
        finally:
            self._release_connection(conn)
    
    # ============ Task State Management ============
    
    def start_task(self, file_name, process_id=None):
        """Mark task as started"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """INSERT INTO task_states (file_name, status, started_at, process_id)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (file_name) 
                   DO UPDATE SET status = %s, started_at = %s, process_id = %s, 
                                 completed_at = NULL, error_message = NULL""",
                (file_name, 'processing', datetime.datetime.now(), process_id,
                 'processing', datetime.datetime.now(), process_id)
            )
            conn.commit()
            cursor.close()
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to start task {file_name}: {e}")
            conn.rollback()
        finally:
            self._release_connection(conn)
    
    def complete_task(self, file_name):
        """Mark task as completed"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """UPDATE task_states 
                   SET status = %s, completed_at = %s
                   WHERE file_name = %s""",
                ('completed', datetime.datetime.now(), file_name)
            )
            conn.commit()
            cursor.close()
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to complete task {file_name}: {e}")
            conn.rollback()
        finally:
            self._release_connection(conn)
    
    def fail_task(self, file_name, error_message):
        """Mark task as failed"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """UPDATE task_states 
                   SET status = %s, completed_at = %s, error_message = %s
                   WHERE file_name = %s""",
                ('failed', datetime.datetime.now(), str(error_message), file_name)
            )
            conn.commit()
            cursor.close()
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to update task failure {file_name}: {e}")
            conn.rollback()
        finally:
            self._release_connection(conn)
    
    def get_task_status(self, file_name):
        """Get status of a specific task"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """SELECT status, started_at, completed_at, error_message, process_id
                   FROM task_states WHERE file_name = %s""",
                (file_name,)
            )
            result = cursor.fetchone()
            cursor.close()
            if result:
                return {
                    'status': result[0],
                    'started_at': result[1],
                    'completed_at': result[2],
                    'error_message': result[3],
                    'process_id': result[4]
                }
            return None
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to get task status {file_name}: {e}")
            return None
        finally:
            self._release_connection(conn)
    
    def get_all_tasks_summary(self):
        """Get summary of all tasks"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """SELECT status, COUNT(*) 
                   FROM task_states 
                   GROUP BY status"""
            )
            results = cursor.fetchall()
            cursor.close()
            
            summary = {'processing': 0, 'completed': 0, 'failed': 0}
            for status, count in results:
                summary[status] = count
            return summary
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to get task summary: {e}")
            return {'processing': 0, 'completed': 0, 'failed': 0}
        finally:
            self._release_connection(conn)
    
    def get_failed_tasks(self):
        """Get list of failed tasks with error messages"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """SELECT file_name, started_at, completed_at, error_message
                   FROM task_states 
                   WHERE status = 'failed'
                   ORDER BY completed_at DESC"""
            )
            results = cursor.fetchall()
            cursor.close()
            
            return [{
                'file_name': row[0],
                'started_at': row[1],
                'completed_at': row[2],
                'error_message': row[3]
            } for row in results]
        except psycopg2.Error as e:
            print(f"[DB ERROR] Failed to get failed tasks: {e}")
            return []
        finally:
            self._release_connection(conn)