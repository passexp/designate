"""
Unified database interface for PASSEXP backend.

This module consolidates all database operations from the various services
into a single, consistent interface.
"""

import os
import json
import time
import psycopg2
import psycopg2.pool
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
import logging

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is required")

# Connection pool
_connection_pool = None

def _get_connection_pool():
    """Get or create connection pool with retry logic."""
    global _connection_pool
    if _connection_pool is None:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                _connection_pool = psycopg2.pool.SimpleConnectionPool(
                    1, 20,  # min and max connections
                    DATABASE_URL
                )
                logger.info("Database connection pool created")
                break
            except psycopg2.OperationalError as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    logger.warning(f"Database connection attempt {attempt + 1} failed, retrying in {wait_time}s: {e}")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to create connection pool after {max_retries} attempts: {e}")
                    raise
            except Exception as e:
                logger.error(f"Unexpected error creating connection pool: {e}")
                raise
    return _connection_pool

@contextmanager
def get_db_connection():
    """Context manager for database connections with better error handling."""
    pool = _get_connection_pool()
    conn = None
    try:
        conn = pool.getconn()
        if conn is None:
            raise RuntimeError("Failed to obtain database connection from pool")
        conn.autocommit = False
        yield conn
    except psycopg2.OperationalError as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass  # Connection might be broken
        logger.error(f"Database connection error: {e}")
        raise RuntimeError(f"Database connection failed: {e}")
    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass  # Connection might be broken
        logger.error(f"Database operation error: {e}")
        raise
    finally:
        if conn:
            try:
                pool.putconn(conn)
            except Exception as e:
                logger.warning(f"Error returning connection to pool: {e}")


# ==== FastAPI Backend Database Operations ====

def save_covariates(participant_id: str, raw_data: dict, processed_data: dict = None):
    """Save participant covariates to database."""
    if not participant_id or not participant_id.strip():
        raise ValueError("participant_id cannot be empty")
    if not isinstance(raw_data, dict):
        raise TypeError("raw_data must be a dictionary")
    
    if processed_data is None:
        processed_data = {}
    
    query = """
        INSERT INTO participants (participant_id, raw_data, processed_data)
        VALUES (%s, %s, %s)
        ON CONFLICT (participant_id) 
        DO UPDATE SET raw_data = EXCLUDED.raw_data, processed_data = EXCLUDED.processed_data
    """
    
    try:
        raw_json = json.dumps(raw_data)
        processed_json = json.dumps(processed_data)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Cannot serialize data to JSON: {e}")
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (participant_id, raw_json, processed_json))
            conn.commit()
            logger.info(f"Saved covariates for participant: {participant_id}")


def update_processed_data(participant_id: str, processed_data: dict):
    """Update the processed_data field for a participant."""
    query = "UPDATE participants SET processed_data = %s WHERE participant_id = %s"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (json.dumps(processed_data), participant_id))
            conn.commit()
            logger.debug(f"Updated processed data for participant: {participant_id}")


def get_treatment(participant_id: str) -> Optional[str]:
    """Get treatment assignment for a participant."""
    if not participant_id or not participant_id.strip():
        raise ValueError("participant_id cannot be empty")
    
    query = "SELECT treatment FROM participants WHERE participant_id = %s"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (participant_id,))
            result = cur.fetchone()
            return result[0] if result else None


def save_response(participant_id: str, response: str):
    """Save participant's final response."""
    query = """
        UPDATE participants 
        SET response = %s, response_time = timezone('UTC', now())
        WHERE participant_id = %s
    """
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (response, participant_id))
            conn.commit()
            logger.info(f"Saved response for participant: {participant_id}")


# ==== Assignment Service Database Operations ====

def update_assignment_results(participant_id: str, treatment: str, 
                            assignment_probs: dict, model_version: str):
    """Update participant with assignment results."""
    query = """
        UPDATE participants 
        SET treatment = %s,
            assignment_probs = %s,
            model_version = %s
        WHERE participant_id = %s
    """
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (treatment, json.dumps(assignment_probs), model_version, participant_id))
            conn.commit()
            logger.info(f"Updated assignment results for participant: {participant_id}")


def get_participant_for_assignment(participant_id: str) -> dict:
    """Get participant data for assignment."""
    query = """
        SELECT participant_id, processed_data 
        FROM participants 
        WHERE participant_id = %s
    """
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (participant_id,))
            result = cur.fetchone()
            
            if result:
                return {
                    "participant_id": result[0],
                    "processed_data": json.loads(result[1])
                }
            return None


# ==== Monitor Service Database Operations ====

def get_new_data_count_since(last_version_time: datetime) -> int:
    """Count new responses since the last model version."""
    query = """
        SELECT COUNT(*) as count
        FROM participants 
        WHERE response_time > %s
          AND response IS NOT NULL
    """
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (last_version_time,))
            result = cur.fetchone()
            return result[0] if result else 0


def load_last_version_time() -> datetime:
    """Get the timestamp of the most recent model version."""
    query = "SELECT MAX(version_time) as last_time FROM model_checkpoints"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            result = cur.fetchone()
            
            if result and result[0]:
                return result[0]
            else:
                # Return epoch if no versions exist
                return datetime(1970, 1, 1)


def get_latest_created_at() -> datetime:
    """Get the most recent created_at timestamp."""
    query = "SELECT MAX(created_at) as latest FROM participants"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            result = cur.fetchone()
            return result[0] if result and result[0] else datetime.now(timezone.utc)


# ==== Model Update Service Database Operations ====

def load_training_data(version_time: datetime = None, limit: int = None, order_by: str = None) -> list:
    """Load training data for model update (responses before version_time)."""
    query = """
        SELECT participant_id, raw_data, processed_data, treatment, response, created_at, response_time
        FROM participants 
        WHERE response IS NOT NULL
    """
    
    params = []
    if version_time:
        query += " AND response_time < %s"
        params.append(version_time)
    
    if order_by:
        query += f" ORDER BY {order_by}"
    else:
        query += " ORDER BY response_time"
    
    if limit:
        query += f" LIMIT {limit}"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            results = cur.fetchall()
            
            return [
                {
                    "participant_id": row[0],
                    "raw_data": row[1],
                    "processed_data": row[2],
                    "treatment": row[3],
                    "response": row[4],
                    "created_at": row[5],
                    "response_time": row[6]
                }
                for row in results
            ]


def update_model_checkpoint(version_time: datetime):
    """Record a new model checkpoint."""
    query = "INSERT INTO model_checkpoints (version_time) VALUES (%s)"
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (version_time,))
            conn.commit()
            logger.info(f"Created model checkpoint: {version_time}")


# ==== Utility Functions ====

def get_database_stats() -> dict:
    """Get database statistics for monitoring."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            stats = {}
            
            # Total participants
            cur.execute("SELECT COUNT(*) as count FROM participants")
            result = cur.fetchone()
            stats['total_participants'] = result[0]
            
            # Participants with responses
            cur.execute("SELECT COUNT(*) as count FROM participants WHERE response IS NOT NULL")
            result = cur.fetchone()
            stats['participants_with_responses'] = result[0]
            
            # Total model versions
            cur.execute("SELECT COUNT(*) as count FROM model_checkpoints")
            result = cur.fetchone()
            stats['total_model_versions'] = result[0]
            
            # Latest model version
            cur.execute("SELECT MAX(version_time) as latest FROM model_checkpoints")
            result = cur.fetchone()
            stats['latest_model_version'] = result[0].isoformat() if result[0] else None
            
            return stats


def test_database_connection() -> bool:
    """Test database connectivity."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception:
        return False
