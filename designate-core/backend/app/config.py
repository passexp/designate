"""
Configuration management for PASSEXP backend.

This module centralizes all configuration and environment variable handling
with proper validation and default values.
"""

import os
import logging
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class Config:
    """Configuration container with validation."""
    
    # Database configuration
    DATABASE_URL: str = os.getenv("DATABASE_URL")
    
    # Model storage configuration
    MODEL_STORAGE_PATH: str = os.getenv("MODEL_STORAGE_PATH", "../s3_model_storage")
    VERSION_FILE: str = os.getenv("VERSION_FILE", "../s3_model_storage/latest/version.txt")
    
    # Server configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))
    
    # Monitoring configuration
    RETRAIN_THRESHOLD: int = int(os.getenv("RETRAIN_THRESHOLD", 500))
    POLL_INTERVAL: int = int(os.getenv("POLL_INTERVAL", 300))
    
    # Logging configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration and raise errors for invalid values."""
        errors = []
        
        # Required configurations
        if not cls.DATABASE_URL:
            errors.append("DATABASE_URL environment variable is required")
        
        # Validate paths
        model_storage_path = Path(cls.MODEL_STORAGE_PATH)
        if not model_storage_path.exists():
            logger.warning(f"Model storage path does not exist: {cls.MODEL_STORAGE_PATH}")
        
        # Validate numeric values
        if cls.PORT < 1 or cls.PORT > 65535:
            errors.append(f"PORT must be between 1 and 65535, got {cls.PORT}")
        
        if cls.RETRAIN_THRESHOLD < 1:
            errors.append(f"RETRAIN_THRESHOLD must be positive, got {cls.RETRAIN_THRESHOLD}")
        
        if cls.POLL_INTERVAL < 1:
            errors.append(f"POLL_INTERVAL must be positive, got {cls.POLL_INTERVAL}")
        
        # Validate log level
        valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if cls.LOG_LEVEL not in valid_log_levels:
            errors.append(f"LOG_LEVEL must be one of {valid_log_levels}, got {cls.LOG_LEVEL}")
        
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(f"- {error}" for error in errors))
        
        logger.info("Configuration validation passed")
    
    @classmethod
    def get_latest_dir(cls) -> str:
        """Get the path to the latest model directory."""
        return os.path.join(cls.MODEL_STORAGE_PATH, "latest")
    
    @classmethod
    def log_config(cls) -> None:
        """Log current configuration (excluding sensitive values)."""
        logger.info("PASSEXP Configuration:")
        logger.info(f"  HOST: {cls.HOST}")
        logger.info(f"  PORT: {cls.PORT}")
        logger.info(f"  MODEL_STORAGE_PATH: {cls.MODEL_STORAGE_PATH}")
        logger.info(f"  RETRAIN_THRESHOLD: {cls.RETRAIN_THRESHOLD}")
        logger.info(f"  POLL_INTERVAL: {cls.POLL_INTERVAL}")
        logger.info(f"  LOG_LEVEL: {cls.LOG_LEVEL}")
        logger.info(f"  DATABASE_URL: {'*' * len(cls.DATABASE_URL) if cls.DATABASE_URL else 'NOT SET'}")


# Initialize and validate configuration on import
Config.validate()
