"""
Data preprocessing and scaling for PASSEXP backend.

This module handles covariate preprocessing including time-aware MinMax scaling.
"""

import json
import logging
from typing import Dict, Any, Tuple, Optional
from .database import get_db_connection
from .schema_manager import get_schema_manager

# Configure logging
logger = logging.getLogger(__name__)


class MinMaxNormalizer:
    """
    Min-max normalizer that fetches historical bounds from raw_data
    up to the current row's created_at timestamp.
    """

    def __init__(self, columns_to_normalize):
        self.columns = columns_to_normalize  # e.g., ["age", "income"]

    def get_bounds_up_to(self, created_at) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Get min/max bounds for normalization based on historical data."""
        minmax = {}
        logger.debug(f"Fetching min/max bounds up to: {created_at}")
        
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    for col in self.columns:
                        query = """
                            SELECT 
                                MIN((raw_data::json->>%s)::NUMERIC) AS min_val,
                                MAX((raw_data::json->>%s)::NUMERIC) AS max_val
                            FROM participants
                            WHERE created_at <= %s
                              AND raw_data::json->>%s IS NOT NULL
                        """
                        cur.execute(query, (col, col, created_at, col))
                        result = cur.fetchone()
                        min_val = float(result[0]) if result and result[0] is not None else None
                        max_val = float(result[1]) if result and result[1] is not None else None
                        minmax[col] = (min_val, max_val)
                        logger.debug(f"Column '{col}': min = {min_val}, max = {max_val}")
        except Exception as e:
            logger.error(f"Error fetching normalization bounds: {e}")
            raise RuntimeError(f"Failed to fetch normalization bounds: {e}")
        
        return minmax

    @staticmethod
    def _transform_one(x, min_val, max_val):
        """Transform a single value using min-max scaling."""
        if min_val is None or max_val is None:
            logger.warning(f"Missing bounds (min={min_val}, max={max_val}), returning raw value {x}")
            return x
        
        min_val = float(min_val)
        max_val = float(max_val)
        
        if (max_val - min_val) == 0:
            logger.warning(f"Zero range (min={min_val}, max={max_val}), returning raw value {x}")
            return x

        scaled = (x - min_val) / (max_val - min_val)
        logger.debug(f"Scaling {x} using min={min_val}, max={max_val} → {scaled}")
        return scaled

    def transform(self, row_dict: Dict[str, Any], minmax_dict: Dict[str, Tuple[Optional[float], Optional[float]]]) -> Dict[str, float]:
        """Transform a dictionary of values using the provided bounds."""
        logger.debug(f"Raw row dict: {row_dict}")
        logger.debug(f"Using minmax dict: {minmax_dict}")
        
        result = {}
        for k in self.columns:
            if k in row_dict:
                try:
                    raw_value = float(row_dict[k])
                    transformed_value = self._transform_one(raw_value, *minmax_dict[k])
                    result[k] = transformed_value
                except (ValueError, TypeError) as e:
                    logger.warning(f"Cannot transform column '{k}' with value '{row_dict[k]}': {e}")
                    # Keep the original value if transformation fails
                    result[k] = row_dict[k]
            else:
                logger.debug(f"Column '{k}' not found in input data")
        
        logger.debug(f"Transformed result: {result}")
        return result


# Dynamic configuration based on schema
def _get_normalizer():
    """Get normalizer with columns from schema."""
    schema_manager = get_schema_manager()
    columns_to_normalize = schema_manager.get_normalizable_fields()
    return MinMaxNormalizer(columns_to_normalize)

def _get_scaler_columns():
    """Get list of columns that should be normalized."""
    schema_manager = get_schema_manager()
    return schema_manager.get_normalizable_fields()


def preprocess(raw_covariates: Dict[str, Any], participant_id: str) -> Dict[str, float]:
    """
    Preprocess raw covariates. Currently passes through values without normalization.
    
    MinMax scaling is disabled for now and will be developed/tested in the future.
    
    Args:
        raw_covariates: Raw covariate values from participant
        participant_id: Participant identifier
        
    Returns:
        Dictionary of preprocessed covariate values
    """
    # For now, just convert to float and return (no normalization)
    processed = {}
    
    for key, value in raw_covariates.items():
        try:
            # Convert numeric values to float, keep others as-is
            if isinstance(value, (int, float)):
                processed[key] = float(value)
            elif isinstance(value, str) and value.replace('.', '').replace('-', '').isdigit():
                processed[key] = float(value)
            else:
                processed[key] = value
        except (ValueError, TypeError):
            processed[key] = value
    
    logger.debug(f"Preprocessed covariates for {participant_id}: {processed}")
    return processed


# Note: validate_covariates is now handled by schema_manager.validate_covariates()
# This function is kept for backward compatibility but delegates to schema manager

def validate_covariates(covariates: Dict[str, Any]) -> bool:
    """
    Validate covariates using schema manager.
    
    Args:
        covariates: Dictionary of covariate values
        
    Returns:
        True if valid, raises ValueError if not
    """
    schema_manager = get_schema_manager()
    try:
        schema_manager.validate_covariates(covariates)
        return True
    except ValueError as e:
        # Re-raise with same error type for backward compatibility
        raise ValueError(str(e))


def get_feature_statistics() -> Dict[str, Dict[str, Any]]:
    """
    Get statistics about features in the database.
    
    Returns:
        Dictionary with feature statistics
    """
    stats = {}
    scaler_columns = _get_scaler_columns()
    
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            for col in scaler_columns:
                query = """
                    SELECT 
                        COUNT(*) as count,
                        MIN((raw_data::json->>%s)::NUMERIC) AS min_val,
                        MAX((raw_data::json->>%s)::NUMERIC) AS max_val,
                        AVG((raw_data::json->>%s)::NUMERIC) AS avg_val,
                        STDDEV((raw_data::json->>%s)::NUMERIC) AS std_val
                    FROM participants
                    WHERE raw_data::json->>%s IS NOT NULL
                """
                
                cur.execute(query, (col, col, col, col, col))
                result = cur.fetchone()
                
                if result:
                    stats[col] = {
                        'count': result[0],
                        'min': float(result[1]) if result[1] is not None else None,
                        'max': float(result[2]) if result[2] is not None else None,
                        'mean': float(result[3]) if result[3] is not None else None,
                        'std': float(result[4]) if result[4] is not None else None
                    }
                else:
                    stats[col] = {'count': 0, 'min': None, 'max': None, 'mean': None, 'std': None}
    
    return stats
