"""
Model update service for PASSEXP backend.

This service handles model training, artifact generation, and deployment
using the new class-based model interface.
"""

import os
import sys
import shutil
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Type

# Add parent directory to path to import models
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import BaseModel, FixedProbabilityModel
from models.tree_model import TreeBasedModel
from .database import load_training_data, update_model_checkpoint

# Configure logging
logger = logging.getLogger(__name__)


class ModelUpdateService:
    """
    Service for training and deploying new models.
    
    Handles the complete model update pipeline from training data retrieval
    to model deployment with versioned artifacts.
    """
    
    def __init__(self):
        # Configuration
        self.model_storage_path = os.getenv("MODEL_STORAGE_PATH", "../s3_model_storage")
        self.latest_path = os.path.join(self.model_storage_path, "latest")
        
        # Model registry
        self.model_registry = {
            'fixed': FixedProbabilityModel,
            'tree': TreeBasedModel,
        }
        
        # Ensure storage directory exists
        os.makedirs(self.model_storage_path, exist_ok=True)
        os.makedirs(self.latest_path, exist_ok=True)
        
        logger.info(f"Initialized with storage path: {self.model_storage_path}")
    
    def get_model_class(self, model_type: str) -> Type[BaseModel]:
        """
        Get the model class based on the model type string.
        
        Args:
            model_type: String identifier for the model type.
        
        Returns:
            The model class.
        
        Raises:
            ValueError: If model type is not recognized.
        """
        if model_type not in self.model_registry:
            raise ValueError(f"Unknown model type: {model_type}. "
                            f"Available types: {list(self.model_registry.keys())}")
        
        return self.model_registry[model_type]
    
    def prepare_training_data(self, data: List[Dict]) -> tuple[Dict[str, List[Any]], List[str], List[Any]]:
        """
        Convert raw database data to the format expected by models.
        
        Args:
            data: List of participant records from the database.
        
        Returns:
            Tuple of (covariates, treatments, responses).
        """
        import json
        
        covariates = {}
        treatments = []
        responses = []
        
        for record in data:
            # Parse processed data (JSON string)
            if isinstance(record['processed_data'], str):
                processed = json.loads(record['processed_data'])
            else:
                processed = record['processed_data']
            
            # Initialize covariate lists if needed
            for key, value in processed.items():
                if key not in covariates:
                    covariates[key] = []
                covariates[key].append(value)
            
            # Add treatment and response
            treatments.append(record.get('treatment', 'unknown'))
            responses.append(record.get('response'))
        
        return covariates, treatments, responses
    
    def _train_model_internal(self, data: List[Dict], model_type: str = 'fixed', **model_kwargs) -> BaseModel:
        """
        Train a model using the specified type and data.
        
        Args:
            data: List of participant records from the database.
            model_type: Type of model to train ('fixed', 'tree', etc.).
            **model_kwargs: Additional arguments to pass to the model.
        
        Returns:
            Trained model instance.
        """
        # Generate version timestamp
        version = f"v{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        
        # Get model class
        model_class = self.get_model_class(model_type)
        
        # Initialize model
        model = model_class(**model_kwargs)
        
        # Prepare data
        covariates, treatments, responses = self.prepare_training_data(data)
        
        logger.info(f"Training {model_type} model with {len(data)} samples...")
        logger.debug(f"Covariates: {list(covariates.keys())}")
        logger.debug(f"Treatments: {set(treatments)}")
        
        # Train model
        model.train(
            covariates=covariates,
            treatments=treatments,
            responses=responses,
            version=version
        )
        
        logger.info(f"Successfully trained {model_type} model version {version}")
        
        return model
    
    def save_model_artifacts(self, model: BaseModel, version: str) -> str:
        """
        Save all model artifacts for deployment.
        
        Args:
            model: Trained model instance.
            version: Version string for the model.
            
        Returns:
            Path to the versioned model directory.
        """
        # Create versioned directory
        version_dir = os.path.join(self.model_storage_path, version)
        os.makedirs(version_dir, exist_ok=True)
        
        # Export model artifacts
        model.export_for_assignment(version_dir, version)
        
        logger.info(f"Saved model artifacts to {version_dir}")
        
        return version_dir
    
    def deploy_model(self, version_dir: str):
        """
        Deploy model by copying artifacts to the latest directory.
        
        Args:
            version_dir: Path to the versioned model directory.
        """
        # Copy all files from version directory to latest
        for item in os.listdir(version_dir):
            src = os.path.join(version_dir, item)
            dst = os.path.join(self.latest_path, item)
            
            if os.path.isfile(src):
                shutil.copy2(src, dst)
                logger.debug(f"Deployed {item} to latest/")
        
        logger.info("Model deployment completed")
    
    async def train_model(self, force: bool = False, model_type: str = 'fixed', **kwargs) -> dict:
        """
        Complete model training and deployment pipeline.
        
        Args:
            force: Whether to force training even with little data.
            model_type: Type of model to train.
            **kwargs: Additional model parameters.
            
        Returns:
            Dictionary with training results and metadata.
        """
        try:
            # Generate version timestamp
            version_time = datetime.now(timezone.utc)
            version = f"v{version_time.strftime('%Y%m%dT%H%M%S')}"
            
            logger.info("Starting model update pipeline...")
            logger.info(f"Version: {version}")
            logger.info(f"Model type: {model_type}")
            logger.info(f"Force: {force}")
            
            # Load training data
            training_data = load_training_data(version_time)
            
            if not training_data and not force:
                return {
                    "status": "skipped",
                    "reason": "No training data available",
                    "version": version,
                    "data_count": 0
                }
            
            if len(training_data) < 10 and not force:
                return {
                    "status": "skipped", 
                    "reason": f"Insufficient training data ({len(training_data)} samples)",
                    "version": version,
                    "data_count": len(training_data)
                }
            
            logger.info(f"Training data loaded: {len(training_data)} samples")
            
            # Train model
            model = self._train_model_internal(training_data, model_type, **kwargs)
            
            # Save artifacts
            version_dir = self.save_model_artifacts(model, version)
            
            # Deploy to latest
            self.deploy_model(version_dir)
            
            # Update database checkpoint
            update_model_checkpoint(version_time)
            
            # Prepare result
            result = {
                "status": "completed",
                "version": version,
                "version_time": version_time.isoformat(),
                "model_type": model_type,
                "data_count": len(training_data),
                "model_metadata": {
                    "n_training_samples": model.metadata.n_training_samples,
                    "n_features": model.metadata.n_features,
                    "feature_names": model.metadata.feature_names,
                    "treatment_labels": model.metadata.treatment_labels,
                    "uses_covariates": model.metadata.additional_info.get('uses_covariates', True) if model.metadata.additional_info else True
                },
                "artifact_path": version_dir,
                "deployed_to": self.latest_path
            }
            
            logger.info("Training pipeline completed successfully")
            logger.info(f"Result: {result['status']} - {result['data_count']} samples")
            
            return result
            
        except Exception as e:
            error_msg = f"Model training failed: {e}"
            logger.error(f"Error: {error_msg}")
            
            return {
                "status": "failed",
                "error": error_msg,
                "version": version if 'version' in locals() else "unknown",
                "data_count": len(training_data) if 'training_data' in locals() else 0
            }
    
    def list_model_versions(self) -> List[dict]:
        """
        List all available model versions.
        
        Returns:
            List of dictionaries with version information.
        """
        versions = []
        
        try:
            for item in os.listdir(self.model_storage_path):
                item_path = os.path.join(self.model_storage_path, item)
                
                if os.path.isdir(item_path) and item.startswith('v') and item != 'latest':
                    # Check if it has required files
                    has_version_file = os.path.exists(os.path.join(item_path, 'version.txt'))
                    has_model_file = os.path.exists(os.path.join(item_path, 'model.pkl'))
                    
                    version_info = {
                        'version': item,
                        'path': item_path,
                        'has_version_file': has_version_file,
                        'has_model_file': has_model_file,
                        'is_complete': has_version_file and has_model_file,
                        'created': datetime.fromtimestamp(os.path.getctime(item_path)).isoformat()
                    }
                    
                    # Try to read metadata
                    metadata_path = os.path.join(item_path, 'metadata.json')
                    if os.path.exists(metadata_path):
                        try:
                            import json
                            with open(metadata_path, 'r') as f:
                                metadata = json.load(f)
                                version_info['metadata'] = metadata
                        except Exception:
                            pass
                    
                    versions.append(version_info)
            
            # Sort by version (newest first)
            versions.sort(key=lambda x: x['version'], reverse=True)
            
        except Exception as e:
            logger.error(f"Error listing versions: {e}")
        
        return versions
    
    def rollback_to_version(self, target_version: str) -> dict:
        """
        Rollback to a specific model version.
        
        Args:
            target_version: Version to rollback to (e.g., 'v20250823T120000')
            
        Returns:
            Dictionary with rollback result.
        """
        try:
            version_dir = os.path.join(self.model_storage_path, target_version)
            
            if not os.path.exists(version_dir):
                return {
                    "status": "failed",
                    "error": f"Version {target_version} not found",
                    "available_versions": [v['version'] for v in self.list_model_versions()]
                }
            
            # Deploy the target version
            self.deploy_model(version_dir)
            
            logger.info(f"Successfully rolled back to version {target_version}")
            
            return {
                "status": "completed",
                "action": "rollback",
                "target_version": target_version,
                "deployed_to": self.latest_path
            }
            
        except Exception as e:
            return {
                "status": "failed",
                "error": f"Rollback failed: {e}",
                "target_version": target_version
            }
    
    def get_service_status(self) -> dict:
        """Get the current status of the model update service."""
        try:
            versions = self.list_model_versions()
            latest_version = versions[0] if versions else None
            
            # Check latest deployment
            latest_status = {
                "path": self.latest_path,
                "exists": os.path.exists(self.latest_path),
                "has_model": False,
                "has_version": False
            }
            
            if latest_status["exists"]:
                latest_status["has_model"] = os.path.exists(os.path.join(self.latest_path, 'model.pkl'))
                latest_status["has_version"] = os.path.exists(os.path.join(self.latest_path, 'version.txt'))
                
                if latest_status["has_version"]:
                    try:
                        with open(os.path.join(self.latest_path, 'version.txt'), 'r') as f:
                            latest_status["current_version"] = f.read().strip()
                    except Exception:
                        latest_status["current_version"] = "unknown"
            
            return {
                "service": "model_update",
                "storage_path": self.model_storage_path,
                "available_models": list(self.model_registry.keys()),
                "total_versions": len(versions),
                "latest_version": latest_version['version'] if latest_version else None,
                "latest_deployment": latest_status,
                "versions": versions[:5]  # Show only 5 most recent
            }
            
        except Exception as e:
            return {
                "service": "model_update", 
                "error": f"Failed to get status: {e}"
            }
    
    async def batch_update_model(self, batch_size: int = None, incremental: bool = True, 
                                model_type: str = None) -> Dict[str, Any]:
        """
        Perform incremental batch update on existing model.
        
        Args:
            batch_size: Number of new samples to process (if None, processes all available)
            incremental: Whether to do incremental update (True) or full retrain (False)  
            model_type: Type of model (if None, uses current model type)
            
        Returns:
            Dictionary with update results
        """
        try:
            logger.info(f"Starting batch update: batch_size={batch_size}, incremental={incremental}")
            
            # Check if we have a current model for incremental updates
            current_model_path = os.path.join(self.latest_path, "model.pkl")
            
            if incremental and not os.path.exists(current_model_path):
                logger.warning("No existing model found for incremental update, performing full training")
                incremental = False
            
            # Load training data
            if batch_size:
                # Get only recent data for batch update
                data = load_training_data(limit=batch_size, order_by="created_at DESC")
                logger.info(f"Loaded {len(data)} recent samples for batch update")
            else:
                # Load all available data
                data = load_training_data()
                logger.info(f"Loaded {len(data)} total samples")
            
            if not data:
                return {
                    "status": "skipped",
                    "reason": "No training data available",
                    "processed_samples": 0
                }
            
            if incremental:
                # Load existing model and update incrementally
                result = await self._incremental_update(data, current_model_path)
            else:
                # Full retraining
                model_type = model_type or 'fixed'
                result = await self.train_model(model_type=model_type, force=True)
            
            result["processed_samples"] = len(data)
            return result
            
        except Exception as e:
            logger.error(f"Batch update failed: {e}")
            return {
                "status": "failed",
                "error": str(e),
                "processed_samples": 0
            }
    
    async def _incremental_update(self, new_data: List[Dict], model_path: str) -> Dict[str, Any]:
        """
        Perform incremental update on existing model.
        
        Args:
            new_data: New training data
            model_path: Path to existing model
            
        Returns:
            Update results
        """
        import pickle
        
        try:
            # Load existing model
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            logger.info(f"Loaded existing {model.metadata.model_type} model for incremental update")
            
            # Check if model supports incremental updates
            if not hasattr(model, 'incremental_update') and hasattr(model, 'train'):
                logger.warning("Model doesn't support incremental updates, performing batch retrain")
                
                # Prepare new data
                covariates, treatments, responses = self.prepare_training_data(new_data)
                
                # For models like DTS, we can update wins/losses matrices directly
                if hasattr(model, 'wins') and hasattr(model, 'losses'):
                    self._update_dueling_bandit_model(model, treatments, responses)
                else:
                    # Full retrain for other model types
                    model.train(
                        covariates=covariates,
                        treatments=treatments, 
                        responses=responses,
                        version=model.metadata.version
                    )
                
                logger.info("Incremental batch update completed")
            elif hasattr(model, 'incremental_update'):
                # Use model's built-in incremental update method
                covariates, treatments, responses = self.prepare_training_data(new_data)
                model.incremental_update(covariates, treatments, responses)
                logger.info("Incremental update using model's built-in method")
            else:
                raise ValueError("Model doesn't support incremental updates")
            
            # Generate new version timestamp
            version = f"batch_v{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
            model.metadata.version = version
            model.metadata.trained_at = datetime.now(timezone.utc)
            
            # Save updated model
            version_path = os.path.join(self.model_storage_path, version)
            version_dir = self.save_model_artifacts(model, version)
            self.deploy_model(version_dir)
            
            # Update database checkpoint
            update_model_checkpoint(model.metadata.trained_at)
            
            return {
                "status": "completed",
                "version": version,
                "model_type": model.metadata.model_type,
                "update_type": "incremental"
            }
            
        except Exception as e:
            logger.error(f"Incremental update failed: {e}")
            raise
    
    def _update_dueling_bandit_model(self, model, treatments: List[str], responses: List[Any]):
        """Update dueling bandit model (like DTS) with new comparison data."""
        if not hasattr(model, 'wins') or not hasattr(model, 'losses'):
            raise ValueError("Model doesn't have wins/losses matrices")
        
        # Create treatment index mapping
        treatment_labels = getattr(model, 'treatment_labels', sorted(set(treatments)))
        idx_map = {t: i for i, t in enumerate(treatment_labels)}
        
        # Process pairwise comparisons
        for i in range(0, len(treatments), 2):
            if i + 1 >= len(treatments):
                break
                
            t1, t2 = treatments[i], treatments[i + 1]
            r1, r2 = responses[i], responses[i + 1]
            
            if t1 in idx_map and t2 in idx_map:
                idx1, idx2 = idx_map[t1], idx_map[t2]
                
                # Update wins/losses based on responses
                if r1 > r2:  # t1 beats t2
                    model.wins[idx1, idx2] += 1
                    model.losses[idx2, idx1] += 1
                elif r2 > r1:  # t2 beats t1
                    model.wins[idx2, idx1] += 1
                    model.losses[idx1, idx2] += 1
                # If r1 == r2, it's a tie - no updates
        
        logger.info(f"Updated dueling bandit model with {len(treatments)//2} new comparisons")
