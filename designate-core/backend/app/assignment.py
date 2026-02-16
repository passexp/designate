"""
Treatment assignment service for PASSEXP backend.

This module provides model-based treatment assignment capabilities with hot-swapping support,
with class-based model interface.
"""

import os
import sys
import pickle
import asyncio
import threading
import logging
import random
from typing import Optional, Dict, Any
from dataclasses import dataclass
from pathlib import Path

# Add parent directory to path to import models
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import BaseModel
from .config import Config
from .database import update_assignment_results, get_participant_for_assignment
from .schema_manager import get_schema_manager

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class ModelSlot:
    """Container for a loaded model with metadata."""
    model: Optional[BaseModel]
    version: str
    status: str  # "ready", "loading", "invalid", "empty"


class AssignmentService:
    """
    Treatment assignment service with hot-swap capability.
    
    Handles class-based models with automatic model reloading and 
    background assignment processing.
    """
    
    def __init__(self):
        # Configuration from centralized config
        self.model_dir = Config.MODEL_STORAGE_PATH
        self.version_file = Config.VERSION_FILE
        self.latest_dir = Config.get_latest_dir()
        
        # Model slots for hot-swapping
        self.active_slot = ModelSlot(None, "", "empty")
        self.standby_slot = ModelSlot(None, "", "empty")
        
        # Threading and async support
        self.lock = threading.Lock()
        # Model management
        self.is_running = False
        self.background_tasks = set()
        
        # Assignment request queue
        self.assignment_queue = asyncio.Queue()
    
    def _generate_test_covariates(self) -> Dict[str, Any]:
        """
        Generate test covariates based on the current schema.
        
        Returns:
            Dictionary of test covariate values
        """
        schema_manager = get_schema_manager()
        test_data = {}
        
        for field_name, field in schema_manager.fields.items():
            if field.type == 'numeric':
                # Use midpoint of validation range or reasonable default
                if 'min' in field.validation and 'max' in field.validation:
                    min_val = field.validation['min']
                    max_val = field.validation['max']
                    test_data[field_name] = (min_val + max_val) / 2
                elif field_name == 'age':
                    test_data[field_name] = 25  # Reasonable age for testing
                elif field_name == 'income':
                    test_data[field_name] = 50000  # Reasonable income for testing
                else:
                    test_data[field_name] = 0.5  # Generic numeric value
            
            elif field.type == 'integer':
                # Use midpoint of validation range or reasonable default
                if 'min' in field.validation and 'max' in field.validation:
                    min_val = field.validation['min']
                    max_val = field.validation['max']
                    test_data[field_name] = int((min_val + max_val) / 2)
                else:
                    test_data[field_name] = 1
            
            elif field.type == 'categorical':
                # Use first allowed value if available
                if 'allowed_values' in field.validation:
                    allowed = field.validation['allowed_values']
                    test_data[field_name] = allowed[0] if allowed else "test_value"
                else:
                    test_data[field_name] = "test_category"
            
            elif field.type == 'boolean':
                test_data[field_name] = True
            
            else:  # string or other
                test_data[field_name] = "test_string"
        
        # Include at least one field if schema is empty
        if not test_data:
            test_data = {"test_field": 0.5}
        
        logger.debug(f"Generated test covariates: {test_data}")
        return test_data
    
    async def start(self):
        """Start the assignment service."""
        logger.info("Starting assignment service...")
        
        # Load initial model
        self._load_initial_model()
        
        # Start background processing
        self.is_running = True
        asyncio.create_task(self._background_processor())
        asyncio.create_task(self._model_check_loop())
        
        logger.info(f"Service started with model version: {self.active_slot.version}")
    
    async def stop(self):
        """Stop the assignment service."""
        logger.info("Stopping assignment service...")
        self.is_running = False
        
        # Wait for background tasks to complete
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        logger.info("Assignment service stopped")
    
    def _read_version_file(self) -> str:
        """Read the current version from the version file."""
        try:
            with open(self.version_file, "r") as f:
                return f.read().strip()
        except FileNotFoundError:
            logger.warning(f"Version file not found: {self.version_file}")
            return "unknown"
    
    def _load_model_file(self) -> BaseModel:
        """Load a model from a pickle file."""
        model_pkl_path = os.path.join(self.latest_dir, "model.pkl")
        
        if not os.path.exists(model_pkl_path):
            raise FileNotFoundError(f"No model.pkl found in {model_pkl_path}")
            
        with open(model_pkl_path, "rb") as f:
            model = pickle.load(f)
        
        if not isinstance(model, BaseModel):
            raise TypeError(f"Loaded model is not a BaseModel instance: {type(model)}")
        
        return model
    
    def _validate_model(self, model: BaseModel) -> None:
        """
        Validate that the loaded model works correctly.
        
        Args:
            model: The model to validate
            
        Raises:
            ValueError: If model validation fails
        """
        try:
            # Check that model is trained
            if not model.is_trained():
                raise ValueError("Model is not trained")
            
            # Test model with schema-based dummy data
            test_covariates = self._generate_test_covariates()
            
            # Call compute_treatment_probs to ensure it works
            probs = model.compute_treatment_probs(test_covariates)
            
            # Validate the response
            if not isinstance(probs, dict):
                raise ValueError("Model must return a dictionary from compute_treatment_probs")
            
            # Check for valid probability values
            treatment_probs = {k: v for k, v in probs.items() 
                             if k not in ['model_version', 'trained_on']}
            
            if not treatment_probs:
                raise ValueError("Model must return at least one treatment probability")
            
            # Validate probabilities
            for treatment, prob in treatment_probs.items():
                if not isinstance(prob, (int, float)):
                    raise ValueError(f"Treatment probability for '{treatment}' must be numeric, got {type(prob)}")
                if not (0 <= prob <= 1):
                    raise ValueError(f"Treatment probability for '{treatment}' must be between 0 and 1, got {prob}")
            
            # Check if probabilities sum to approximately 1 (allow some numerical error)
            total_prob = sum(treatment_probs.values())
            if not (0.95 <= total_prob <= 1.05):
                logger.warning(f"Treatment probabilities sum to {total_prob:.3f}, expected ~1.0")
            
            # Check metadata
            if not hasattr(model, 'metadata'):
                raise ValueError("Model must have metadata attribute")
            
            logger.info(f"Model validation passed: {len(treatment_probs)} treatments, " +
                       f"probabilities sum to {total_prob:.3f}")
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            raise ValueError(f"Model validation failed: {e}")
    
    
    def _load_initial_model(self) -> None:
        """Load the initial model on startup."""
        version = self._read_version_file()
        
        try:
            model = self._load_model_file()
            
            # Validate model before accepting it
            self._validate_model(model)
            
            self.active_slot = ModelSlot(
                model=model,
                version=version,
                status="ready"
            )
            logger.info(f"Loaded and validated model {model.metadata.model_type} version {version}")
                
        except Exception as e:
            logger.error(f"Error loading initial model: {e}")
            self.active_slot = ModelSlot(None, version, "invalid")
    
    def _check_and_reload(self) -> bool:
        """
        Check for model updates and reload if necessary.
        
        Returns:
            True if a new model was loaded.
        """
        new_version = self._read_version_file()
        
        with self.lock:
            if new_version != self.active_slot.version:
                logger.info(f"Detected new model version: {new_version}")
                
                try:
                    # Load new model into standby slot
                    model = self._load_model_file()
                    
                    # Validate model before accepting it
                    self._validate_model(model)
                    
                    self.standby_slot = ModelSlot(
                        model=model,
                        version=new_version,
                        status="ready"
                    )
                    
                    # Atomic swap
                    self.active_slot, self.standby_slot = self.standby_slot, ModelSlot(None, "", "empty")
                    
                    logger.info(f"Successfully swapped to validated model version {new_version}")
                    return True
                    
                except Exception as e:
                    logger.error(f"Error loading new model version {new_version}: {e}")
                    self.standby_slot = ModelSlot(None, new_version, "invalid")
                    return False
        
        return False
    
    async def _model_check_loop(self):
        """Background task to check for model updates."""
        while self.is_running:
            try:
                self._check_and_reload()
                await asyncio.sleep(30)  # Check every 30 seconds
            except Exception as e:
                logger.error(f"Error in model check loop: {e}")
                await asyncio.sleep(60)  # Wait longer if there's an error
    
    async def _background_processor(self):
        """Process assignment requests in the background."""
        while self.is_running:
            try:
                # Wait for assignment request
                participant_id, covariates = await asyncio.wait_for(
                    self.assignment_queue.get(), timeout=1.0
                )
                
                # Process the assignment
                await self._process_assignment(participant_id, covariates)
                
            except asyncio.TimeoutError:
                continue  # No request in queue, continue loop
            except Exception as e:
                logger.error(f"Error in background processor: {e}")
                await asyncio.sleep(1)
    
    async def _process_assignment(self, participant_id: str, covariates: dict):
        """Process a single assignment request."""
        try:
            logger.debug(f"Processing assignment for {participant_id}")
            
            # Compute treatment probabilities
            with self.lock:
                if self.active_slot.status != "ready":
                    raise RuntimeError(f"Model not ready: {self.active_slot.status}")
                
                if not self.active_slot.model:
                    raise RuntimeError("No model available for assignment")
                
                probs = self.active_slot.model.compute_treatment_probs(covariates)
            
            # Sample treatment probabilistically
            treatment_items = [(k, v) for k, v in probs.items() 
                             if k not in ['model_version', 'trained_on']]
            if not treatment_items:
                raise ValueError("No treatment probabilities found")
            
            treatments, probabilities = zip(*treatment_items)
            treatment = random.choices(treatments, weights=probabilities, k=1)[0]
            
            # Update database with results
            update_assignment_results(
                participant_id=participant_id,
                treatment=treatment,
                assignment_probs=probs,
                model_version=self.active_slot.version
            )
            
            logger.info(f"Completed assignment for {participant_id}: {treatment}")
            
        except Exception as e:
            logger.error(f"Error processing assignment for {participant_id}: {e}")
    
    async def request_assignment(self, participant_id: str, covariates: dict):
        """Request assignment for a participant (async)."""
        try:
            await self.assignment_queue.put((participant_id, covariates))
            logger.debug(f"Queued assignment request for {participant_id}")
        except Exception as e:
            logger.error(f"Error queuing assignment for {participant_id}: {e}")
    
    async def compute_treatment(self, participant_id: str, covariates: dict) -> dict:
        """Compute treatment synchronously (for direct API calls)."""
        with self.lock:
            if self.active_slot.status != "ready":
                raise RuntimeError(f"Model not ready: {self.active_slot.status}")
            
            if not self.active_slot.model:
                raise RuntimeError("No model available for assignment")
            
            probs = self.active_slot.model.compute_treatment_probs(covariates)
        
        # Sample treatment probabilistically
        treatment_items = [(k, v) for k, v in probs.items() 
                         if k not in ['model_version', 'trained_on']]
        if not treatment_items:
            raise ValueError("No treatment probabilities found")
        
        treatments, probabilities = zip(*treatment_items)
        treatment = random.choices(treatments, weights=probabilities, k=1)[0]
        
        return {
            'treatment': treatment,
            'probabilities': probs,
            'model_version': self.active_slot.version,
            'participant_id': participant_id
        }
    
    def get_model_info(self) -> dict:
        """Get information about the currently loaded model."""
        with self.lock:
            info = {
                'version': self.active_slot.version,
                'status': self.active_slot.status,
                'queue_size': self.assignment_queue.qsize() if hasattr(self, 'assignment_queue') else 0
            }
            
            if self.active_slot.model:
                metadata = self.active_slot.model.metadata
                info.update({
                    'model_type': metadata.model_type,
                    'trained_at': metadata.trained_at.isoformat(),
                    'n_training_samples': metadata.n_training_samples,
                    'n_features': metadata.n_features,
                    'uses_covariates': metadata.additional_info.get('uses_covariates', True) if metadata.additional_info else True
                })
            
            return info
