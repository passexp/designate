"""
Base model interface for PASSEXP treatment assignment models.

This module defines the abstract base class that all treatment assignment
models must implement, ensuring a consistent interface for model training,
inference, and serialization.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from datetime import datetime, timezone
import pickle
import json
import os
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a trained model."""
    version: str
    trained_at: datetime
    n_training_samples: int
    n_features: Optional[int] = None
    feature_names: Optional[List[str]] = None
    treatment_labels: Optional[List[str]] = None
    model_type: Optional[str] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    training_metrics: Optional[Dict[str, float]] = None
    additional_info: Optional[Dict[str, Any]] = None


class BaseModel(ABC):
    """
    Abstract base class for all treatment assignment models.
    
    All models must implement this interface to ensure compatibility
    with the PASSEXP inference and training infrastructure.
    """
    
    def __init__(self):
        """Initialize the model with default metadata."""
        self.metadata = ModelMetadata(
            version="unversioned",
            trained_at=datetime.now(timezone.utc),
            n_training_samples=0,
            model_type=self.__class__.__name__
        )
        self._is_trained = False
    
    @abstractmethod
    def train(self, 
              covariates: Dict[str, List[Any]], 
              treatments: List[str],
              responses: Optional[List[Any]] = None,
              **kwargs) -> None:
        """
        Train the model on historical data.
        
        Args:
            covariates: Dictionary mapping feature names to lists of values.
                       Each list should have the same length as treatments.
                       For models that don't use covariates, this can be ignored.
            treatments: List of assigned treatments for each participant.
            responses: Optional list of participant responses for each participant.
                      Some models may use this for response-aware training.
            **kwargs: Additional model-specific training parameters.
        
        Raises:
            ValueError: If input data is invalid or inconsistent.
        """
        pass
    
    @abstractmethod
    def compute_treatment_probs(self, 
                               processed_covariates: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute treatment assignment probabilities for a single participant.
        
        Args:
            processed_covariates: Dictionary of preprocessed covariate values
                                 for a single participant. Models that don't
                                 use covariates can ignore this parameter.
        
        Returns:
            Dictionary mapping treatment labels to assignment probabilities.
            Probabilities should sum to 1.0.
        
        Raises:
            ValueError: If the model hasn't been trained yet.
            ValueError: If the covariates are invalid or missing required features.
        """
        pass
    
    @abstractmethod
    def save(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path where the model should be saved.
                     Can be a .pkl file or model-specific format.
        
        Raises:
            IOError: If the file cannot be written.
            RuntimeError: If the model hasn't been trained yet.
        """
        pass
    
    @abstractmethod
    def load(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model file.
        
        Raises:
            IOError: If the file cannot be read.
            ValueError: If the file format is invalid or corrupted.
        """
        pass
    
    def get_metadata(self) -> ModelMetadata:
        """Return the model's metadata."""
        return self.metadata
    
    def is_trained(self) -> bool:
        """Check if the model has been trained."""
        return self._is_trained
    
    def validate_probabilities(self, probs: Dict[str, float]) -> bool:
        """
        Validate that probabilities sum to 1 and are non-negative.
        
        Args:
            probs: Dictionary of treatment probabilities.
        
        Returns:
            True if probabilities are valid.
        
        Raises:
            ValueError: If probabilities are invalid.
        """
        total = sum(probs.values())
        if not (0.99 <= total <= 1.01):  # Allow small numerical errors
            raise ValueError(f"Probabilities sum to {total}, not 1.0")
        
        for treatment, prob in probs.items():
            if not (0 <= prob <= 1):
                raise ValueError(f"Invalid probability {prob} for treatment {treatment}")
        
        return True
    
    def export_for_assignment(self, output_dir: str, version: str) -> None:
        """
        Export the model in a format suitable for the assignment service.
        
        This method generates the necessary files for hot-swap deployment,
        including the model file, version info, and requirements.
        
        Args:
            output_dir: Directory where assignment files should be written.
            version: Version string for this model (e.g., "v20250717T063830").
        """
        if not self._is_trained:
            raise RuntimeError("Cannot export untrained model")
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Exporting model to {output_dir}")
        
        try:
            # Save the pickled model
            model_path = os.path.join(output_dir, "model.pkl")
            self.save(model_path)
            logger.debug(f"Saved model to {model_path}")
            
            # Write version file
            version_path = os.path.join(output_dir, "version.txt")
            with open(version_path, "w") as f:
                f.write(version)
            logger.debug(f"Saved version file: {version}")
            
            # Write metadata as JSON
            metadata_path = os.path.join(output_dir, "metadata.json")
            metadata_dict = {
                'version': self.metadata.version,
                'trained_at': self.metadata.trained_at.isoformat(),
                'n_training_samples': self.metadata.n_training_samples,
                'n_features': self.metadata.n_features,
                'feature_names': self.metadata.feature_names,
                'treatment_labels': self.metadata.treatment_labels,
                'model_type': self.metadata.model_type,
                'hyperparameters': self.metadata.hyperparameters,
                'training_metrics': self.metadata.training_metrics,
            }
            with open(metadata_path, "w") as f:
                json.dump(metadata_dict, f, indent=2)
            logger.debug(f"Saved metadata to {metadata_path}")
        
        except Exception as e:
            logger.error(f"Error exporting model: {e}")
            raise RuntimeError(f"Failed to export model: {e}")
        
        # Write requirements file (can be extended by subclasses)
        requirements_path = os.path.join(output_dir, "requirements-model.txt")
        with open(requirements_path, "w") as f:
            f.write("# Model-specific requirements\n")
            f.write("# Add any additional packages needed for this model\n")
        
        logger.info(f"Model exported successfully to {output_dir}")