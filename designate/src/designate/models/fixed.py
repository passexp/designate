"""
Fixed probability model.

This model assigns treatments with pre-specified fixed probabilities.
"""

import pickle
from typing import Dict, List, Any, Optional
from datetime import datetime, timezone

from .base import BaseModel, ModelMetadata


class FixedProbabilityModel(BaseModel):
    """
    A model that assigns treatments with fixed, pre-specified probabilities.
    
    This model is primarily useful for testing and debugging.
    """
    
    def __init__(self, treatments: Optional[List[str]] = None, 
                 treatment_probs: Optional[Dict[str, float]] = None):
        """
        Initialize with fixed probabilities.
        
        Args:
            treatments: List of treatment labels. Defaults to ['Control', 'Treatment1', 'Treatment2'].
            treatment_probs: Dictionary mapping treatment labels to probabilities.
                           If not provided, will use equal probabilities across treatments.
                           If provided, must include all treatments from treatments list.
        """
        super().__init__()
        
        # Set default treatments if not provided
        if treatments is None:
            treatments = ['Control', 'Treatment1', 'Treatment2']
        
        # Validate treatments list
        if not treatments or not isinstance(treatments, list):
            raise ValueError("treatments must be a non-empty list")
        
        # Validate unique treatments
        if len(treatments) != len(set(treatments)):
            raise ValueError("treatments must contain unique values")
        
        # Set treatment probabilities
        if treatment_probs is not None:
            # Validate treatment_probs matches treatments
            if set(treatment_probs.keys()) != set(treatments):
                raise ValueError(f"treatment_probs keys {set(treatment_probs.keys())} must match treatments {set(treatments)}")
            
            self.treatment_probs = treatment_probs.copy()
        else:
            # Default to equal probabilities
            prob = 1.0 / len(treatments)
            self.treatment_probs = {t: prob for t in treatments}
        
        # Validate probabilities sum to 1.0
        self.validate_probabilities(self.treatment_probs)
        
        # Update metadata
        self.metadata = ModelMetadata(
            version='initialized',
            trained_at=datetime.now(timezone.utc),
            n_training_samples=0,
            n_features=0,
            feature_names=None,
            treatment_labels=list(self.treatment_probs.keys()),
            model_type=self.__class__.__name__,
            hyperparameters={'treatment_probs': self.treatment_probs},
            additional_info={'uses_covariates': False}
        )
        
        self._is_trained = True
    
    def train(self, 
              covariates: Dict[str, List[Any]], 
              treatments: List[str],
              responses: Optional[List[Any]] = None,
              **kwargs) -> None:
        """
        No-op training for fixed probability model.
        
        The FixedProbabilityModel doesn't need training as probabilities
        are set at initialization. This method exists only to satisfy
        the BaseModel interface.
        
        Args:
            covariates: Ignored.
            treatments: Ignored.
            responses: Ignored.
            **kwargs: Ignored.
        """
        # Fixed probability model doesn't need training
        # Probabilities are already set in __init__
        pass
    
    def compute_treatment_probs(self, 
                               processed_covariates: Dict[str, Any]) -> Dict[str, float]:
        """
        Return the fixed probabilities.
        
        Args:
            processed_covariates: Ignored for this model.
        
        Returns:
            The fixed probability dictionary.
        """
        return self.treatment_probs.copy()
    
    def save(self, filepath: str) -> None:
        """Save the model to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    def load(self, filepath: str) -> None:
        """Load the model from disk."""
        with open(filepath, 'rb') as f:
            loaded_model = pickle.load(f)
        
        self.treatment_probs = loaded_model.treatment_probs
        self.metadata = loaded_model.metadata
        self._is_trained = loaded_model._is_trained