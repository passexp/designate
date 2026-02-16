"""
Double Thompson Sampling model for dueling bandits.

Implements the DTS algorithm for pairwise comparisons, balancing exploration
and exploitation through confidence bounds and Thompson sampling.
"""

import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import logging
import pickle

from .base import BaseModel

logger = logging.getLogger(__name__)


class DoubleThompsonSamplingModel(BaseModel):
    """
    Double Thompson Sampling for adaptive pairwise comparisons.
    
    Two-phase algorithm:
    1. Select first candidate using confidence bounds
    2. Select second candidate based on pairwise comparisons
    """
    
    def __init__(self, alpha: float = 0.5, n_mc: int = 1000, seed: Optional[int] = None):
        """
        Args:
            alpha: Confidence parameter for bounds calculation
            n_mc: Monte Carlo samples for probability estimation
            seed: Random seed for reproducibility
        """
        super().__init__()
        self.alpha = alpha
        self.n_mc = n_mc
        self.seed = seed
        
        # Initialize state
        self.K = 0
        self.wins = None  # [i,j] = times i beat j
        self.losses = None  # [i,j] = times i lost to j
        self.t = 0
        self.treatment_labels = []
        
        if seed is not None:
            np.random.seed(seed)
    
    def train(self, 
              covariates: Dict[str, List[Any]], 
              treatments: List[str],
              responses: Optional[List[Any]] = None,
              **kwargs) -> None:
        """Train from historical pairwise comparisons."""
        if responses is None:
            raise ValueError("DTS requires response data for training")
        
        # Initialize treatments
        self.treatment_labels = sorted(set(treatments))
        self.K = len(self.treatment_labels)
        self.wins = np.ones((self.K, self.K))  # Beta(1,1) priors
        self.losses = np.ones((self.K, self.K))
        
        # Create treatment index mapping
        idx_map = {t: i for i, t in enumerate(self.treatment_labels)}
        
        # Process pairwise comparisons
        for i in range(0, len(treatments), 2):
            if i + 1 >= len(treatments):
                break
                
            idx1 = idx_map[treatments[i]]
            idx2 = idx_map[treatments[i + 1]]
            
            # Update based on winner
            if responses[i] > responses[i + 1]:
                self._update_wins(idx1, idx2)
            elif responses[i + 1] > responses[i]:
                self._update_wins(idx2, idx1)
        
        # Update metadata
        self._update_metadata(len(treatments) // 2)
        self._is_trained = True
        
        logger.info(f"DTS trained: {self.K} treatments, {self.metadata.n_training_samples} comparisons")
    
    def compute_treatment_probs(self, processed_covariates: Dict[str, Any]) -> Dict[str, float]:
        """Compute treatment selection probabilities."""
        if not self._is_trained:
            raise ValueError("Model must be trained first")
        
        # Sample treatment pairs
        pair_counts = self._sample_pairs()
        
        # Convert to individual treatment probabilities
        probs = self._pairs_to_treatment_probs(pair_counts)
        
        # Don't add metadata to probability dictionary
        # Only return treatment probabilities
        
        return probs
    
    
    def get_pairwise_probabilities(self) -> Dict[str, float]:
        """Get current pairwise win probability estimates."""
        if not self._is_trained:
            raise ValueError("Model must be trained first")
        
        win_rates = self.wins / (self.wins + self.losses)
        
        return {
            f"{self.treatment_labels[i]}_vs_{self.treatment_labels[j]}": float(win_rates[i, j])
            for i in range(self.K)
            for j in range(self.K)
            if i != j
        }
    
    def save(self, filepath: str) -> None:
        """Save model to disk."""
        if not self._is_trained:
            raise RuntimeError("Cannot save untrained model")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"DTS model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        logger.info(f"DTS model loaded from {filepath}")
    
    # --- Private helper methods ---
    
    def _update_wins(self, winner_idx: int, loser_idx: int):
        """Update win/loss matrices."""
        self.wins[winner_idx, loser_idx] += 1
        self.losses[loser_idx, winner_idx] += 1
    
    def _update_metadata(self, n_comparisons: int):
        """Update model metadata."""
        self.metadata.n_training_samples = n_comparisons
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "DoubleThompsonSampling"
        self.metadata.trained_at = datetime.now(timezone.utc)
        self.metadata.hyperparameters = {
            'alpha': self.alpha, 'n_mc': self.n_mc, 'seed': self.seed
        }
        self.metadata.additional_info = {
            'uses_covariates': False,
            'pairwise_comparisons': True,
            'n_treatments': self.K
        }
    
    def _sample_pairs(self) -> np.ndarray:
        """Sample treatment pairs using DTS algorithm."""
        pair_counts = np.zeros((self.K, self.K))
        
        for _ in range(self.n_mc):
            arm1 = self._select_first_arm()
            arm2 = self._select_second_arm(arm1)
            
            if arm1 != arm2:
                i, j = min(arm1, arm2), max(arm1, arm2)
                pair_counts[i, j] += 1
        
        return pair_counts
    
    def _select_first_arm(self) -> int:
        """Phase 1: Select first candidate using confidence bounds."""
        # Calculate confidence bounds
        win_rates = self.wins / (self.wins + self.losses)
        n_comps = np.maximum(self.wins + self.losses, 1e-10)
        conf_width = np.sqrt(self.alpha * np.log(max(self.t, 1)) / n_comps)
        
        upper = win_rates + conf_width
        np.fill_diagonal(upper, 0)
        
        # Find candidates with highest average upper bound
        zeta = np.mean(upper > 0.5, axis=1)
        candidates = np.where(zeta == np.max(zeta))[0]
        
        # Thompson sampling among candidates
        sampled = self._sample_beta_matrix()
        win_counts = np.sum(sampled > 0.5, axis=1)[candidates]
        
        final = candidates[win_counts == np.max(win_counts)]
        return np.random.choice(final)
    
    def _select_second_arm(self, arm1: int) -> int:
        """Phase 2: Select second candidate based on first."""
        # Sample preferences for arm1 (match R implementation exactly)
        prefs = np.array([
            np.random.beta(self.wins[j, arm1], self.losses[j, arm1])
            if j != arm1 else 0
            for j in range(self.K)
        ])
        
        # Find competitive candidates (lower bound < 0.5)
        win_rates = self.wins / (self.wins + self.losses)
        n_comps = np.maximum(self.wins + self.losses, 1e-10)
        conf_width = np.sqrt(self.alpha * np.log(max(self.t, 1)) / n_comps)
        lower = win_rates - conf_width
        
        candidates = np.where((lower[:, arm1] < 0.5) & (np.arange(self.K) != arm1))[0]
        
        if len(candidates) == 0:
            candidates = np.arange(self.K)[np.arange(self.K) != arm1]
        
        # Select candidate with highest sampled preference
        if len(candidates) > 0:
            best = candidates[np.argmax(prefs[candidates])]
            return best
        
        return 0 if arm1 != 0 else 1  # Fallback
    
    def _sample_beta_matrix(self) -> np.ndarray:
        """Sample pairwise win probabilities from Beta posteriors."""
        sampled = np.zeros((self.K, self.K))
        
        for i in range(self.K):
            for j in range(i + 1, self.K):
                # Match R implementation exactly: use raw wins/losses without +1
                p = np.random.beta(self.wins[i, j], self.losses[i, j])
                sampled[i, j] = p
                sampled[j, i] = 1 - p
        
        return sampled
    
    def _pairs_to_treatment_probs(self, pair_counts: np.ndarray) -> Dict[str, float]:
        """Convert pair selection counts to treatment probabilities."""
        # Sum appearances in selected pairs
        individual = np.zeros(self.K)
        total = np.sum(pair_counts)
        
        if total > 0:
            for i in range(self.K):
                for j in range(i + 1, self.K):
                    if pair_counts[i, j] > 0:
                        prob = pair_counts[i, j] / total
                        individual[i] += prob / 2
                        individual[j] += prob / 2
        
        # Normalize
        if np.sum(individual) > 0:
            individual /= np.sum(individual)
        else:
            individual = np.ones(self.K) / self.K
        
        return {
            self.treatment_labels[i]: float(individual[i])
            for i in range(self.K)
        }