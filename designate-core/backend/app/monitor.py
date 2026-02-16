"""
Monitoring service for PASSEXP backend.

This service monitors the database for new responses and triggers
model retraining when thresholds are reached.
"""

import os
import asyncio
import httpx
import logging
from datetime import datetime, timezone
from typing import Optional

from .database import get_new_data_count_since, load_last_version_time, get_latest_created_at

# Configure logging
logger = logging.getLogger(__name__)


class MonitorService:
    """
    Service that monitors for new participant responses and triggers
    model updates when sufficient new data is available.
    
    Supports both bulk retraining and incremental batch updates.
    """
    
    def __init__(self):
        # Configuration from environment
        self.retrain_threshold = int(os.getenv("RETRAIN_THRESHOLD", 500))
        self.batch_size = int(os.getenv("BATCH_SIZE", 50))  # For incremental updates
        self.poll_interval = int(os.getenv("POLL_INTERVAL", 300))  # seconds
        self.model_update_url = os.getenv("MODEL_UPDATE_URL", "http://localhost:8000/train")
        self.batch_update_url = os.getenv("BATCH_UPDATE_URL", "http://localhost:8000/batch-update")
        self.use_batch_updates = os.getenv("USE_BATCH_UPDATES", "true").lower() == "true"
        
        # Service state
        self.is_running = False
        self.last_check_time = None
        self.total_triggers = 0
        self.total_batch_updates = 0
        self.last_trigger_time = None
        self.last_batch_update_time = None
        self.pending_batch_size = 0
        
        logger.info(f"Initialized with threshold={self.retrain_threshold}, batch_size={self.batch_size}, interval={self.poll_interval}s")
        logger.info(f"Batch updates: {'enabled' if self.use_batch_updates else 'disabled'}")
    
    async def start(self):
        """Start the monitoring service."""
        logger.info("Starting monitoring service...")
        self.is_running = True
        self.last_check_time = datetime.now(timezone.utc)
        
        # Start background monitoring loop
        asyncio.create_task(self._monitoring_loop())
        
        logger.info("Service started")
    
    async def stop(self):
        """Stop the monitoring service."""
        logger.info("Stopping monitoring service...")
        self.is_running = False
        logger.info("Service stopped")
    
    async def _monitoring_loop(self):
        """Main monitoring loop that runs in the background."""
        while self.is_running:
            try:
                await self._check_for_new_data()
                await asyncio.sleep(self.poll_interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(60)  # Wait longer if there's an error
    
    async def _check_for_new_data(self):
        """Check for new data and trigger updates if needed."""
        try:
            # Get the timestamp of the last model version
            last_version_time = load_last_version_time()
            
            # Count new responses since that time
            new_count = get_new_data_count_since(last_version_time)
            
            self.last_check_time = datetime.now(timezone.utc)
            self.pending_batch_size = new_count
            
            logger.debug(f"New responses since {last_version_time}: {new_count}")
            
            if self.use_batch_updates:
                # Batch update mode: trigger incremental updates
                await self._handle_batch_updates(new_count)
            else:
                # Legacy mode: bulk retraining when threshold reached
                await self._handle_bulk_retraining(new_count)
                
        except Exception as e:
            logger.error(f"Error checking for new data: {e}")
    
    async def _handle_batch_updates(self, new_count: int):
        """Handle batch-wise incremental updates."""
        # Trigger batch update if we have enough new data
        if new_count >= self.batch_size:
            logger.info(f"Batch size reached ({new_count} >= {self.batch_size}). Triggering batch update...")
            
            success = await self._trigger_batch_update(new_count)
            
            if success:
                self.total_batch_updates += 1
                self.last_batch_update_time = datetime.now(timezone.utc)
                logger.info(f"Successfully triggered batch update #{self.total_batch_updates}")
            else:
                logger.error("Failed to trigger batch update")
        
        # Still trigger full retraining if threshold is reached (for periodic full updates)
        if new_count >= self.retrain_threshold:
            logger.info(f"Full retrain threshold reached ({new_count} >= {self.retrain_threshold}). Triggering full model update...")
            
            success = await self._trigger_model_update()
            
            if success:
                self.total_triggers += 1
                self.last_trigger_time = datetime.now(timezone.utc)
                logger.info(f"Successfully triggered full model update #{self.total_triggers}")
            else:
                logger.error("Failed to trigger full model update")
        else:
            logger.debug(f"Batch update: {new_count}/{self.batch_size}, Full retrain: {new_count}/{self.retrain_threshold}")
    
    async def _handle_bulk_retraining(self, new_count: int):
        """Handle traditional bulk retraining."""
        # Check if we've reached the threshold
        if new_count >= self.retrain_threshold:
            logger.info(f"Threshold reached ({new_count} >= {self.retrain_threshold}). Triggering model update...")
            
            success = await self._trigger_model_update()
            
            if success:
                self.total_triggers += 1
                self.last_trigger_time = datetime.now(timezone.utc)
                logger.info(f"Successfully triggered model update #{self.total_triggers}")
            else:
                logger.error("Failed to trigger model update")
        else:
            logger.debug(f"Threshold not reached ({new_count}/{self.retrain_threshold})")
    
    async def _trigger_model_update(self) -> bool:
        """
        Trigger a model update by calling the model update service.
        
        Returns:
            True if the request was successful, False otherwise.
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.model_update_url,
                    json={"force": True},
                    timeout=30.0
                )
                
                if response.status_code == 200:
                    result = response.json()
                    logger.info(f"Model update response: {result}")
                    return True
                else:
                    logger.error(f"Model update failed with status {response.status_code}: {response.text}")
                    return False
                    
        except httpx.TimeoutException:
            logger.error("Model update request timed out")
            return False
        except Exception as e:
            logger.error(f"Error triggering model update: {e}")
            return False
    
    async def _trigger_batch_update(self, batch_size: int) -> bool:
        """
        Trigger a batch update by calling the batch update service.
        
        Args:
            batch_size: Number of new samples to process
            
        Returns:
            True if the request was successful, False otherwise.
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.batch_update_url,
                    json={"batch_size": batch_size, "incremental": True},
                    timeout=30.0
                )
                
                if response.status_code == 200:
                    result = response.json()
                    logger.info(f"Batch update response: {result}")
                    return True
                else:
                    logger.error(f"Batch update failed with status {response.status_code}: {response.text}")
                    return False
                    
        except httpx.TimeoutException:
            logger.error("Batch update request timed out")
            return False
        except Exception as e:
            logger.error(f"Error triggering batch update: {e}")
            return False
    
    async def get_status(self) -> dict:
        """Get the current status of the monitoring service."""
        last_version_time = load_last_version_time()
        new_count = get_new_data_count_since(last_version_time)
        
        return {
            "is_running": self.is_running,
            "configuration": {
                "retrain_threshold": self.retrain_threshold,
                "batch_size": self.batch_size,
                "poll_interval": self.poll_interval,
                "model_update_url": self.model_update_url,
                "batch_update_url": self.batch_update_url,
                "use_batch_updates": self.use_batch_updates
            },
            "statistics": {
                "last_check_time": self.last_check_time.isoformat() if self.last_check_time else None,
                "last_version_time": last_version_time.isoformat() if last_version_time else None,
                "new_responses_count": new_count,
                "pending_batch_size": self.pending_batch_size,
                "batch_progress": f"{new_count}/{self.batch_size}" if self.use_batch_updates else "N/A",
                "threshold_progress": f"{new_count}/{self.retrain_threshold}",
                "total_triggers": self.total_triggers,
                "total_batch_updates": self.total_batch_updates,
                "last_trigger_time": self.last_trigger_time.isoformat() if self.last_trigger_time else None,
                "last_batch_update_time": self.last_batch_update_time.isoformat() if self.last_batch_update_time else None
            },
            "next_check_in_seconds": self.poll_interval if self.is_running else None
        }
    
    async def force_check(self) -> dict:
        """Force an immediate check for new data (for testing/debugging)."""
        logger.info("Forcing immediate data check...")
        
        await self._check_for_new_data()
        
        return await self.get_status()
    
    def update_configuration(self, retrain_threshold: Optional[int] = None, 
                           poll_interval: Optional[int] = None):
        """
        Update monitoring configuration at runtime.
        
        Args:
            retrain_threshold: New threshold for triggering retraining
            poll_interval: New polling interval in seconds
        """
        if retrain_threshold is not None:
            old_threshold = self.retrain_threshold
            self.retrain_threshold = retrain_threshold
            logger.info(f"Updated retrain threshold: {old_threshold} -> {retrain_threshold}")
        
        if poll_interval is not None:
            old_interval = self.poll_interval
            self.poll_interval = poll_interval
            logger.info(f"Updated poll interval: {old_interval}s -> {poll_interval}s")
    
    async def get_data_trends(self, days: int = 7) -> dict:
        """
        Get trends in data collection over recent days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            Dictionary with trend information
        """
        # This is a placeholder for more sophisticated trend analysis
        # In a full implementation, you might track response rates, 
        # model performance metrics, etc.
        
        try:
            last_version_time = load_last_version_time()
            current_new_count = get_new_data_count_since(last_version_time)
            
            return {
                "period_days": days,
                "current_new_responses": current_new_count,
                "daily_average_estimate": current_new_count / max(1, (datetime.now(timezone.utc) - last_version_time).days),
                "estimated_days_to_threshold": max(0, (self.retrain_threshold - current_new_count) / max(1, current_new_count / max(1, (datetime.now(timezone.utc) - last_version_time).days))),
                "note": "Trend analysis is simplified in this implementation"
            }
            
        except Exception as e:
            return {"error": f"Failed to calculate trends: {e}"}
    
    def get_health_status(self) -> dict:
        """Get health status of the monitoring service."""
        health_checks = {
            "service_running": self.is_running,
            "database_accessible": False,
            "model_update_endpoint_reachable": False
        }
        
        try:
            # Quick database check
            load_last_version_time()
            health_checks["database_accessible"] = True
        except Exception:
            pass
        
        # Note: We don't check the model update endpoint here to avoid
        # triggering updates during health checks
        
        overall_health = "healthy" if all(health_checks.values()) else "degraded"
        
        return {
            "overall_status": overall_health,
            "checks": health_checks,
            "uptime_seconds": (datetime.now(timezone.utc) - self.last_check_time).total_seconds() if self.last_check_time else 0
        }
