"""
PASSEXP Unified Backend Service

Single FastAPI application handling participant data, treatment assignment,
monitoring, and model updates with hot-swap capability.
"""

import os
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

from app.config import Config
from app.metrics import metrics
from app.database import (
    save_covariates, get_treatment, save_response, update_processed_data,
    get_participant_for_assignment, get_database_stats, update_assignment_results
)
from app.preprocessing import preprocess, get_feature_statistics
from app.assignment import AssignmentService
from app.monitor import MonitorService
from app.model_update import ModelUpdateService
from app.schema_manager import get_schema_manager

# Configure logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global service instances
assignment_service = None
monitor_service = None
model_update_service = None

# Dynamic schema management
schema_manager = get_schema_manager()
CovariatesSubmission = schema_manager.create_pydantic_model()


# ==== Lifecycle Management ====

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Starting PASSEXP backend services...")
    
    global assignment_service, monitor_service, model_update_service
    
    # Initialize services
    assignment_service = AssignmentService()
    monitor_service = MonitorService()
    model_update_service = ModelUpdateService()
    
    # Start services
    await assignment_service.start()
    await monitor_service.start()
    
    logger.info("All services started successfully")
    metrics.set("startup_time", time.time())
    
    yield  # Application runs
    
    # Shutdown
    logger.info("Shutting down services...")
    await assignment_service.stop()
    await monitor_service.stop()
    
    logger.info("Shutdown complete")


# ==== FastAPI Application ====

app = FastAPI(
    title="PASSEXP Backend",
    version="1.0.0",
    description="Unified backend for online experiments",
    lifespan=lifespan
)


# ==== Request/Response Models ====

class ResponseSubmission(BaseModel):
    participant_id: str
    treatment: str
    response: str

class TrainRequest(BaseModel):
    model_type: Optional[str] = 'fixed'
    force: Optional[bool] = False
    treatments: Optional[List[str]] = None
    version: Optional[str] = None
    hyperparameters: Optional[Dict[str, Any]] = None


class BatchUpdateRequest(BaseModel):
    batch_size: Optional[int] = None
    incremental: Optional[bool] = True
    model_type: Optional[str] = None


# ==== API Routes ====

@app.get("/")
async def root():
    """Root endpoint with service information."""
    return {
        "service": "PASSEXP Backend",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "submit_covariates": "/submit-covariates",
            "get_treatment": "/get-treatment",
            "submit_response": "/submit-response",
            "stats": "/stats",
            "metrics": "/metrics"
        }
    }


@app.get("/health")
async def health_check():
    """Comprehensive health check of all services."""
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": {}
    }
    
    # Check database
    try:
        db_stats = get_database_stats()
        health_status["database"] = "connected"
        health_status["statistics"] = db_stats
    except Exception as e:
        health_status["database"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
    
    # Check assignment service
    if assignment_service:
        try:
            model_info = assignment_service.get_model_info()
            health_status["services"]["assignment"] = "running"
            health_status["model_version"] = model_info.get("version", "unknown")
        except Exception as e:
            health_status["services"]["assignment"] = f"error: {str(e)}"
            health_status["status"] = "degraded"
    else:
        health_status["services"]["assignment"] = "not_initialized"
        health_status["status"] = "degraded"
    
    # Check monitor service
    if monitor_service:
        health_status["services"]["monitor"] = "running"
    else:
        health_status["services"]["monitor"] = "not_initialized"
    
    # Check model update service
    if model_update_service:
        health_status["services"]["model_update"] = "available"
    else:
        health_status["services"]["model_update"] = "not_initialized"
    
    return health_status


@app.get("/schema")
async def get_covariate_schema():
    """Get the current covariate schema configuration."""
    return schema_manager.get_schema_info()


@app.post("/reload-schema")
async def reload_covariate_schema():
    """Reload the covariate schema from file."""
    try:
        from app.schema_manager import reload_schema
        reload_schema()
        
        # Update the global references
        global schema_manager, CovariatesSubmission
        schema_manager = get_schema_manager()
        CovariatesSubmission = schema_manager.create_pydantic_model()
        
        logger.info("Schema reloaded successfully")
        return {"status": "success", "message": "Schema reloaded"}
    
    except Exception as e:
        logger.error(f"Failed to reload schema: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to reload schema: {str(e)}")


@app.post("/submit-covariates")
async def submit_covariates(data: CovariatesSubmission, background_tasks: BackgroundTasks):
    """Submit participant covariates for processing."""
    try:
        logger.info(f"Received covariates for participant {data.participant_id}")
        metrics.increment("covariates_submitted")
        
        # Convert to dict and validate using schema manager
        participant_data = data.dict()
        
        # Extract covariates (exclude participant_id)
        covariates_only = {k: v for k, v in participant_data.items() if k != 'participant_id'}
        validated_covariates = schema_manager.validate_covariates(covariates_only)
        
        # Reconstruct full data with validated covariates
        participant_data = {'participant_id': data.participant_id, **validated_covariates}
        
        # Save raw data
        save_covariates(data.participant_id, validated_covariates, {})
        
        # Process in background
        background_tasks.add_task(
            process_participant,
            data.participant_id,
            participant_data
        )
        
        return {
            "status": "received",
            "participant_id": data.participant_id,
            "message": "Covariates received and queued for processing"
        }
        
    except ValueError as e:
        logger.warning(f"Validation error for {data.participant_id}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error submitting covariates for {data.participant_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


async def process_participant(participant_id: str, participant_data: dict):
    """Background task to process participant data."""
    try:
        with metrics.timer("preprocessing_time"):
            # Preprocess covariates
            processed = preprocess(participant_data, participant_id)
            update_processed_data(participant_id, processed)
        
        # Request treatment assignment
        if assignment_service:
            await assignment_service.request_assignment(participant_id, processed)
        
        logger.info(f"Processed participant {participant_id}")
        metrics.increment("participants_processed")
        
    except Exception as e:
        logger.error(f"Error processing participant {participant_id}: {e}")
        metrics.increment("processing_errors")


@app.get("/get-treatment")
async def get_treatment_endpoint(participant_id: str):
    """Get assigned treatment for a participant."""
    try:
        treatment = get_treatment(participant_id)
        
        if treatment:
            metrics.increment("treatments_retrieved")
            return {
                "participant_id": participant_id,
                "treatment": treatment
            }
        else:
            return {
                "participant_id": participant_id,
                "treatment": None,
                "message": "Treatment not yet assigned. Please try again in a few seconds."
            }
            
    except Exception as e:
        logger.error(f"Error getting treatment for {participant_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/submit-response")
async def submit_response(data: ResponseSubmission):
    """Submit participant's response after treatment."""
    try:
        logger.info(f"Received response from participant {data.participant_id}")
        
        # Save response
        save_response(data.participant_id, data.response)
        
        metrics.increment("responses_submitted")
        
        return {
            "status": "logged",
            "participant_id": data.participant_id,
            "message": "Response recorded successfully"
        }
        
    except Exception as e:
        logger.error(f"Error submitting response for {data.participant_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/assign")
async def direct_assignment(participant_id: str):
    """Direct assignment endpoint for internal use."""
    try:
        if not assignment_service:
            raise HTTPException(status_code=503, detail="Assignment service not available")
        
        # Get participant data
        participant = get_participant_for_assignment(participant_id)
        if not participant:
            raise HTTPException(status_code=404, detail="Participant not found")
        
        # Compute treatment
        result = await assignment_service.compute_treatment(
            participant_id,
            participant.get('processed_data', {})
        )
        
        # Update database
        update_assignment_results(
            participant_id=participant_id,
            treatment=result['treatment'],
            assignment_probs=result['probabilities'],
            model_version=result['model_version']
        )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in direct assignment for {participant_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
async def get_model_info():
    """Get information about the currently loaded model."""
    if not assignment_service:
        raise HTTPException(status_code=503, detail="Assignment service not available")
    
    return assignment_service.get_model_info()


@app.post("/train")
async def trigger_training(request: TrainRequest):
    """Manually trigger model training."""
    try:
        if not model_update_service:
            raise HTTPException(status_code=503, detail="Model update service not available")
        
        logger.info("Manual training triggered")
        metrics.increment("manual_training_triggered")
        
        # Run training
        result = await model_update_service.train_model(
            model_type=request.model_type or 'fixed',
            force=request.force or False,
            treatments=getattr(request, 'treatments', None),
            **request.hyperparameters if request.hyperparameters else {}
        )
        
        if result["status"] == "completed":
            return {
                "status": "success",
                "message": "Model training completed",
                "version": result["version"],
                "training_result": result
            }
        elif result["status"] == "skipped":
            return {
                "status": "skipped", 
                "message": result["reason"],
                "version": result["version"]
            }
        else:
            raise HTTPException(status_code=500, detail=f"Training failed: {result.get('error', 'Unknown error')}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error triggering training: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-update")
async def trigger_batch_update(request: BatchUpdateRequest):
    """Trigger incremental batch update."""
    try:
        if not model_update_service:
            raise HTTPException(status_code=503, detail="Model update service not available")
        
        logger.info(f"Batch update triggered with batch_size={request.batch_size}")
        metrics.increment("batch_update_triggered")
        
        # Run batch update
        result = await model_update_service.batch_update_model(
            batch_size=request.batch_size,
            incremental=request.incremental or True,
            model_type=request.model_type
        )
        
        if result["status"] == "completed":
            return {
                "status": "success",
                "message": "Batch update completed",
                "processed_samples": result.get("processed_samples", 0),
                "update_result": result
            }
        elif result["status"] == "skipped":
            return {
                "status": "skipped",
                "message": result["reason"],
                "processed_samples": 0
            }
        else:
            raise HTTPException(status_code=500, detail=f"Batch update failed: {result.get('error', 'Unknown error')}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error triggering batch update: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_statistics():
    """Get comprehensive system statistics."""
    try:
        # Get database stats
        db_stats = get_database_stats()
        
        # Get feature statistics
        feature_stats = get_feature_statistics()
        
        # Get model info
        model_info = {}
        if assignment_service:
            try:
                model_info = assignment_service.get_model_info()
            except Exception as e:
                model_info = {"error": str(e)}
        
        return {
            "database": db_stats,
            "features": feature_stats,
            "model": model_info,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/monitor/status")
async def get_monitor_status():
    """Get monitoring service status."""
    if not monitor_service:
        return {"status": "not_available"}
    
    return await monitor_service.get_status()


@app.get("/metrics")
async def get_metrics():
    """Get system metrics and counters."""
    return metrics.get_stats()


# ==== Main Entry Point ====

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=False,
        log_level=Config.LOG_LEVEL.lower()
    )
