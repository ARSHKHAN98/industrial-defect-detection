"""
FastAPI application factory with middleware and lifecycle management.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from ..config import settings
from ..models import get_model_loader
from ..utils import setup_logging, get_logger
from ..utils.metrics import registry
from .routes import router as v1_router


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting Industrial Defect Inspection Platform...")
    logger.info(f"Environment: {settings.ENV}")
    logger.info(f"Debug mode: {settings.DEBUG}")
    
    # Load models at startup
    model_loader = get_model_loader()
    model_loader.load_all_models()
    
    if not model_loader.models_loaded:
        logger.warning("No models loaded - some endpoints will not work")
    
    logger.info("Application startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI application instance.
    """
    # Setup logging
    setup_logging()
    
    # Create app
    app = FastAPI(
        title='Industrial Defect Inspection Platform',
        description='Production-grade image inference API for quality inspection',
        version='1.0.0',
        docs_url='/docs',
        redoc_url='/redoc',
        lifespan=lifespan,
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )
    
    # Include routers
    app.include_router(v1_router)
    
    # Root health check
    @app.get('/')
    async def root():
        """Root health check endpoint."""
        return {'status': 'healthy', 'version': '1.0.0'}
    
    # Health check endpoint
    @app.get('/health')
    async def health():
        """
        Health check endpoint for load balancers.
        
        Returns basic status information.
        """
        model_loader = get_model_loader()
        return {
            'status': 'healthy',
            'version': '1.0.0',
            'environment': settings.ENV,
            'models': {
                'classifier': model_loader.has_classifier,
                'anomaly': model_loader.has_anomaly_model,
            }
        }
    
    # Readiness check endpoint
    @app.get('/ready')
    async def ready():
        """
        Readiness check endpoint for orchestrators.
        
        Returns 200 if at least one model is loaded and ready.
        """
        model_loader = get_model_loader()
        
        if not model_loader.models_loaded:
            return JSONResponse(
                status_code=503,
                content={
                    'status': 'not_ready',
                    'reason': 'No models loaded'
                }
            )
        
        return {
            'status': 'ready',
            'models': {
                'classifier': model_loader.has_classifier,
                'anomaly': model_loader.has_anomaly_model,
            }
        }
    
    # Prometheus metrics endpoint
    @app.get('/metrics')
    async def metrics_endpoint():
        """
        Prometheus metrics endpoint.
        
        Exposes application metrics in Prometheus format.
        """
        if not settings.ENABLE_METRICS:
            return JSONResponse(
                status_code=404,
                content={'detail': 'Metrics disabled'}
            )
        
        metrics_data = generate_latest(registry)
        return Response(content=metrics_data, media_type=CONTENT_TYPE_LATEST)
    
    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Handle unexpected exceptions."""
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                'error': 'Internal server error',
                'detail': str(exc) if settings.DEBUG else 'An unexpected error occurred'
            }
        )
    
    return app


# Create app instance for uvicorn
app = create_app()
