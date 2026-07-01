from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from app.routes import router, get_agents
import logging
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-initialize agents and model on startup
    logger.info("Starting up FastAPI application...")
    try:
        get_agents()
        logger.info("Successfully pre-loaded models and index on startup.")
    except Exception as e:
        logger.error(f"Error pre-loading models on startup: {e}")
    yield
    logger.info("Shutting down FastAPI application...")

app = FastAPI(
    title="Conversational SHL Assessment Recommender API",
    description="State-of-the-art conversational recommendation system for SHL individual test solutions.",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=True)
