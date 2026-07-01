FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

WORKDIR /app

# Install system dependencies (needed for compiling some python wheels if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY app/ ./app/
COPY agent/ ./agent/
COPY catalog/ ./catalog/
COPY vectorstore/ ./vectorstore/
COPY shl_product_catalogue.json .

# Build the catalog and vector index during the docker build phase
# This caches the sentence-transformers model and FAISS index inside the container image
RUN python catalog/scraper.py && \
    python catalog/clean.py && \
    python vectorstore/build_index.py

EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
