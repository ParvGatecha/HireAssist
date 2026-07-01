import os
import json
import numpy as np
import logging
from sentence_transformers import SentenceTransformer
import faiss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def build_search_text(item):
    name = item.get("name", "")
    description = item.get("description", "")
    job_family = item.get("job family", "")
    tags = ", ".join(item.get("tags", []))
    skills = ", ".join(item.get("skills measured", []))
    tech = ", ".join(item.get("technical skills", []))
    cog = ", ".join(item.get("cognitive skills", []))
    
    return f"Assessment Name: {name}\nDescription: {description}\nJob Family: {job_family}\nSkills: {skills}\nTechnical: {tech}\nCognitive: {cog}\nTags: {tags}"

def main():
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    catalog_path = os.path.join(workspace_root, "catalog", "catalog.json")
    index_path = os.path.join(workspace_root, "vectorstore", "faiss.index")
    os.makedirs(os.path.join(workspace_root, "vectorstore"), exist_ok=True)

    logger.info("Building FAISS vector index...")

    if not os.path.exists(catalog_path):
        logger.error(f"Catalog file not found at {catalog_path}. Please run clean.py first.")
        return

    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog_items = json.load(f)

    logger.info(f"Loaded {len(catalog_items)} items from catalog. Generating texts for embedding...")

    documents = [build_search_text(item) for item in catalog_items]

    logger.info("Loading sentence transformer model 'BAAI/bge-small-en-v1.5'...")
    # Use CPU explicitly, and local cache if available
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")

    logger.info("Encoding documents (this might take a few moments)...")
    embeddings = model.encode(documents, show_progress_bar=True, convert_to_numpy=True)

    # Normalize embeddings for inner product (cosine similarity)
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    logger.info(f"Embedding dimension: {dimension}. Building FAISS index...")

    # Create IndexFlatIP (Inner Product)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, index_path)
    logger.info(f"FAISS index successfully built and saved to {index_path}")

if __name__ == "__main__":
    main()
