import os
import json
import logging
import numpy as np
from rank_bm25 import BM25Okapi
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

def tokenize(text):
    return text.lower().split()

class SHLRetriever:
    def __init__(self):
        self.workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.catalog_path = os.path.join(self.workspace_root, "catalog", "catalog.json")
        self.index_path = os.path.join(self.workspace_root, "vectorstore", "faiss.index")
        
        self.catalog = []
        self.bm25 = None
        self.faiss_index = None
        self.model = None
        
        self.load_catalog()
        self.load_index()
        self.init_bm25()
        self.load_embedding_model()

    def load_catalog(self):
        if os.path.exists(self.catalog_path):
            try:
                with open(self.catalog_path, "r", encoding="utf-8") as f:
                    self.catalog = json.load(f)
                logger.info(f"Retriever loaded {len(self.catalog)} items from catalog.")
            except Exception as e:
                logger.error(f"Error loading catalog: {e}")
        else:
            logger.warning(f"Catalog file not found at {self.catalog_path}.")

    def load_index(self):
        if os.path.exists(self.index_path):
            try:
                self.faiss_index = faiss.read_index(self.index_path)
                logger.info("Retriever loaded FAISS index.")
            except Exception as e:
                logger.error(f"Error loading FAISS index: {e}")
        else:
            logger.warning(f"FAISS index not found at {self.index_path}.")

    def init_bm25(self):
        if self.catalog:
            corpus = [build_search_text(item) for item in self.catalog]
            tokenized_corpus = [tokenize(doc) for doc in corpus]
            self.bm25 = BM25Okapi(tokenized_corpus)
            logger.info("Retriever initialized BM25.")
        else:
            logger.warning("BM25 not initialized: empty catalog.")

    def load_embedding_model(self):
        try:
            # Explicitly load BAAI/bge-small-en-v1.5
            self.model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
            logger.info("Retriever loaded SentenceTransformer model.")
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer: {e}")

    def retrieve_bm25(self, query, top_k=20):
        if not self.bm25 or not self.catalog:
            return []
        
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        max_score = max(scores) if len(scores) > 0 else 0
        min_score = min(scores) if len(scores) > 0 else 0
        
        for idx in top_indices:
            score = scores[idx]
            if score <= 0:
                continue
            # Normalize score
            norm_score = 0.0
            if max_score > min_score:
                norm_score = (score - min_score) / (max_score - min_score)
            else:
                norm_score = 1.0 if score > 0 else 0.0
                
            results.append({
                "index": int(idx),
                "item": self.catalog[idx],
                "bm25_score": float(score),
                "bm25_norm": norm_score
            })
        return results

    def retrieve_faiss(self, query, top_k=20):
        if not self.faiss_index or not self.model or not self.catalog:
            return []
        
        # Encode query
        query_vector = self.model.encode(query, convert_to_numpy=True).reshape(1, -1)
        faiss.normalize_L2(query_vector)
        
        # Search index
        scores, indices = self.faiss_index.search(query_vector, top_k)
        
        results = []
        scores = scores[0]
        indices = indices[0]
        
        max_score = max(scores) if len(scores) > 0 else 0
        min_score = min(scores) if len(scores) > 0 else 0
        
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self.catalog):
                continue
            
            norm_score = 0.0
            if max_score > min_score:
                norm_score = (score - min_score) / (max_score - min_score)
            else:
                norm_score = 1.0 if score > 0 else 0.0
                
            results.append({
                "index": int(idx),
                "item": self.catalog[idx],
                "faiss_score": float(score),
                "faiss_norm": norm_score
            })
        return results

    def retrieve_hybrid(self, query, top_k=15, w_bm25=0.4, w_faiss=0.6):
        bm25_res = self.retrieve_bm25(query, top_k=30)
        faiss_res = self.retrieve_faiss(query, top_k=30)
        
        combined = {}
        
        # Merge BM25
        for res in bm25_res:
            idx = res["index"]
            combined[idx] = {
                "index": idx,
                "item": res["item"],
                "bm25_norm": res["bm25_norm"],
                "faiss_norm": 0.0,
                "hybrid_score": res["bm25_norm"] * w_bm25
            }
            
        # Merge FAISS
        for res in faiss_res:
            idx = res["index"]
            if idx in combined:
                combined[idx]["faiss_norm"] = res["faiss_norm"]
                combined[idx]["hybrid_score"] += res["faiss_norm"] * w_faiss
            else:
                combined[idx] = {
                    "index": idx,
                    "item": res["item"],
                    "bm25_norm": 0.0,
                    "faiss_norm": res["faiss_norm"],
                    "hybrid_score": res["faiss_norm"] * w_faiss
                }
                
        # Sort by hybrid score
        sorted_results = sorted(combined.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return sorted_results[:top_k]

    def rerank(self, query, state, candidates, limit=10):
        """
        Rerank candidate assessments using the conversation state metadata.
        State components:
          - Role (e.g. "Software Engineer")
          - Skills / Tech requested (e.g. "Java", "Docker")
          - Assessment preferences / test types (e.g. "Personality", "Ability")
          - Language preferences (e.g. "Spanish")
        """
        if not candidates:
            return []

        reranked = []
        for cand in candidates:
            item = cand["item"]
            base_score = cand["hybrid_score"]
            boost = 0.0
            
            # 1. Language Filter / Boost
            lang_pref = state.get("language_preference") or ""
            lang_pref = lang_pref.strip().lower()
            if lang_pref:
                item_langs = [l.lower() for l in item.get("languages", [])]
                if any(lang_pref in l for l in item_langs):
                    boost += 0.5  # Significant boost for language match
                else:
                    boost -= 1.0  # Penalize if it doesn't match requested language

            # 2. Test Type preference match
            test_type_pref = state.get("test_type_preference") or []
            # e.g., ["Personality & Behavior", "Ability & Aptitude"]
            item_test_type = item.get("test type", "")
            # Check keys matching
            item_keys = [k.lower() for k in item.get("keys", [])]
            for pref in test_type_pref:
                if pref and pref.lower() in item_keys:
                    boost += 0.3
                
                # Check letter mappings
                if pref and "personality" in pref.lower() and "P" in item_test_type:
                    boost += 0.3
                if pref and "ability" in pref.lower() and "A" in item_test_type:
                    boost += 0.3
                if pref and "skills" in pref.lower() and "K" in item_test_type:
                    boost += 0.3
                if pref and "situational" in pref.lower() and "B" in item_test_type:
                    boost += 0.3

            # 3. Technical requirement / Skill match
            tech_reqs = state.get("technical_requirements") or []
            item_name_lower = item.get("name", "").lower()
            item_desc_lower = item.get("description", "").lower()
            
            for req in tech_reqs:
                if req:
                    req_lower = req.lower()
                    if req_lower in item_name_lower:
                        boost += 0.4
                    elif req_lower in item_desc_lower:
                        boost += 0.15

            # 4. Role / Job family match
            role = state.get("role") or ""
            role = role.lower()
            if role:
                item_job_family = item.get("job family", "").lower()
                if any(word in item_job_family for word in role.split()):
                    boost += 0.2
                if any(word in item_name_lower for word in role.split()):
                    boost += 0.2

            final_score = base_score + boost
            cand_copy = cand.copy()
            cand_copy["rerank_score"] = final_score
            reranked.append(cand_copy)

        # Sort by rerank score
        reranked = sorted(reranked, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:limit]
