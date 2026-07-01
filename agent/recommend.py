import os
import json
import logging
import re
from openai import OpenAI
from agent.prompts import STATE_EXTRACTION_PROMPT, RECOMMENDER_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class RecommenderAgent:
    def __init__(self, retriever):
        self.retriever = retriever
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("OPENAI_API_KEY not found in environment. Using keyword-based state reconstruction fallback.")

    def reconstruct_state(self, messages):
        """
        Reconstructs the conversation state from history.
        Returns a dictionary.
        """
        history_str = ""
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"

        if self.client:
            try:
                prompt = STATE_EXTRACTION_PROMPT.format(history=history_str.strip())
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"}
                )
                state = json.loads(response.choices[0].message.content.strip())
                logger.info(f"Reconstructed State: {state}")
                return state
            except Exception as e:
                logger.error(f"Error in LLM state reconstruction: {e}. Using fallback.")

        return self._fallback_reconstruct_state(messages)

    def _fallback_reconstruct_state(self, messages):
        # Fallback state extractor using simple rule matching
        state = {
            "role": None,
            "experience": None,
            "skills": [],
            "industry": None,
            "assessment_preferences": [],
            "technical_requirements": [],
            "personality_requirements": [],
            "language_preference": None,
            "missing_information": [],
            "current_recommendations": [],
            "test_type_preference": []
        }

        history_text = "\n".join([m.get("content", "").lower() for m in messages])

        # Language preference
        if "spanish" in history_text:
            state["language_preference"] = "Spanish"
        elif "french" in history_text:
            state["language_preference"] = "French"
        elif "us english" in history_text or "english (usa)" in history_text:
            state["language_preference"] = "English (USA)"

        # Role
        if "engineer" in history_text or "developer" in history_text:
            state["role"] = "Software Engineer"
        elif "management trainee" in history_text or "graduate" in history_text:
            state["role"] = "Graduate Management Trainee"
        elif "contact centre" in history_text or "customer service" in history_text:
            state["role"] = "Customer Service Agent"

        # Tech Requirements
        tech_words = ["java", "python", "aws", "docker", "sql", "excel", "rust", "net", "c#", "spring"]
        for tw in tech_words:
            if tw in history_text:
                state["technical_requirements"].append(tw)

        # Preferences
        if "cognitive" in history_text or "verify" in history_text or "ability" in history_text:
            state["test_type_preference"].append("Ability & Aptitude")
        if "personality" in history_text or "opq" in history_text:
            state["test_type_preference"].append("Personality & Behavior")
        if "simulation" in history_text:
            state["test_type_preference"].append("Simulations")

        # Missing information heuristic
        if not state["role"]:
            state["missing_information"].append("Job role or target audience")

        return state

    def generate_recommendations(self, query, state, retry_count=0):
        """
        Retrieves, reranks, and validates recommendations.
        Implements validation check and retry loop.
        """
        # Build search query by combining user query with extracted skills and role
        search_terms = [query]
        if state.get("role"):
            search_terms.append(state["role"])
        if state.get("technical_requirements"):
            search_terms.extend(state["technical_requirements"])
            
        combined_query = " ".join(search_terms)
        logger.info(f"Retrieving using query: '{combined_query}'")

        candidates = self.retriever.retrieve_hybrid(combined_query, top_k=25)
        reranked = self.retriever.rerank(query, state, candidates, limit=10)

        # Validation checks
        valid_recommendations = []
        seen_urls = set()

        for cand in reranked:
            item = cand["item"]
            name = item.get("name")
            url = item.get("url")
            test_type = item.get("test type")

            # Validate details
            if not name or not url:
                continue
            
            # Check URL starts with shl
            if "shl.com" not in url:
                continue

            # Ensure exists in original catalog (verify URL and name matches catalog)
            catalog_match = next((x for x in self.retriever.catalog if x.get("url") == url), None)
            if not catalog_match:
                continue

            # Duplicates check
            if url in seen_urls:
                continue

            seen_urls.add(url)
            valid_recommendations.append({
                "name": name,
                "url": url,
                "test_type": test_type
            })

        # Length validation: min 1, max 10
        if (len(valid_recommendations) < 1 or len(valid_recommendations) > 10) and retry_count < 2:
            logger.warning(f"Validation failed (count = {len(valid_recommendations)}). Retrying with broader search...")
            # Retry with a different search string
            broader_query = state.get("role", "")
            if not broader_query and state.get("technical_requirements"):
                broader_query = " ".join(state["technical_requirements"])
            if not broader_query:
                broader_query = "verify cognitive"
            
            return self.generate_recommendations(broader_query, state, retry_count=retry_count+1)

        # Fallback if still empty: return a standard Verify G+ and OPQ32r
        if not valid_recommendations:
            logger.warning("No valid recommendations found after retries. Injecting standard fallbacks.")
            fallback_items = [
                "Occupational Personality Questionnaire OPQ32r",
                "SHL Verify Interactive G+"
            ]
            for f_name in fallback_items:
                cat_match = next((x for x in self.retriever.catalog if f_name.lower() in x.get("name", "").lower()), None)
                if cat_match:
                    valid_recommendations.append({
                        "name": cat_match.get("name"),
                        "url": cat_match.get("url"),
                        "test_type": cat_match.get("test type")
                    })

        return valid_recommendations[:10]

    def get_reply(self, messages, latest_message, state, recommendations, intent):
        """
        Generates final agent conversational text reply.
        """
        # Format the retrieved catalog docs details for LLM context
        retrieved_docs_str = ""
        for i, rec in enumerate(recommendations):
            # Find the actual catalog item for details
            item = next((x for x in self.retriever.catalog if x.get("url") == rec["url"]), {})
            retrieved_docs_str += f"Doc {i+1}:\n"
            retrieved_docs_str += f"Name: {item.get('name')}\n"
            retrieved_docs_str += f"Test Type: {item.get('test type')}\n"
            retrieved_docs_str += f"Keys: {', '.join(item.get('keys', []))}\n"
            retrieved_docs_str += f"Duration: {item.get('duration')}\n"
            retrieved_docs_str += f"Languages: {item.get('language')}\n"
            retrieved_docs_str += f"URL: {item.get('url')}\n"
            retrieved_docs_str += f"Description: {item.get('description')}\n\n"

        history_str = ""
        for m in messages[:-1]:
            role = m.get("role", "user")
            content = m.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"

        if self.client:
            try:
                prompt = RECOMMENDER_PROMPT.format(
                    retrieved_docs=retrieved_docs_str.strip(),
                    history=history_str.strip(),
                    state=json.dumps(state),
                    latest_message=latest_message
                )
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                reply = response.choices[0].message.content.strip()
                return reply
            except Exception as e:
                logger.error(f"Error calling OpenAI API for reply: {e}")

        # Fallback generated text reply
        return self._generate_fallback_reply(state, recommendations, intent)

    def _generate_fallback_reply(self, state, recommendations, intent):
        # Fallback text generator when API key is missing
        if intent == "clarification" and state.get("missing_information"):
            missing = state["missing_information"][0]
            return f"Happy to help narrow that down. To recommend the most suitable SHL individual test solutions, could you tell me more about the {missing}?"

        reply = "Based on your requirements, here is the recommended SHL assessment shortlist:\n\n"
        reply += "| # | Name | Test Type | Keys | Duration | Languages | URL |\n"
        reply += "|---|------|-----------|------|----------|-----------|-----|\n"
        
        for i, rec in enumerate(recommendations):
            item = next((x for x in self.retriever.catalog if x.get("url") == rec["url"]), {})
            name = item.get("name")
            test_type = item.get("test type")
            keys = ", ".join(item.get("keys", []))
            duration = item.get("duration")
            languages = item.get("language")
            url = item.get("url")
            reply += f"| {i+1} | {name} | {test_type} | {keys} | {duration} | {languages} | <{url}> |\n"
            
        return reply
