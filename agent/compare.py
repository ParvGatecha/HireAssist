import os
import json
import logging
from openai import OpenAI
from agent.prompts import COMPARISON_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class ComparisonAgent:
    def __init__(self, retriever):
        self.retriever = retriever
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("OPENAI_API_KEY not found in environment. Using keyword-based comparison fallback.")

    def generate_comparison(self, messages, latest_message):
        """
        Retrieves matching assessments and generates an objective comparison based on catalog facts.
        """
        # Find which assessments the user is comparing from the text
        query = latest_message.lower()
        compared_items = []
        
        # Look for assessments in the catalog whose names appear in the user query
        for item in self.retriever.catalog:
            name = item.get("name", "").lower()
            # If the user mentioned a short abbreviation like "opq" or "verify g+" or the full name
            if name in query or ("opq" in query and "opq" in name) or ("g+" in query and "g+" in name.replace(" ", "")):
                compared_items.append(item)

        # Deduplicate
        seen_urls = set()
        unique_compared = []
        for item in compared_items:
            if item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                unique_compared.append(item)

        # If we couldn't find specific matches, retrieve top matches for the query
        if not unique_compared:
            search_results = self.retriever.retrieve_hybrid(latest_message, top_k=2)
            unique_compared = [res["item"] for res in search_results]

        # Format context for prompt
        retrieved_docs_str = ""
        for i, item in enumerate(unique_compared):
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

        if self.client and unique_compared:
            try:
                prompt = COMPARISON_PROMPT.format(
                    retrieved_docs=retrieved_docs_str.strip(),
                    history=history_str.strip(),
                    latest_message=latest_message
                )
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                return response.choices[0].message.content.strip(), unique_compared
            except Exception as e:
                logger.error(f"Error calling OpenAI API for comparison: {e}")

        # Fallback comparison text
        reply = self._generate_fallback_comparison(unique_compared)
        return reply, unique_compared

    def _generate_fallback_comparison(self, items):
        if not items:
            return "I couldn't find the specific assessments you requested to compare. Please clarify which SHL individual test solutions you would like to compare."
        
        if len(items) == 1:
            item = items[0]
            return f"Here is the detail for **{item['name']}**:\n\n- **Test Type**: {item['test type']} ({', '.join(item['keys'])})\n- **Duration**: {item['duration']}\n- **Languages**: {item['language']}\n- **Description**: {item['description']}"

        item1, item2 = items[0], items[1]
        
        reply = f"Here is a comparison between **{item1['name']}** and **{item2['name']}** based on the official SHL catalog:\n\n"
        reply += f"| Feature | {item1['name']} | {item2['name']} |\n"
        reply += "|---|---|---|\n"
        reply += f"| **Test Type** | {item1['test type']} ({', '.join(item1['keys'])}) | {item2['test type']} ({', '.join(item2['keys'])}) |\n"
        reply += f"| **Duration** | {item1['duration']} | {item2['duration']} |\n"
        reply += f"| **Languages** | {item1['language']} | {item2['language']} |\n"
        reply += f"| **URL** | <{item1['url']}> | <{item2['url']}> |\n\n"
        
        reply += f"### {item1['name']}\n{item1['description']}\n\n"
        reply += f"### {item2['name']}\n{item2['description']}\n"
        
        return reply
