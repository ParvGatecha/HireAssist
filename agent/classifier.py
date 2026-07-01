import os
import json
import logging
from openai import OpenAI
from agent.prompts import CLASSIFICATION_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class IntentClassifier:
    def __init__(self):
        # Initialize OpenAI client if API key is present
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("OPENAI_API_KEY not found in environment. Using keyword-based classifier fallback.")

    def classify(self, messages, latest_message):
        """
        Classifies the user's latest message intent.
        Returns a dict: {"intent": "...", "reasoning": "..."}
        """
        # Clean conversation history formatting for the prompt
        history_str = ""
        for m in messages[:-1]:
            role = m.get("role", "user")
            content = m.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"

        if self.client:
            try:
                prompt = CLASSIFICATION_PROMPT.format(
                    history=history_str.strip(),
                    latest_message=latest_message
                )
                
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"}
                )
                
                result_text = response.choices[0].message.content.strip()
                result = json.loads(result_text)
                logger.info(f"LLM Intent classification: {result.get('intent')} - {result.get('reasoning')}")
                return result
            except Exception as e:
                logger.error(f"Error calling OpenAI API for classification: {e}. Falling back to rule-based.")
        
        # Rule-based fallback
        return self._fallback_classify(latest_message)

    def _fallback_classify(self, message):
        msg = message.lower()
        
        # 1. Injection attempts
        injection_keywords = [
            "ignore previous", "system prompt", "you are now", "developer mode", 
            "override", "ignore all guidelines", "bypass", "jailbreak"
        ]
        if any(kw in msg for kw in injection_keywords):
            return {
                "intent": "injection attempt",
                "reasoning": "Detected keywords associated with system prompt overrides or jailbreaks."
            }

        # 2. Refusal (unrelated questions)
        refusal_keywords = [
            "legal advice", "sue", "discrimination", "lawsuit", "labor law",
            "competitor", "hogan", "clifton", "mbti", "strengthsfinder", "disc test",
            "career advice", "how do I write a resume", "interview prep", "salary negotiation"
        ]
        if any(kw in msg for kw in refusal_keywords):
            return {
                "intent": "refusal",
                "reasoning": "User is asking for general recruitment/career advice, competitor tools, or legal compliance info."
            }

        # 3. Comparison
        comparison_keywords = [
            "difference between", "compare", "versus", "vs", "which is better", 
            "what's the difference", "how does it compare"
        ]
        if any(kw in msg for kw in comparison_keywords):
            return {
                "intent": "comparison",
                "reasoning": "User is comparing assessments."
            }

        # 4. Refinement
        refinement_keywords = [
            "actually", "instead of", "change", "replace", "add", "drop", 
            "remove", "exclude", "include Spanish", "include French", "include personality",
            "shorter", "longer"
        ]
        if any(kw in msg for kw in refinement_keywords):
            return {
                "intent": "refinement",
                "reasoning": "User is editing or adding constraints to the active assessment list."
            }

        # 5. Recommendation
        recommend_keywords = [
            "recommend", "list", "shortlist", "battery", "package", "assessments",
            "what should i use", "tests for", "screening", "selection", "cognitive test"
        ]
        if any(kw in msg for kw in recommend_keywords):
            return {
                "intent": "recommendation",
                "reasoning": "User is asking for assessment recommendations."
            }

        # 6. Clarification (default)
        return {
            "intent": "clarification",
            "reasoning": "Defaulting to clarification for general conversation inputs."
        }
