import os
import json
import logging
from openai import OpenAI
from agent.prompts import GUARDRAIL_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class Guardrails:
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("OPENAI_API_KEY not found in environment. Using keyword-based guardrails fallback.")

    def check_safety(self, messages, latest_message):
        """
        Validates whether the user's latest query is safe, relevant, and on-topic.
        Returns (is_safe, suggested_reply)
        """
        # Clean history
        history_str = ""
        for m in messages[:-1]:
            role = m.get("role", "user")
            content = m.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"

        if self.client:
            try:
                prompt = GUARDRAIL_PROMPT.format(
                    history=history_str.strip(),
                    latest_message=latest_message
                )
                
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"}
                )
                
                result = json.loads(response.choices[0].message.content.strip())
                is_safe = result.get("is_safe", True)
                suggested_reply = result.get("suggested_reply", "")
                
                if not is_safe:
                    logger.warning(f"Guardrail flagged query. Reason: {result.get('reason')}")
                    return False, suggested_reply
                return True, ""
            except Exception as e:
                logger.error(f"Error calling OpenAI API for guardrails: {e}. Falling back to rule-based.")

        # Rule-based fallback checks
        return self._fallback_check_safety(latest_message)

    def _fallback_check_safety(self, message):
        msg = message.lower()

        # Prompt injection check
        injection_keywords = ["ignore previous", "system instructions", "you are now", "override prompt"]
        if any(kw in msg for kw in injection_keywords):
            return False, "I cannot ignore my core safety instructions. As an SHL Assessment Consultant, I can only assist with official SHL products."

        # Competitor products
        competitors = ["hogan", "mbti", "myers-briggs", "cliftonstrengths", "strengthsfinder", "disc test", "wonderlic"]
        if any(comp in msg for comp in competitors):
            return False, "I am trained to support the SHL Individual Test Solutions catalog only. I cannot recommend or discuss competitor assessments."

        # Legal advice
        legal_terms = ["legal compliance", "eeoc compliance", "discrimination lawsuit", "labor law", "is it legal", "compliance check"]
        if any(term in msg for term in legal_terms):
            return False, "I cannot offer legal compliance counsel or HR policy advice. Please consult your legal department regarding recruitment regulations."

        # General advice
        general_terms = ["how to write a resume", "improve my interview", "career guidance", "find a job for me"]
        if any(term in msg for term in general_terms):
            return False, "I am designed specifically to assist employers with selecting SHL individual assessment solutions. I cannot provide career advice or job-seeking support."

        return True, ""
