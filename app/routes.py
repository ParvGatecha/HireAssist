from fastapi import APIRouter, HTTPException, Depends
from app.schemas import ChatRequest, ChatResponse, Recommendation
from agent.retriever import SHLRetriever
from agent.classifier import IntentClassifier
from agent.guardrails import Guardrails
from agent.recommend import RecommenderAgent
from agent.compare import ComparisonAgent
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

router = APIRouter()

# Global singletons initialized at startup
retriever = None
intent_classifier = None
guardrails = None
recommender_agent = None
comparison_agent = None

def get_agents():
    global retriever, intent_classifier, guardrails, recommender_agent, comparison_agent
    if retriever is None:
        logger.info("Initializing Agents and Loading RAG System...")
        retriever = SHLRetriever()
        intent_classifier = IntentClassifier()
        guardrails = Guardrails()
        recommender_agent = RecommenderAgent(retriever)
        comparison_agent = ComparisonAgent(retriever)
    return intent_classifier, guardrails, recommender_agent, comparison_agent

@router.get("/health")
def health_check():
    return {"status": "ok"}

@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, agents=Depends(get_agents)):
    intent_classifier, guardrails, recommender_agent, comparison_agent = agents

    messages = [m.model_dump() for m in request.messages]
    if not messages:
        raise HTTPException(status_code=400, detail="Messages list cannot be empty")

    latest_message = messages[-1].get("content", "").strip()
    
    # 1. Guardrail Safety Check
    is_safe, refusal_reply = guardrails.check_safety(messages, latest_message)
    if not is_safe:
        return ChatResponse(
            reply=refusal_reply or "I'm sorry, I cannot help you with that request.",
            recommendations=None,
            end_of_conversation=False
        )

    # 2. Intent Classification
    classification = intent_classifier.classify(messages, latest_message)
    intent = classification.get("intent", "recommendation")

    # 3. Route based on intent
    if intent == "injection attempt" or intent == "refusal":
        # Handle safety refusal
        suggested_reply = "As an SHL Assessment Consultant, I can only provide recommendations and information regarding the official SHL individual test solutions catalog. I cannot provide general hiring advice, career support, or discuss competitor products."
        return ChatResponse(
            reply=suggested_reply,
            recommendations=None,
            end_of_conversation=False
        )

    elif intent == "comparison":
        # Handle comparison between tests
        reply, compared_items = comparison_agent.generate_comparison(messages, latest_message)
        return ChatResponse(
            reply=reply,
            recommendations=None,
            end_of_conversation=False
        )

    elif intent == "clarification":
        # Handle clarification / state gathering
        state = recommender_agent.reconstruct_state(messages)
        # If the state has no missing information, we can proceed to recommendation directly
        if not state.get("missing_information"):
            recommendations = recommender_agent.generate_recommendations(latest_message, state)
            recs_obj = [Recommendation(**rec) for rec in recommendations]
            reply = recommender_agent.get_reply(messages, latest_message, state, recommendations, intent="recommendation")
            return ChatResponse(
                reply=reply,
                recommendations=recs_obj,
                end_of_conversation=False
            )
        
        # Else ask for clarification
        reply = recommender_agent.get_reply(messages, latest_message, state, [], intent="clarification")
        return ChatResponse(
            reply=reply,
            recommendations=None,
            end_of_conversation=False
        )

    else: # intent is "recommendation" or "refinement"
        state = recommender_agent.reconstruct_state(messages)
        recommendations = recommender_agent.generate_recommendations(latest_message, state)
        
        # Determine if the conversation has ended (e.g. user confirms / locks in)
        end_of_conversation = False
        confirmation_keywords = ["confirm", "lock it in", "that works", "perfect", "that's what we need", "thanks", "thank you", "locking it in"]
        latest_lower = latest_message.lower()
        if any(kw in latest_lower for kw in confirmation_keywords):
            end_of_conversation = True

        recs_obj = [Recommendation(**rec) for rec in recommendations] if recommendations else None
        
        reply = recommender_agent.get_reply(messages, latest_message, state, recommendations, intent="recommendation")
        
        return ChatResponse(
            reply=reply,
            recommendations=recs_obj,
            end_of_conversation=end_of_conversation
        )
