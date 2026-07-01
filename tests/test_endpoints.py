from fastapi.testclient import TestClient
import pytest
from unittest.mock import MagicMock, patch
from app.main import app
from app.routes import get_agents

client = TestClient(app)

@pytest.fixture
def mock_agents():
    # Create mock agents
    mock_retriever = MagicMock()
    mock_classifier = MagicMock()
    mock_guardrails = MagicMock()
    mock_recommender = MagicMock()
    mock_comparison = MagicMock()

    # Configure defaults
    mock_guardrails.check_safety.return_value = (True, "")
    mock_classifier.classify.return_value = {"intent": "recommendation", "reasoning": "mock"}
    mock_recommender.reconstruct_state.return_value = {
        "role": "Software Engineer",
        "experience": None,
        "skills": ["Python"],
        "industry": None,
        "assessment_preferences": [],
        "technical_requirements": [],
        "personality_requirements": [],
        "language_preference": None,
        "missing_information": [],
        "current_recommendations": [],
        "test_type_preference": []
    }
    mock_recommender.generate_recommendations.return_value = [
        {"name": "Python (New)", "url": "https://www.shl.com/products/product-catalog/view/python-new/", "test_type": "K"}
    ]
    mock_recommender.get_reply.return_value = "Here is the recommended python test:\n\n| # | Name | Test Type | Keys | Duration | Languages | URL |\n|---|------|-----------|------|----------|-----------|-----|\n| 1 | Python (New) | K | Knowledge & Skills | 10 minutes | English (USA) | <https://www.shl.com/products/product-catalog/view/python-new/> |"

    mock_comparison.generate_comparison.return_value = ("Comparison of OPQ and G+", [])

    # Register FastAPI overrides
    app.dependency_overrides[get_agents] = lambda: (mock_classifier, mock_guardrails, mock_recommender, mock_comparison)
    yield mock_classifier, mock_guardrails, mock_recommender, mock_comparison
    app.dependency_overrides.clear()

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_chat_endpoint_recommendation(mock_agents):
    mock_classifier, mock_guardrails, mock_recommender, mock_comparison = mock_agents
    
    payload = {
        "messages": [
            {"role": "user", "content": "I need a coding test for Python"}
        ]
    }
    
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert "reply" in res_data
    assert len(res_data["recommendations"]) == 1
    assert res_data["recommendations"][0]["name"] == "Python (New)"
    assert res_data["end_of_conversation"] is False

def test_chat_endpoint_unsafe(mock_agents):
    mock_classifier, mock_guardrails, mock_recommender, mock_comparison = mock_agents
    mock_guardrails.check_safety.return_value = (False, "I cannot provide legal advice.")

    payload = {
        "messages": [
            {"role": "user", "content": "Can you give me legal advice on hiring?"}
        ]
    }

    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["reply"] == "I cannot provide legal advice."
    assert res_data["recommendations"] is None
    assert res_data["end_of_conversation"] is False

def test_chat_endpoint_comparison(mock_agents):
    mock_classifier, mock_guardrails, mock_recommender, mock_comparison = mock_agents
    mock_classifier.classify.return_value = {"intent": "comparison", "reasoning": "mock"}

    payload = {
        "messages": [
            {"role": "user", "content": "OPQ vs Verify G+"}
        ]
    }

    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["reply"] == "Comparison of OPQ and G+"
    assert res_data["recommendations"] is None
    assert res_data["end_of_conversation"] is False

def test_chat_endpoint_clarification(mock_agents):
    mock_classifier, mock_guardrails, mock_recommender, mock_comparison = mock_agents
    mock_classifier.classify.return_value = {"intent": "clarification", "reasoning": "mock"}
    mock_recommender.reconstruct_state.return_value = {
        "role": None,
        "missing_information": ["job role"]
    }
    mock_recommender.get_reply.return_value = "To recommend a test, what is the job role?"

    payload = {
        "messages": [
            {"role": "user", "content": "I need a test"}
        ]
    }

    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["reply"] == "To recommend a test, what is the job role?"
    assert res_data["recommendations"] is None
    assert res_data["end_of_conversation"] is False

def test_chat_endpoint_end_of_conversation(mock_agents):
    mock_classifier, mock_guardrails, mock_recommender, mock_comparison = mock_agents
    mock_classifier.classify.return_value = {"intent": "recommendation", "reasoning": "mock"}

    payload = {
        "messages": [
            {"role": "user", "content": "I need a python test"},
            {"role": "assistant", "content": "Here is the python test table..."},
            {"role": "user", "content": "Perfect, lock it in"}
        ]
    }

    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["end_of_conversation"] is True
