import pytest
from unittest.mock import MagicMock, patch
from agent.retriever import SHLRetriever, build_search_text, tokenize

def test_build_search_text():
    item = {
        "name": "Test Assess",
        "description": "Measures test stuff.",
        "job family": "General",
        "tags": ["tag1", "tag2"],
        "skills measured": ["skill1"],
        "technical skills": ["tech1"],
        "cognitive skills": ["cog1"]
    }
    text = build_search_text(item)
    assert "Test Assess" in text
    assert "Measures test stuff." in text
    assert "tag1, tag2" in text

def test_tokenize():
    text = "Hello World, this is a test"
    tokens = tokenize(text)
    assert tokens == ["hello", "world,", "this", "is", "a", "test"]

@patch("agent.retriever.SHLRetriever.load_catalog")
@patch("agent.retriever.SHLRetriever.load_index")
@patch("agent.retriever.SHLRetriever.load_embedding_model")
def test_retriever_initialization(mock_embed, mock_index, mock_catalog):
    # Tests that classes instantiate correctly and call loading methods
    retriever = SHLRetriever()
    assert mock_catalog.called
    assert mock_index.called
    assert mock_embed.called

@patch("agent.retriever.SHLRetriever.load_catalog")
@patch("agent.retriever.SHLRetriever.load_index")
@patch("agent.retriever.SHLRetriever.load_embedding_model")
def test_retriever_bm25_empty(mock_embed, mock_index, mock_catalog):
    retriever = SHLRetriever()
    # If catalog is empty, bm25 should return empty results
    retriever.catalog = []
    retriever.bm25 = None
    res = retriever.retrieve_bm25("test query")
    assert res == []
