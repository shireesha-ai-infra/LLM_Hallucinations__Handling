import pytest
from src.rag.vector_store import MockVectorStore
from src.rag.retriever import RAGRetriever

@pytest.mark.asyncio
async def test_rag_retrieval(mock_settings):
    # Setup
    store = MockVectorStore()
    retriever = RAGRetriever(vector_store=store)
    
    # Mocking get_embedding to avoid real API call
    async def mock_get_embedding(text):
        return [0.1] * 1536
        
    retriever.get_embedding = mock_get_embedding
    
    # Execution
    chunks = await retriever.retrieve("test query", top_k=3)
    
    # Assertions
    assert len(chunks) == 3
    assert chunks[0].source == "mock_db"
    assert "mocked context" in chunks[0].text
    assert chunks[0].score > 0.0
