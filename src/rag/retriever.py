from typing import List
from src.rag.schemas import ContextChunk
from src.rag.vector_store import VectorStore
from src.core.config import settings
import openai
import random

class RAGRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        
    async def get_embedding(self, text: str) -> List[float]:
        response = await self.client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding

    async def retrieve(self, query: str, top_k: int = 5) -> List[ContextChunk]:
        # 1. Generate Embedding
        query_vector = await self.get_embedding(query)
        
        # 2. Retrieve from Vector Store
        chunks = await self.vector_store.query(
            vector=query_vector,
            top_k=top_k
        )
        
        return chunks
