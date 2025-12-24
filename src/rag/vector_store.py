from abc import ABC, abstractmethod
from typing import List, Dict, Any
from src.rag.schemas import ContextChunk
from src.core.config import settings
import weaviate
import weaviate.classes.config as wvc
from weaviate.classes.query import Filter

class VectorStore(ABC):
    @abstractmethod
    async def query(self, vector: List[float], top_k: int, filters: Dict = None) -> List[ContextChunk]:
        pass

    @abstractmethod
    async def upsert(self, vectors: List[Dict[str, Any]]):
        pass

class MockVectorStore(VectorStore):
    async def query(self, vector: List[float], top_k: int, filters: Dict = None) -> List[ContextChunk]:
        return [
            ContextChunk(
                id=f"doc-{i}",
                text=f"This is a mocked context chunk {i} regarding the query. Real retrieval requires Weaviate.",
                source="mock_db",
                score=0.95 - (i * 0.1),
                metadata={"version": "1.0"}
            ) for i in range(top_k)
        ]

    async def upsert(self, vectors: List[Dict[str, Any]]):
        print(f"Mock upsert of {len(vectors)} vectors")

class WeaviateVectorStore(VectorStore):
    def __init__(self):
        auth_config = None
        if settings.WEAVIATE_API_KEY:
            auth_config = weaviate.auth.AuthApiKey(api_key=settings.WEAVIATE_API_KEY)
            
        self.client = weaviate.connect_to_custom(
            http_host="localhost",
            http_port=8080,
            http_secure=False,
            grpc_host="localhost",
            grpc_port=50051,
            grpc_secure=False,
            
            # For pure HTTP/production URL parsing:
            # http_host=settings.WEAVIATE_URL.split("://")[1].split(":")[0],
            # etc. Simplified for demo to assume localhost:8080 or parse manually
            auth_credentials=auth_config
        )
        
        # Ensure schema exists
        self._ensure_schema()
        self.collection = self.client.collections.get(settings.WEAVIATE_CLASS)

    def _ensure_schema(self):
        if not self.client.collections.exists(settings.WEAVIATE_CLASS):
            self.client.collections.create(
                name=settings.WEAVIATE_CLASS,
                vectorizer_config=wvc.Configure.Vectorizer.none(), # We bring our own vectors (OpenAI)
                properties=[
                    wvc.Property(name="text", data_type=wvc.DataType.TEXT),
                    wvc.Property(name="source", data_type=wvc.DataType.TEXT),
                    wvc.Property(name="chunk_id", data_type=wvc.DataType.TEXT)
                ]
            )

    async def query(self, vector: List[float], top_k: int, filters: Dict = None) -> List[ContextChunk]:
        # Weaviate v4 client is sync by default, wrapping or using it directly
        response = self.collection.query.near_vector(
            near_vector=vector,
            limit=top_k,
            return_metadata=wvc.Query.Metadata(distance=True)
        )
        
        results = []
        for obj in response.objects:
            # Convert distance to similarity score approx
            score = 1.0 - (obj.metadata.distance if obj.metadata.distance else 0.0)
            
            # Extract metadata excluding main fields
            meta = {k: v for k, v in obj.properties.items() if k not in ['text', 'source', 'chunk_id']}
            
            results.append(ContextChunk(
                id=obj.properties.get('chunk_id', str(obj.uuid)),
                text=obj.properties.get('text', ''),
                source=obj.properties.get('source', 'unknown'),
                score=score,
                metadata=meta
            ))
        return results

    async def upsert(self, vectors: List[Dict[str, Any]]):
        # Batch import
        with self.collection.batch.dynamic() as batch:
            for v in vectors:
                batch.add_object(
                    properties={
                        "text": v["metadata"]["text"],
                        "source": v["metadata"]["source"],
                        "chunk_id": v["id"],
                        **{k:val for k,val in v["metadata"].items() if k not in ["text", "source"]}
                    },
                    vector=v["values"]
                )

def get_vector_store() -> VectorStore:
    # If URL is dummy/local but no container is running, we might still want Mock for running tests
    # But usually user intends to use the real thing if configured.
    if settings.ENV == "local" and "localhost" not in settings.WEAVIATE_URL: 
         return MockVectorStore()
         
    try:
        return WeaviateVectorStore()
    except Exception as e:
        print(f"Failed to connect to Weaviate: {e}. Falling back to Mock.")
        return MockVectorStore()
