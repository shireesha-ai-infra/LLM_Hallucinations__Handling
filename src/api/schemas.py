from pydantic import BaseModel
from typing import List, Dict, Optional, Any
from src.rag.schemas import ContextChunk

class QueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = "anonymous"

class QueryResponse(BaseModel):
    response: str
    metadata: Dict[str, Any]
    metrics: Dict[str, float] = {}
