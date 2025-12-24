from pydantic import BaseModel
from typing import List, Dict, Optional

class ContextChunk(BaseModel):
    id: str
    text: str
    source: str
    score: float
    metadata: Dict = {}

class RetrievalRequest(BaseModel):
    query: str
    top_k: int = 5
    filters: Optional[Dict] = None
