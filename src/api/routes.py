from fastapi import FastAPI, HTTPException, Depends
from src.api.schemas import QueryRequest, QueryResponse
from src.core.orchestrator import Orchestrator
from src.core.config import settings
from prometheus_client import make_asgi_app

app = FastAPI(title=settings.PROJECT_NAME)

# Prometheus Metrics Endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Dependency Injection for Orchestrator (Singleton-ish)
orchestrator = Orchestrator()

@app.get("/health")
async def health_check():
    return {"status": "ok", "env": settings.ENV}

@app.post("/v1/query", response_model=QueryResponse)
async def query_llm(request: QueryRequest):
    try:
        result = await orchestrator.process_query(request.query)
        
        # Extract metrics specifically for the response
        meta = result.metadata
        metrics = {
            "faithfulness": meta.get("faithfulness", 0.0),
            "citation": meta.get("citation_score", 0.0)
        }
        
        return QueryResponse(
            response=result.response,
            metadata=meta,
            metrics=metrics
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
