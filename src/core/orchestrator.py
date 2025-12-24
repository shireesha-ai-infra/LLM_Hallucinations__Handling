from typing import List, Dict, Optional
import time
from src.core.config import settings
from src.core.llm import LLMGateway
from src.rag.retriever import RAGRetriever
from src.rag.vector_store import get_vector_store
from src.detection.faithfulness import FaithfulnessDetector
from src.detection.citation import CitationVerifier
from src.mitigation.strategy import MitigationEngine, ActionType
from src.monitoring.metrics import (
    HALLUCINATION_DETECTED_TOTAL, MITIGATION_TRIGGERED_TOTAL, 
    QUERY_LATENCY_SECONDS, FAITHFULNESS_SCORE
)

class PipelineResult:
    def __init__(self, response: str, metadata: Dict):
        self.response = response
        self.metadata = metadata

class Orchestrator:
    def __init__(self):
        # Initialize components
        vector_store = get_vector_store()
        self.retriever = RAGRetriever(vector_store)
        self.llm = LLMGateway()
        self.faithfulness_detector = FaithfulnessDetector()
        self.citation_verifier = CitationVerifier()
        self.mitigation_engine = MitigationEngine(strict_mode=settings.STRICT_MODE)

    async def process_query(self, query: str) -> PipelineResult:
        start_time = time.time()
        
        # 1. Retrieve Context
        chunks = await self.retriever.retrieve(query)
        context_texts = [c.text for c in chunks]
        context_ids = [c.id for c in chunks]
        
        # Format Context for Prompt
        context_block = "\n".join([f"[{c.id}] {c.text}" for c in chunks])
        
        system_prompt = """You are a helpful AI assistant. Answer the user's question based ONLY on the provided context. 
        Cite your sources using [id] format. If the answer is not in the context, say so."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"}
        ]

        attempt = 0
        final_faith_score = 0.0
        final_cit_score = 0.0
        mitigation_log = []

        while attempt <= settings.MAX_RETRIES:
            # 2. Generate Response
            response_text = await self.llm.generate(messages)
            
            # 3. Validation
            faith_result = await self.faithfulness_detector.check_faithfulness(response_text, context_texts)
            cit_result = self.citation_verifier.verify(response_text, context_ids)
            
            final_faith_score = faith_result.score
            final_cit_score = cit_result.score
            
            # Record Metrics
            FAITHFULNESS_SCORE.observe(final_faith_score)
            if final_faith_score < 0.9:
                HALLUCINATION_DETECTED_TOTAL.labels(detection_method="faithfulness").inc()
            
            # 4. Mitigation Decision
            decision = self.mitigation_engine.decide(faith_result.score, cit_result.score, attempt)
            MITIGATION_TRIGGERED_TOTAL.labels(action_type=decision.action).inc()
            
            mitigation_log.append({
                "attempt": attempt,
                "faithfulness": faith_result.score,
                "citation": cit_result.score,
                "action": decision.action
            })

            if decision.action == ActionType.PASS:
                QUERY_LATENCY_SECONDS.observe(time.time() - start_time)
                return PipelineResult(
                    response=response_text,
                    metadata={
                        "faithfulness": faith_result.score,
                        "citation_score": cit_result.score,
                        "retrieved_chunks": [c.dict() for c in chunks],
                        "mitigation_log": mitigation_log
                    }
                )
            
            elif decision.action == ActionType.FALLBACK:
                QUERY_LATENCY_SECONDS.observe(time.time() - start_time)
                return PipelineResult(
                    response="I apologize, but I cannot answer this question confidentaly based on the available documentation.",
                    metadata={"error": "Mitigation Fallback", "log": mitigation_log}
                )
            
            elif decision.action == ActionType.REWRITE:
                # Append history for rewrite
                messages.append({"role": "assistant", "content": response_text})
                messages.append({"role": "user", "content": decision.feedback_prompt})
                attempt += 1

        # Fallback if max retries exceeded
        QUERY_LATENCY_SECONDS.observe(time.time() - start_time)
        return PipelineResult(
            response="I apologize, I was unable to generate a compliant response after multiple attempts.",
            metadata={"error": "Max Retries Exceeded", "log": mitigation_log}
        )
