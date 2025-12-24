import pytest
from src.detection.citation import CitationVerifier
from src.mitigation.strategy import MitigationEngine, ActionType

def test_citation_verifier():
    verifier = CitationVerifier()
    
    # Perfect case
    text = "This is a claimed fact [doc-1]."
    valid_ids = ["doc-1", "doc-2"]
    result = verifier.verify(text, valid_ids)
    assert result.score == 1.0
    assert len(result.invalid_citations) == 0

    # Failure case
    text = "This is a hallucination [doc-99]."
    result = verifier.verify(text, valid_ids)
    assert result.score == 0.0
    assert "doc-99" in result.invalid_citations

def test_mitigation_strategy():
    engine = MitigationEngine(strict_mode=True)
    
    # 1. Good score -> PASS
    decision = engine.decide(faithfulness_score=0.99, citation_score=1.0, attempt=0)
    assert decision.action == ActionType.PASS
    
    # 2. Bad Faithfulness -> REWRITE
    decision = engine.decide(faithfulness_score=0.4, citation_score=1.0, attempt=0)
    assert decision.action == ActionType.REWRITE
    assert decision.feedback_prompt is not None

    # 3. Repeated Failure -> FALLBACK
    decision = engine.decide(faithfulness_score=0.4, citation_score=1.0, attempt=2)
    assert decision.action == ActionType.FALLBACK
