from enum import Enum
from typing import Optional, List
from pydantic import BaseModel

class ActionType(str, Enum):
    PASS = "PASS"
    REWRITE = "REWRITE"
    FALLBACK = "FALLBACK"

class MitigationDecision(BaseModel):
    action: ActionType
    reason: str
    feedback_prompt: Optional[str] = None

class MitigationEngine:
    def __init__(self, strict_mode: bool = False):
        self.strict_mode = strict_mode

    def decide(self, faithfulness_score: float, citation_score: float, attempt: int) -> MitigationDecision:
        # Define thresholds
        faith_threshold = 0.95 if self.strict_mode else 0.7
        
        # 1. Critical Failure: Low faithfulness
        if faithfulness_score < 0.5:
             if attempt < 2:
                 return MitigationDecision(
                     action=ActionType.REWRITE,
                     reason=f"Faithfulness {faithfulness_score} is critically low.",
                     feedback_prompt="Your previous answer was not supported by the context. Please answer ONLY using the provided context."
                 )
             else:
                 return MitigationDecision(
                     action=ActionType.FALLBACK,
                     reason="Repeated faithfulness failures."
                 )

        # 2. Moderate Failure: Low citation score or marginal faithfulness
        if faithfulness_score < faith_threshold or citation_score < 1.0:
            if attempt < 1:
                return MitigationDecision(
                    action=ActionType.REWRITE,
                    reason="Marginal quality check failed.",
                    feedback_prompt="Please ensure all claims are citated correctly and strictly follow the context."
                )
        
        return MitigationDecision(action=ActionType.PASS, reason="Quality checks passed")
