from typing import List, Dict
from pydantic import BaseModel
from src.core.config import settings
import openai
import json

class FaithfulnessResult(BaseModel):
    score: float
    reasoning: str

class FaithfulnessDetector:
    def __init__(self):
        self.client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def check_faithfulness(self, claim: str, context: List[str]) -> FaithfulnessResult:
        prompt = f"""
        You are a strict fact-checking AI. 
        Analyze if the STATEMENT is logically entailed by the CONTEXT.
        
        CONTEXT:
        {json.dumps(context)}
        
        STATEMENT:
        {claim}
        
        Return JSON only:
        {{
            "verdict": "entailment" | "contradiction" | "neutral",
            "confidence": <float 0.0 to 1.0>,
            "reasoning": "<short explanation>"
        }}
        """

        try:
            response = await self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            
            score = 0.0
            if result.get("verdict") == "entailment":
                score = result.get("confidence", 0.0)
            
            return FaithfulnessResult(score=score, reasoning=result.get("reasoning", ""))
            
        except Exception as e:
            print(f"Error in faithfulness check: {e}")
            return FaithfulnessResult(score=0.0, reasoning="Error during validation")
