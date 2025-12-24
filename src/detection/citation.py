import re
from typing import List, Set
from pydantic import BaseModel

class CitationResult(BaseModel):
    score: float
    invalid_citations: List[str]

class CitationVerifier:
    def verify(self, text: str, valid_ids: List[str]) -> CitationResult:
        """
        Extracts citations like [1], [2], [doc-1] and checks if they exist in valid_ids.
        """
        # Regex for [id]
        matches = re.findall(r'\[([\w-]+)\]', text)
        found_citations = set(matches)
        valid_set = set(valid_ids)
        
        if not found_citations:
            # If no citations found, strictness depends on policy.
            # Here we assume it's neutral unless citations are enforced.
            return CitationResult(score=1.0, invalid_citations=[])
            
        invalid = [cit for cit in found_citations if cit not in valid_set]
        
        score = 1.0 - (len(invalid) / len(found_citations))
        
        return CitationResult(score=score, invalid_citations=invalid)
