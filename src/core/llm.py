from src.core.config import settings
import openai
import os
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

class LLMGateway:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in .env file")
        self.client = openai.AsyncOpenAI(api_key=api_key)

    async def generate(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=messages,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            # In production, log error and potentially retry or circuit break
            print(f"LLM Generation Error: {e}")
            return "I apologize, but I encountered an error generating the response."
