import pytest
import asyncio
from src.core.config import settings

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
def mock_settings(monkeypatch):
    monkeypatch.setattr(settings, "ENV", "test")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-placeholder")
    monkeypatch.setattr(settings, "WEAVIATE_API_KEY", None)
