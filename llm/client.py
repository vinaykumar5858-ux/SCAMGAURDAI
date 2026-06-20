"""LLM Client for Google Gemini API with retry logic."""

import time
import os
from dotenv import load_dotenv
import google.genai as genai

from config import GEMINI_API_KEY, DEFAULT_MODEL, MAX_RETRIES, RETRY_DELAY
from utils import get_logger

logger = get_logger(__name__)

load_dotenv()

# Load your API key from config or .env
# To use the environment variable instead, uncomment the next line.
# GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in config or .env file!")


class LLMClient:
    """Wrapper for Google GenAI (Gemini) model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        """Generate content using Gemini model."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self.client.models.generate_content(
                    contents=prompt,
                    model=self.model_name,
                )
                return getattr(response, "text", str(response))
            except Exception as e:
                logger.error(f"❌ Error generating response: {e}")
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(RETRY_DELAY * (2 ** attempt))

    def call(self, prompt: str) -> str:
        """Alias for backward compatibility with old code."""
        return self.generate(prompt)
