"""
Gemini Chat Model integration with retry logic.
"""

import time

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config.settings import GEMINI_API_KEY, LLM_MODEL
from app.llm.base_llm import BaseLLM
from app.utils.logger import logger
from app.exceptions import GenerationError


class GeminiLLM(BaseLLM):
    """
    Gemini Chat Model Integration with exponential backoff retry.
    """

    MAX_RETRIES = 3
    BASE_DELAY = 1.0  # seconds

    def __init__(self):
        logger.info(f"Loading Gemini Model : {LLM_MODEL}")

        if not GEMINI_API_KEY:
            raise GenerationError(
                reason="GEMINI_API_KEY is not set in environment."
            )

        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=0,
        )

        logger.info("Loaded Gemini Model Successfully.")

    def generate(self, prompt: str) -> str:
        logger.info("Generating Response...")

        last_error = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = self.llm.invoke(prompt)

                logger.info("Response Generated Successfully.")

                content = response.content
                if isinstance(content, str):
                    return content.strip()

                if isinstance(content, list):
                    texts = []
                    for block in content:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                texts.append(block.get("text", ""))
                        elif hasattr(block, "text"):
                            texts.append(block.text)
                    return "\n".join(texts).strip()

                return str(content)

            except Exception as e:
                last_error = e
                if attempt < self.MAX_RETRIES:
                    delay = self.BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        f"Gemini call failed (attempt {attempt}/{self.MAX_RETRIES}), "
                        f"retrying in {delay}s: {e}"
                    )
                    time.sleep(delay)
                else:
                    logger.exception(
                        f"Gemini generation failed after {self.MAX_RETRIES} attempts: {e}"
                    )

        raise GenerationError(
            reason=f"All {self.MAX_RETRIES} attempts failed. Last error: {last_error}"
        )