import json
import logging
import sys
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from .llm_client import LLMClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


class BaseAgent(ABC):
    """Abstract base for all pipeline agents."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        model: str = "claude-sonnet-4-6",
        output_dir: str = "outputs/",
    ):
        if llm_client is None:
            from .providers.anthropic_client import AnthropicClient
            llm_client = AnthropicClient(model=model)
        self.client = llm_client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)
        self._start_time: datetime | None = None
        self.status = "idle"

    @abstractmethod
    def run(self, **kwargs) -> dict:
        pass

    # ── LLM helpers ──────────────────────────────────────────────

    def call_llm(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> str:
        return self.client.complete(prompt, system=system, max_tokens=max_tokens)

    def call_llm_json(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict | list:
        """Call the LLM and parse the response as JSON."""
        raw = self.call_llm(prompt, system=system, max_tokens=max_tokens)
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            text = text.rsplit("```", 1)[0]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            self.logger.warning("LLM response was not valid JSON — returning raw text")
            return {"raw_response": raw}

    # ── I/O helpers ─────────────────────────────────────────────────

    def save_json(self, data: dict | list, filename: str) -> Path:
        path = self.output_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        self.logger.info(f"Saved: {path}")
        return path

    def load_json(self, path: str | Path) -> dict | list:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    # ── Lifecycle ───────────────────────────────────────────────────

    def _start(self):
        self._start_time = datetime.utcnow()
        self.status = "running"
        self.logger.info(f"{'='*50}")
        self.logger.info(f"Agent started at {self._start_time.isoformat()}")

    def _finish(self, status: str = "completed"):
        end = datetime.utcnow()
        duration = (end - self._start_time).total_seconds() if self._start_time else 0
        self.status = status
        self.logger.info(f"Agent {status} | duration={duration:.1f}s")
        return {"status": status, "duration_s": duration, "finished_at": end.isoformat()}

    def _fail(self, error: Exception) -> dict:
        self.logger.error(f"Agent FAILED: {error}", exc_info=True)
        return self._finish("failed") | {"error": str(error)}
