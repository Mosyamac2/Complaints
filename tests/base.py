"""
Base class for all validation tests.
Every test module must define a class that inherits from BaseTest
and implements the `run()` method.
"""
import time
import traceback
from abc import ABC, abstractmethod
from typing import Any, Dict

from common.utils import json_serializable


class BaseTest(ABC):
    """Abstract base for validation tests."""

    # Subclasses must set these
    test_id: str = ""          # e.g. "Q-01" or "T-03"
    test_name: str = ""        # Human-readable short name
    test_type: str = ""        # "qualitative" or "quantitative"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.thresholds = cfg["validation"]["thresholds"]

    @abstractmethod
    def run(self) -> dict:
        """
        Execute the test.  Must return a dict with at minimum:
          - "findings": dict of key measurements / observations
          - "pass": bool | None  (None = informational, no hard threshold)
          - "details": str  (human-readable summary)
        """
        ...

    def execute(self) -> dict:
        """Wrapper that adds metadata, timing, and error handling."""
        result = {
            "test_id": self.test_id,
            "test_name": self.test_name,
            "test_type": self.test_type,
            "status": "success",
            "elapsed_seconds": None,
            "findings": {},
            "pass": None,
            "details": "",
            "error": None,
        }
        t0 = time.time()
        try:
            outcome = self.run()
            result.update(outcome)
        except Exception as e:
            result["status"] = "error"
            result["error"] = f"{type(e).__name__}: {str(e)}"
            result["details"] = traceback.format_exc()
        result["elapsed_seconds"] = round(time.time() - t0, 2)
        return json_serializable(result)
