"""Best-effort rejection diagnostics, separate from dataset decisions."""

import json
import logging
from pathlib import Path
from typing import TextIO

from .records import RejectionRecord

logger = logging.getLogger(__name__)
REJECTION_LOG = "rejections.jsonl"


class RejectionLog:
    def __init__(self, root: Path):
        self.path = root / REJECTION_LOG
        self.complete = True
        self._stream: TextIO | None = None

    def __enter__(self):
        try:
            self._stream = self.path.open("w", encoding="utf-8")
        except OSError as error:
            self._fail(error)
        return self

    def log(self, rejection: RejectionRecord) -> None:
        if not self.complete or self._stream is None:
            return
        try:
            line = json.dumps(rejection, ensure_ascii=False, sort_keys=True, allow_nan=False)
            self._stream.write(line + "\n")
        except (OSError, TypeError, ValueError) as error:
            self._fail(error)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._stream is None:
            return
        try:
            self._stream.close()
        except OSError as error:
            self._fail(error)
        if not self.complete:
            try:
                self.path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Cannot remove partial rejection log %s: %s", self.path, error)

    def _fail(self, error: Exception) -> None:
        if self.complete:
            logger.warning("Rejection log incomplete (%s): %s", self.path, error)
            self.complete = False
