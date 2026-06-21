import logging
import time
from pathlib import Path


class Logger:
    def __init__(self, log_file: str = "dass21_xai.log", level: str = "INFO"):
        self.log_file = Path(log_file)
        self.level = level.upper()

        self._logger = logging.getLogger("DASS21_XAI")
        self._logger.setLevel(getattr(logging, self.level, logging.INFO))

        if not self._logger.handlers:
            file_handler = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
            file_handler.setLevel(getattr(logging, self.level, logging.INFO))
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)

            console_handler = logging.StreamHandler()
            console_handler.setLevel(getattr(logging, self.level, logging.INFO))
            console_handler.setFormatter(formatter)
            self._logger.addHandler(console_handler)

    def info(self, message: str, *args: object) -> None:
        self._logger.info(message, *args)

    def error(self, message: str, *args: object) -> None:
        self._logger.error(message, *args)

    def warning(self, message: str, *args: object) -> None:
        self._logger.warning(message, *args)

    def time(self, operation: str, duration: float) -> None:
        self._logger.info("TIMING | %s | %.4f s", operation, duration)
