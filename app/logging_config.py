import logging
import os
from logging.config import dictConfig


class DropNoisyRecords(logging.Filter):
    SUPPRESSED_MESSAGES = (
        "unauthenticated requests to the HF Hub",
        "Use pytorch device_name:",
        "Load pretrained SentenceTransformer:",
        "Loading faiss with AVX512 support.",
        "Could not load library with AVX512 support due to:",
        "Loading faiss with AVX2 support.",
        "Successfully loaded faiss with AVX2 support.",
        "BertModel LOAD REPORT",
        "embeddings.position_ids | UNEXPECTED",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(text in message for text in self.SUPPRESSED_MESSAGES)


def configure_logging() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(levelname)s:%(name)s:%(message)s",
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                }
            },
            "root": {
                "level": "INFO",
                "handlers": ["console"],
            },
            "loggers": {
                "httpx": {"level": "WARNING"},
                "httpcore": {"level": "WARNING"},
                "sentence_transformers": {"level": "WARNING"},
                "huggingface_hub": {"level": "WARNING"},
                "transformers": {"level": "WARNING"},
                "faiss": {"level": "WARNING"},
                "faiss.loader": {"level": "WARNING"},
                "rag.query": {"level": "INFO"},
            },
        }
    )

    noisy_filter = DropNoisyRecords()
    for handler in logging.getLogger().handlers:
        handler.addFilter(noisy_filter)
