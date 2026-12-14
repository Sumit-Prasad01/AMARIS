from __future__ import annotations

from typing import Any, Callable, TypeVar

from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def load_with_local_fallback(loader: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Load a Hugging Face artifact from local cache first, falling back to download."""
    try:
        return loader(*args, local_files_only=True, **kwargs)
    except OSError:
        target = args[0] if args else kwargs.get("pretrained_model_name_or_path", "model")
        logger.info(f"Model {target!r} not in local cache; downloading from Hugging Face Hub …")
        return loader(*args, local_files_only=False, **kwargs)
