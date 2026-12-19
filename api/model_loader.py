import os
from pathlib import Path
from typing import Any

from skops.io import get_untrusted_types, load


def load_model(model_path: str | Path | None = None) -> tuple[Any, str]:
    path = Path(model_path or os.getenv("MODEL_PATH", "artifacts/champion/model.skops"))
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")

    untrusted = get_untrusted_types(file=path)
    model = load(path, trusted=untrusted)
    version = os.getenv("MODEL_VERSION", "1")
    return model, version
