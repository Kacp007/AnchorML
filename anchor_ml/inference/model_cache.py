"""
Loaded local models, kept between inference calls.

Loading dominates a local inference (``joblib.load`` or ``from_pretrained``),
so each backend keeps its most recently loaded model in a process-wide slot.
The cache lives in the module rather than in a backend instance, because the
Streamlit app builds a new ``InferenceService`` on every rerun.

A slot is keyed by the artifact's resolved path plus a stamp of its files
(modification time and size of every file), so retraining a model under the
same path loads the new one. One model per slot keeps memory bounded.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar, Union

T = TypeVar("T")

_lock = threading.Lock()
_slots: Dict[str, Tuple[Any, Any]] = {}


def artifact_stamp(paths: Sequence[Union[str, Path]]) -> Tuple:
    """What changes when any file of these artifacts is rewritten."""
    stamp = []
    for path in paths:
        p = Path(path).resolve()
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        for f in files:
            if f.exists():
                st = f.stat()
                stamp.append((str(f), st.st_mtime_ns, st.st_size))
    return tuple(stamp)


def cached(slot: str, paths: Sequence[Union[str, Path]], load: Callable[[], T],
           tag: str = "") -> T:
    """The model held in *slot* if it was loaded from these unchanged
    artifacts (and the same *tag*, e.g. a Hub id), else ``load()``, which
    then replaces the slot's model."""
    key = (tag, artifact_stamp(paths))
    with _lock:
        held = _slots.get(slot)
        if held is not None and held[0] == key:
            return held[1]
        value = load()
        _slots[slot] = (key, value)
        return value


def clear(slot: Optional[str] = None) -> None:
    """Forget *slot*'s model, or every slot's."""
    with _lock:
        if slot is None:
            _slots.clear()
        else:
            _slots.pop(slot, None)
