"""
Lightweight Hugging Face Hub existence checks for pre-validating user input.

These let the UI tell a user *before* training whether the model/dataset Hub ID
they typed actually exists, instead of failing several seconds into a download.
The functions never raise -- they return ``(ok, message)`` so callers can render
inline feedback.
"""

from __future__ import annotations

from typing import Optional, Tuple

from core.config import Config


def _token(explicit: Optional[str]) -> Optional[str]:
    return explicit or Config.HUGGINGFACE_TOKEN or None


def _repo_exists(repo_id: str, repo_type: str, token: Optional[str]) -> bool:
    """Return True if the repo exists, using the fastest available API."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import RepositoryNotFoundError

    api = HfApi()
    # ``repo_exists`` is available in recent huggingface_hub; fall back to
    # ``repo_info`` (raises RepositoryNotFoundError) on older versions.
    checker = getattr(api, "repo_exists", None)
    if checker is not None:
        return bool(checker(repo_id, repo_type=repo_type, token=token))
    try:
        api.repo_info(repo_id, repo_type=repo_type, token=token)
        return True
    except RepositoryNotFoundError:
        return False


def check_repo(repo_id: str, repo_type: str, token: Optional[str] = None) -> Tuple[bool, str]:
    """Validate a Hub repo id.

    Returns ``(ok, message)``. ``ok`` is False for empty input, a missing repo,
    or any lookup error (e.g. offline); the message explains what happened.
    """
    rid = (repo_id or "").strip()
    if not rid:
        return False, "Empty id."
    kind = "dataset" if repo_type == "dataset" else "model"
    try:
        if _repo_exists(rid, repo_type, _token(token)):
            url = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{rid}"
            return True, f"Found on the Hub: {url}"
        return False, (
            f"No {kind} '{rid}' found on the Hub. Check the spelling, or that it "
            "is public (gated/private repos need a token)."
        )
    except Exception as e:  # network error, auth, etc. -- never block training
        return False, f"Could not verify '{rid}' ({type(e).__name__}). You can still try to train."


def check_model(repo_id: str, token: Optional[str] = None) -> Tuple[bool, str]:
    return check_repo(repo_id, "model", token)


def check_dataset(repo_id: str, token: Optional[str] = None) -> Tuple[bool, str]:
    return check_repo(repo_id, "dataset", token)
