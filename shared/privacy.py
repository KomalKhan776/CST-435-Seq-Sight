"""What is stored about a user's input.

Raw text is never written to the database. We store a keyed hash (HMAC-SHA256) of the
normalized text so duplicates can be counted in the weekly review without the text itself.
A plain SHA-256 of a short survey answer could be reversed by guessing common phrases;
the server-side secret (HASH_PEPPER) prevents that dictionary attack.
"""
from __future__ import annotations

import hashlib
import hmac
import os

from shared.tokenizer import normalize


def input_hash(text: str, pepper: str | None = None) -> str:
    key = (pepper if pepper is not None else os.getenv("HASH_PEPPER", "dev-only-pepper")).encode()
    return hmac.new(key, normalize(text).encode(), hashlib.sha256).hexdigest()
