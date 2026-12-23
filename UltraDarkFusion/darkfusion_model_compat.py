"""Compatibility for CLIP pooled features across Transformers versions."""

from __future__ import annotations


def pooled_features(output):
    """Return projected embeddings from either Transformers 4 or 5."""
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled
    if isinstance(output, dict) and "pooler_output" in output:
        return output["pooler_output"]
    return output
