"""Finds when each word of a text is spoken in a recording (forced alignment)."""

from ._voxalign import Aligned, Aligner, AlignResult, Unaligned

__all__ = ["AlignResult", "Aligned", "Aligner", "Unaligned"]
