"""Finds when each word of a text is spoken in a recording (forced alignment)."""

from ._voxalign import Aligner, AlignResult, Segment

__all__ = ["AlignResult", "Aligner", "Segment"]
