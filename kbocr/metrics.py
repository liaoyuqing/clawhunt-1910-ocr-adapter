"""Character error rate and the small helpers the evaluation needs.

CER is the Levenshtein distance between the reference and the hypothesis
divided by the reference length.  The reported value is computed with
whitespace removed from both sides, because a line-level recogniser is free
to decide where spaces go and the acceptance criterion is about characters.
A second value that keeps the spaces is reported alongside so nothing is
hidden by the normalisation.
"""

from __future__ import annotations

from dataclasses import dataclass


def levenshtein(reference: str, hypothesis: str) -> int:
    """Edit distance with unit insertion, deletion and substitution costs."""

    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def strip_ws(text: str) -> str:
    return "".join(text.split())


@dataclass(frozen=True)
class CerResult:
    """One CER measurement, with both normalisations."""

    name: str
    ref_chars: int
    edit_distance: int
    cer: float
    cer_raw: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "ref_chars": self.ref_chars,
            "edit_distance": self.edit_distance,
            "cer": round(self.cer, 4),
            "cer_raw": round(self.cer_raw, 4),
        }


def character_error_rate(
    reference: str, hypothesis: str, *, name: str = "sample"
) -> CerResult:
    """Measure CER on whitespace-stripped text and on the raw text."""

    ref_ws = strip_ws(reference)
    hyp_ws = strip_ws(hypothesis)
    distance = levenshtein(ref_ws, hyp_ws)
    raw_distance = levenshtein(reference, hypothesis)
    ref_len = max(1, len(ref_ws))
    raw_len = max(1, len(reference))
    return CerResult(
        name=name,
        ref_chars=len(ref_ws),
        edit_distance=distance,
        cer=distance / ref_len,
        cer_raw=raw_distance / raw_len,
    )


def aggregate(results: list[CerResult], *, name: str = "overall") -> CerResult:
    """Micro-average: total edits over total reference characters."""

    total_ref = sum(r.ref_chars for r in results) or 1
    total_dist = sum(r.edit_distance for r in results)
    raw_ref = sum(r.ref_chars for r in results) or 1
    raw_dist = sum(round(r.cer_raw * r.ref_chars) for r in results)
    return CerResult(
        name=name,
        ref_chars=total_ref,
        edit_distance=total_dist,
        cer=total_dist / total_ref,
        cer_raw=raw_dist / raw_ref,
    )
