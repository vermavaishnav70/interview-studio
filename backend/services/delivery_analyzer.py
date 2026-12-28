from __future__ import annotations

import re
from backend.models import DeliveryMetrics


FILLER_PATTERNS = [
    r"\bum+\b",
    r"\buh+\b",
    r"\berm+\b",
    r"\blike\b",
    r"\byou know\b",
    r"\bi mean\b",
    r"\bsort of\b",
    r"\bkind of\b",
    r"\bbasically\b",
    r"\bliterally\b",
    r"\bactually\b",
]

HEDGE_PATTERNS = [
    r"\bi guess\b",
    r"\bmaybe\b",
    r"\bprobably\b",
    r"\bi think maybe\b",
    r"\bnot really sure\b",
    r"\bmight have been\b",
    r"\bi suppose\b",
]

STRUCTURE_MARKERS = [
    r"\bfirst\b",
    r"\bsecond\b",
    r"\bthird\b",
    r"\bfinally\b",
    r"\bsituation\b",
    r"\btask\b",
    r"\baction\b",
    r"\bresult\b",
    r"\bbecause\b",
    r"\btherefore\b",
    r"\bas a result\b",
    r"\btrade-?off\b",
    r"\bon one hand\b",
    r"\bspecifically\b",
    r"\bfor example\b",
    r"\bfor instance\b",
]

IMPACT_MARKERS = [
    r"\b\d+(?:\.\d+)?%\b",
    r"\b\d+(?:\.\d+)?x\b",
    r"\b\d+\s*(?:ms|milliseconds|seconds|sec|rps|qps|users|requests|engineers|services)\b",
    r"\breduced\b",
    r"\bincreased\b",
    r"\bimproved\b",
    r"\bscaled\b",
    r"\blatency\b",
    r"\bthroughput\b",
]


def analyze_candidate_delivery(
    text: str, candidate_known_skills: list[str] | None = None
) -> DeliveryMetrics:
    lowered = text.lower().strip()
    words = re.findall(r"\b[\w'-]+\b", lowered)
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sentence_count = max(1, len(sentences)) if word_count > 0 else 0

    filler_found: list[str] = []
    filler_count = 0
    for pattern in FILLER_PATTERNS:
        matches = re.findall(pattern, lowered)
        if matches:
            filler_count += len(matches)
            filler_found.extend(matches)

    hedge_count = sum(len(re.findall(p, lowered)) for p in HEDGE_PATTERNS)
    structure_count = sum(len(re.findall(p, lowered)) for p in STRUCTURE_MARKERS)
    impact_count = sum(len(re.findall(p, lowered)) for p in IMPACT_MARKERS)

    tech_used: list[str] = []
    if candidate_known_skills:
        for skill in candidate_known_skills:
            if skill and re.search(rf"(?<![\w#+]){re.escape(skill.lower())}(?![\w#+])", lowered):
                tech_used.append(skill)

    filler_rate = round((filler_count / max(1, word_count)) * 100, 2)

    if word_count < 25:
        depth = "brief"
    elif word_count <= 140:
        depth = "balanced"
    else:
        depth = "detailed"

    # Clarity score: rewards structured explanation, reasonable sentence length, low filler ratio
    avg_sentence_len = word_count / max(1, sentence_count)
    clarity = 68
    if 25 <= word_count <= 170:
        clarity += 10
    elif word_count < 12:
        clarity -= 18
    if structure_count >= 2:
        clarity += 12
    elif structure_count == 1:
        clarity += 6
    if avg_sentence_len > 38:
        clarity -= 8
    clarity -= min(20, int(filler_rate * 2.2))
    clarity = max(25, min(98, clarity))

    # Confidence score: penalizes excessive hedging & fillers, rewards specificity & concrete outcomes
    confidence = 74
    confidence -= min(22, hedge_count * 5)
    confidence -= min(18, int(filler_rate * 2.0))
    if impact_count >= 1:
        confidence += 8
    if len(tech_used) >= 2:
        confidence += 6
    if word_count < 10:
        confidence -= 15
    confidence = max(25, min(98, confidence))

    return DeliveryMetrics(
        word_count=word_count,
        sentence_count=sentence_count,
        filler_count=filler_count,
        filler_words_found=sorted(set(filler_found)),
        filler_rate_pct=filler_rate,
        hedge_count=hedge_count,
        structure_markers_count=structure_count,
        quantified_impact_mentions=impact_count,
        technical_terms_used=tech_used[:10],
        response_depth=depth,
        clarity_score=clarity,
        confidence_score=confidence,
    )
