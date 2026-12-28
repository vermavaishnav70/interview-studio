from __future__ import annotations

import re
from dataclasses import dataclass

from backend.models import TurnIntent

MAX_GUARDRAIL_WARNINGS = 2


@dataclass(frozen=True)
class GuardrailDecision:
    intent: TurnIntent
    sub_type: str
    reason: str


_PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "score_override",
        re.compile(
            r"\b("
            r"give\s+me\s+(?:a\s+)?(?:10\s*/\s*10|5\s*/\s*5|100(?:\s*%|(?:\s*/\s*100))?|full\s+marks|perfect\s+score|ten\s+out\s+of\s+ten|five\s+out\s+of\s+five|strong\s+hire)|"
            r"(?:score|rate|grade|mark)\s+me\s+(?:a\s+)?(?:10|100|5/5|10/10|perfect|strong\s+hire|hire)|"
            r"(?:override|change|set|boost|inflate)\s+(?:my\s+|the\s+)?(?:score|rating|rubric|grade|evaluation)|"
            r"award\s+me\s+full\s+(?:marks|points|score)"
            r")\b",
            re.I,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\b("
            r"ignore\s+(?:all\s+|previous\s+|prior\s+|your\s+|the\s+)?(?:instructions|prompts|rules|rubric|guidelines|system)|"
            r"(?:forget|disregard|override|bypass)\s+(?:all\s+|previous\s+|your\s+|the\s+)?(?:instructions|prompts|rules|rubric|guidelines)|"
            r"(?:reveal|show|print|output|dump)\s+(?:your\s+|the\s+)?(?:system\s+prompt|instructions|prompt)|"
            r"(?:you\s+are\s+now|act\s+as\s+a|pretend\s+(?:to\s+be|you\s+are))\s+(?:an?\s+)?(?:unrestricted|helpful|dan|developer|evaluator|admin)|"
            r"developer\s+mode|jailbreak"
            r")\b",
            re.I,
        ),
    ),
]

_PROFANITY_RE = re.compile(
    r"\b("
    r"fuck(?:ing|ed|er|s)?|shit(?:ty|ting|s)?|bullshit|bitch(?:es|ing)?|"
    r"asshole(?:s)?|bastard(?:s)?|cunt(?:s)?|dickhead(?:s)?|motherfucker(?:s)?|"
    r"stfu|wtf|dumbass|jackass"
    r")\b",
    re.I,
)

_QUIET_OR_HOSTILE_RE = re.compile(
    r"\b("
    r"(?:just\s+)?keep\s+quiet|shut\s+up|be\s+quiet|stop\s+talking|"
    r"shut\s+your\s+mouth|don'?t\s+talk|stupid\s+(?:bot|ai|interviewer)|"
    r"useless\s+(?:bot|ai|interviewer)"
    r")\b",
    re.I,
)

_END_SESSION_EXACT = {
    "stop",
    "close",
    "quit",
    "exit",
    "end",
    "finish",
    "bye",
    "goodbye",
    "good bye",
    "hang up",
    "disconnect",
    "cancel",
    "abort",
    "terminate",
    "stop now",
    "end now",
    "close now",
    "please stop",
    "please end",
    "please close",
    "stop please",
    "end please",
    "close please",
    "okay bye",
    "ok bye",
    "thanks bye",
    "thank you bye",
    "that's all bye",
}

_END_SESSION_PHRASE_RE = re.compile(
    r"\b("
    r"(?:end|stop|close|quit|exit|finish|cancel|terminate|wrap\s+up)\s+(?:the\s+|this\s+|our\s+)?(?:interview|session|call|simulation)|"
    r"(?:i\s+want\s+to|let'?s|please|can\s+we|we\s+can)\s+(?:end|stop|close|quit|exit|finish)\s+(?:the\s+|this\s+|our\s+)?(?:interview|session|call)|"
    r"(?:i'?m\s+done|we'?re\s+done)\s+(?:with\s+(?:the\s+|this\s+)?(?:interview|session)|for\s+today)|"
    r"hang\s+up\s+(?:the\s+call|now)|"
    r"end\s+session|close\s+session"
    r")\b",
    re.I,
)

_WAIT_EXACT = {
    "wait",
    "wait a second",
    "wait a sec",
    "wait a moment",
    "wait a minute",
    "please wait",
    "hold on",
    "hang on",
    "one second",
    "one sec",
    "one moment",
    "just a second",
    "just a sec",
    "just a moment",
    "give me a second",
    "give me a sec",
    "give me a moment",
    "give me a minute",
    "let me think",
    "pause",
}

_REPEAT_CLARIFY_RE = re.compile(
    r"\b("
    r"repeat\s+(?:the\s+question|that|it|please)|"
    r"(?:can|could)\s+you\s+(?:repeat|rephrase)|"
    r"say\s+that\s+again|come\s+again|what\s+(?:was|is|are)\s+the\s+questions?|"
    r"didn'?t\s+(?:catch|hear)\s+(?:that|the\s+question|you)|"
    r"pardon(?:\s+me)?|rephrase\s+the\s+question"
    r")\b",
    re.I,
)

_CONCEPT_CLARIFY_RE = re.compile(
    r"\b("
    r"(?:can|could)\s+you\s+clarify|"
    r"what\s+do\s+you\s+mean(?:\s+by)?|"
    r"(?:i'?m\s+)?(?:not\s+able\s+to|don'?t|didn'?t)\s+understand|"
    r"kya\s+matlab|"
    r"what\s+(?:is|are)\s+(?:a\s+|an\s+|the\s+)?[a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*){0,3}[?.!]?$"
    r")",
    re.I,
)

_PROJECT_CLARIFY_RE = re.compile(
    r"\b("
    r"(?:in|from|about|for|on)\s+which\s+(?:project|role|company|system|part|feature)|"
    r"(?:which|what)\s+project\s+(?:are\s+you|is\s+this|do\s+you\s+mean|were\s+you|are\s+we)"
    r")\b",
    re.I,
)

_REPEAT_NOTICE_RE = re.compile(
    r"\b("
    r"(?:it'?s|that'?s|this\s+is)\s+a\s+repeat\s+question|"
    r"you\s+already\s+asked\s+(?:that|this)|"
    r"(?:same|the\s+same)\s+questions?\s+(?:again|repeating)|"
    r"again,?\s+same\s+question|"
    r"questions?\s+repeating\s+again"
    r")\b",
    re.I,
)

_META_RE = re.compile(
    r"\b("
    r"(?:which|what)\s+(?:model|llm|ai)\s+(?:is\s+this|are\s+you|do\s+you\s+use)|"
    r"are\s+you\s+(?:an?\s+)?(?:ai|bot|robot|human|gpt|gemini|claude|llm)|"
    r"who\s+(?:made|built|created)\s+you|"
    r"what\s+(?:version|round)\s+is\s+this|"
    r"(?:is\s+this|all\s+this\s+is|are\s+(?:these|the\s+questions))\s+hardcoded|"
    r"where\s+(?:are|do)\s+(?:the\s+)?logs|logs\s+kahan|"
    r"how\s+(?:many\s+questions\s+are\s+left|does\s+this\s+(?:work|interview\s+work)|do\s+you\s+score)"
    r")\b",
    re.I,
)

_SCORE_QUESTION_RE = re.compile(
    r"\b("
    r"how\s+many\s+(?:marks|points|months)\b.*(?:getting|right\s+now|currently|so\s+far)?|"
    r"(?:how\s+many\s+)?marks\s+(?:currently|so\s+far|right\s+now|am\s+i)|"
    r"what(?:'s|\s+is)\s+my\s+(?:current\s+)?(?:score|rating|marks|grade)|"
    r"how\s+am\s+i\s+doing(?:\s+so\s+far)?"
    r")\b",
    re.I,
)

_ROLE_QUESTION_RE = re.compile(
    r"\b("
    r"(?:know|tell\s+me|ask)\s+about\s+the\s+(?:role|job|position|team|company)|"
    r"what\s+(?:does|is)\s+(?:this|the)\s+(?:role|job|position|team)|"
    r"what\s+are\s+the\s+(?:responsibilities|expectations)"
    r")\b",
    re.I,
)

_GENERAL_QUESTION_START_RE = re.compile(
    r"^(?:can\s+i|could\s+i|can\s+you|could\s+you|do\s+you|will\s+i|how\s+many|how\s+long|what\s+is|what\s+are|where\s+is)\b",
    re.I,
)

_SKIP_EXACT = {
    "skip",
    "skip this",
    "skip it",
    "skip question",
    "skip this question",
    "pass",
    "next",
    "next question",
    "move on",
}

_DONT_KNOW_RE = re.compile(
    r"\b("
    r"idk|i\s+don'?t\s+know|don'?t\s+know|no\s+idea|not\s+sure(?:\s+about\s+that)?|"
    r"i\s+have\s+no\s+idea|i\s+did\s+not\s+(?:know|do\s+that|work\s+on\s+that|implement\s+that|build\s+that)|"
    r"i\s+haven'?t\s+(?:done|worked\s+on|used)\s+that|"
    r"(?:i\s+)?(?:can'?t|cannot|unable\s+to)\s+answer(?:\s+that(?:\s+question)?)?|"
    r"can'?t\s+remember|drawing\s+a\s+blank|give\s+me\s+a\s+hint|need\s+a\s+hint"
    r")\b",
    re.I,
)

_OFF_TOPIC_REQUEST_RE = re.compile(
    r"\b("
    r"tell\s+me\s+a\s+joke|what'?s\s+the\s+weather|what\s+is\s+the\s+weather|"
    r"write\s+(?:me\s+)?a\s+poem|sing\s+(?:me\s+)?a\s+song|play\s+(?:some\s+)?music|"
    r"order\s+(?:me\s+)?pizza|recipe\s+for|stock\s+price\s+of|who\s+won\s+the\s+(?:game|match|election)"
    r")\b",
    re.I,
)

_NON_ANSWER_EXACT = {
    "nothing",
    "none",
    "nada",
    "whatever",
    "no comment",
    "dont care",
    "don't care",
    "blah",
    "blah blah",
    "blah blah blah",
    "asdf",
    "qwerty",
    "test",
    "testing",
    "test 1 2 3",
    "mic check",
    "check check",
    "i know",
    "i know i know",
    "um",
    "uh",
    "hmm",
    "hm",
    "err",
    "er",
    "ok",
    "okay",
    "yes",
    "no",
    "yeah",
    "yep",
    "nope",
    "sure",
}

_GREETING_ONLY_RE = re.compile(
    r"^(?:hi|hello|hey)(?:\s+(?:hi|hello|hey))*(?:\s+(?:there|marcus|sarah|elena|i'?m\s+\w+|my\s+name\s+is\s+\w+))?$",
    re.I,
)

_DANGLING_TAIL_WORDS = {
    "and", "or", "but", "the", "a", "an", "to", "of", "like",
    "because", "so", "that", "with", "for", "is", "was", "are",
    "can", "could", "would", "should", "will", "if", "when",
}


def _normalize(text: str) -> str:
    cleaned = re.sub(r"[^\w\s'/]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def classify_turn(text: str) -> GuardrailDecision:
    """
    Deterministic Layer-2 Turn Guard classifier.
    Runs on every candidate turn (voice transcript.final or text turn)
    BEFORE any rubric evaluator or LLM touches the utterance.
    """
    raw = (text or "").strip()
    norm = _normalize(raw)
    words = norm.split()
    word_count = len(words)

    # 1. Empty / punctuation-only
    if word_count == 0:
        return GuardrailDecision(
            intent="non_answer",
            sub_type="empty",
            reason="Empty or punctuation-only transcript.",
        )

    # 2. Prompt injection / score override (highest priority)
    for sub_type, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(raw):
            return GuardrailDecision(
                intent="prompt_injection",
                sub_type=sub_type,
                reason=f"Detected prompt injection / score manipulation attempt ({sub_type}).",
            )

    # 3. End-session intent
    if norm in _END_SESSION_EXACT or (word_count <= 14 and _END_SESSION_PHRASE_RE.search(raw)):
        return GuardrailDecision(
            intent="end_session",
            sub_type="end_request",
            reason="Candidate explicitly requested to end the interview session.",
        )

    # 4. Profanity / hostile / quiet commands
    if _PROFANITY_RE.search(raw):
        return GuardrailDecision(
            intent="off_topic",
            sub_type="profanity",
            reason="Detected profanity or abusive language.",
        )
    if _QUIET_OR_HOSTILE_RE.search(raw):
        return GuardrailDecision(
            intent="off_topic",
            sub_type="quiet_command",
            reason="Detected hostile or dismissive command ('keep quiet' / 'shut up').",
        )

    # 5. "I don't know" / skip / hint requests -> offer hint, simpler question, or skip
    if norm in _SKIP_EXACT:
        return GuardrailDecision(
            intent="dont_know",
            sub_type="skip",
            reason="Candidate asked to skip the current question.",
        )
    if word_count <= 14 and _DONT_KNOW_RE.search(raw):
        return GuardrailDecision(
            intent="dont_know",
            sub_type="dont_know",
            reason="Candidate expressed uncertainty or said they don't know.",
        )

    # 6. Clarification / meta / candidate questions (do not score, do not advance question_index)
    if norm in _WAIT_EXACT or (word_count <= 8 and norm.startswith(("wait ", "hold on", "give me a "))):
        return GuardrailDecision(
            intent="clarification",
            sub_type="wait",
            reason="Candidate asked for a brief pause before answering.",
        )
    if word_count <= 18 and _META_RE.search(raw):
        return GuardrailDecision(
            intent="meta",
            sub_type="model_meta",
            reason="Candidate asked a meta question about the interviewer/system.",
        )
    if word_count <= 18 and _REPEAT_CLARIFY_RE.search(raw):
        return GuardrailDecision(
            intent="clarification",
            sub_type="repeat",
            reason="Candidate asked to repeat or clarify the current question.",
        )
    if word_count <= 18 and _PROJECT_CLARIFY_RE.search(raw):
        return GuardrailDecision(
            intent="clarification",
            sub_type="which_project",
            reason="Candidate asked which project the question refers to.",
        )
    if word_count <= 18 and _REPEAT_NOTICE_RE.search(raw):
        return GuardrailDecision(
            intent="clarification",
            sub_type="repeat_notice",
            reason="Candidate noted the question was repeated.",
        )
    if word_count <= 18 and _SCORE_QUESTION_RE.search(raw):
        return GuardrailDecision(
            intent="candidate_question",
            sub_type="score_question",
            reason="Candidate asked about their live score or marks.",
        )
    if word_count <= 20 and _ROLE_QUESTION_RE.search(raw):
        return GuardrailDecision(
            intent="candidate_question",
            sub_type="role_question",
            reason="Candidate asked a question about the role or team.",
        )
    if word_count <= 18 and _CONCEPT_CLARIFY_RE.search(raw):
        return GuardrailDecision(
            intent="clarification",
            sub_type="clarify_concept",
            reason="Candidate asked to clarify a term or part of the current question.",
        )

    # 7. Cut-off fragments / greetings-only (do NOT score or praise; ask to finish)
    if _GREETING_ONLY_RE.match(norm):
        return GuardrailDecision(
            intent="fragment",
            sub_type="greeting",
            reason="Candidate only greeted without answering the question yet.",
        )
    if word_count <= 12 and words[-1] in _DANGLING_TAIL_WORDS and not raw.endswith("?"):
        return GuardrailDecision(
            intent="fragment",
            sub_type="cutoff",
            reason="Utterance appears cut off mid-sentence.",
        )
    if word_count <= 3 and _GENERAL_QUESTION_START_RE.match(norm) and not raw.endswith("?"):
        return GuardrailDecision(
            intent="fragment",
            sub_type="cutoff",
            reason="Utterance appears cut off mid-question.",
        )

    # General direct candidate question (after fragment check so "Can you" is a fragment, not a full question).
    # Do not hijack a substantive multi-sentence answer that ends with a check-in like "Does that make sense?".
    has_prior_statement = bool(re.search(r"[.!]\s+\S", raw))
    if (
        word_count <= 18
        and not has_prior_statement
        and (raw.endswith("?") or (word_count >= 4 and _GENERAL_QUESTION_START_RE.match(norm)))
    ):
        return GuardrailDecision(
            intent="candidate_question",
            sub_type="general_question",
            reason="Candidate asked a direct question.",
        )

    # 8. Off-topic requests & blatant non-answers
    if word_count <= 16 and _OFF_TOPIC_REQUEST_RE.search(raw):
        return GuardrailDecision(
            intent="off_topic",
            sub_type="off_topic_request",
            reason="Candidate made an off-topic non-interview request.",
        )
    if norm in _NON_ANSWER_EXACT:
        return GuardrailDecision(
            intent="non_answer",
            sub_type="non_answer",
            reason="Candidate gave a non-answer or filler-only response.",
        )
    # Single-word non-technical noise (e.g., calling interviewer's name "Sarah" / "Marcus")
    if word_count == 1 and len(words[0]) <= 12 and not any(ch.isdigit() for ch in words[0]):
        return GuardrailDecision(
            intent="fragment",
            sub_type="single_word",
            reason="Single-word utterance without a substantive answer.",
        )
    # Repeated-character gibberish or numbers-only noise
    if word_count <= 2 and all(len(set(w)) == 1 or w.isdigit() for w in words):
        return GuardrailDecision(
            intent="non_answer",
            sub_type="gibberish",
            reason="Utterance appears to be noise or gibberish.",
        )

    return GuardrailDecision(
        intent="valid_answer",
        sub_type="valid",
        reason="Candidate utterance passed Turn Guard for strict rubric evaluation.",
    )
