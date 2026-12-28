from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


RoundType = Literal["hr", "technical", "behavioral"]
RoleLevel = Literal["intern", "junior", "mid", "senior", "staff"]
TurnIntent = Literal[
    "valid_answer",
    "end_session",
    "clarification",
    "meta",
    "candidate_question",
    "dont_know",
    "fragment",
    "off_topic",
    "prompt_injection",
    "non_answer",
]
AdaptationType = Literal[
    "opening",
    "follow_up_probe",
    "clarification",
    "meta_clarification",
    "candidate_question_reply",
    "hint_or_simplify",
    "skip_question",
    "fragment_prompt",
    "challenge",
    "guardrail_redirect",
    "guardrail_termination",
    "round_transition",
    "closing",
]


class SkillCategories(BaseModel):
    languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    databases_and_infra: list[str] = Field(default_factory=list)
    concepts_and_domains: list[str] = Field(default_factory=list)
    all_skills: list[str] = Field(default_factory=list)


class ResumeProject(BaseModel):
    name: str
    description: str
    tech_stack: list[str] = Field(default_factory=list)
    impact: str = ""
    probe_topics: list[str] = Field(default_factory=list)


class WorkExperienceItem(BaseModel):
    company: str
    role: str
    duration: str = ""
    highlights: list[str] = Field(default_factory=list)
    deep_dive_areas: list[str] = Field(default_factory=list)


class JDAlignment(BaseModel):
    match_score: int = Field(default=75, ge=0, le=100)
    matched_skills: list[str] = Field(default_factory=list)
    missing_or_stretch_skills: list[str] = Field(default_factory=list)
    focus_areas: list[str] = Field(default_factory=list)
    tailored_strategy: str = ""


class CandidateProfile(BaseModel):
    id: str
    user_id: str = "dev-local"
    candidate_name: str = "Candidate"
    headline: str = ""
    summary: str = ""
    years_experience: float = 0.0
    raw_resume_text: str = ""
    target_role: str = "Software Engineer"
    role_level: RoleLevel = "mid"
    job_description: str = ""
    technical_skills: SkillCategories = Field(default_factory=SkillCategories)
    projects: list[ResumeProject] = Field(default_factory=list)
    work_experience: list[WorkExperienceItem] = Field(default_factory=list)
    areas_of_expertise: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    jd_alignment: JDAlignment = Field(default_factory=JDAlignment)
    created_at: str = Field(default_factory=utc_now_iso)

    @property
    def first_name(self) -> str:
        name = (self.candidate_name or "").strip()
        if not name or name.lower() == "candidate":
            return ""
        return name.split()[0]


class RoundConfig(BaseModel):
    round_type: RoundType
    title: str
    interviewer_name: str
    interviewer_role: str
    target_questions: int = 3
    focus_objectives: list[str] = Field(default_factory=list)
    questions_asked: int = 0
    follow_ups_asked: int = 0
    completed: bool = False


class DeliveryMetrics(BaseModel):
    word_count: int = 0
    sentence_count: int = 0
    filler_count: int = 0
    filler_words_found: list[str] = Field(default_factory=list)
    filler_rate_pct: float = 0.0
    hedge_count: int = 0
    structure_markers_count: int = 0
    quantified_impact_mentions: int = 0
    technical_terms_used: list[str] = Field(default_factory=list)
    response_depth: Literal["brief", "balanced", "detailed"] = "balanced"
    clarity_score: int = 75
    confidence_score: int = 75


class InterviewTurn(BaseModel):
    turn_id: str
    speaker: Literal["interviewer", "candidate"]
    round_type: RoundType
    interviewer_name: str = ""
    text: str
    heard_text: str | None = None
    interrupted: bool = False
    adaptation_type: AdaptationType | None = None
    adaptation_reason: str = ""
    topic_tag: str = ""
    delivery_metrics: DeliveryMetrics | None = None
    quick_eval: dict[str, int] | None = None
    turn_intent: TurnIntent | None = None
    invalid_answer: bool = False
    rubric_score: int | None = Field(default=None, ge=0, le=5)
    rubric_breakdown: dict[str, int] | None = None
    technical_accuracy: Literal[
        "accurate", "partially_accurate", "inaccurate", "not_applicable"
    ] | None = None
    evaluation_summary: str = ""
    probe_angle: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class DimensionEvaluation(BaseModel):
    dimension: str
    score: int = Field(ge=0, le=100)
    verdict: str
    summary: str
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class ImprovementRecommendation(BaseModel):
    area: str
    priority: Literal["High", "Medium", "Low"] = "High"
    observed_weakness: str
    actionable_recommendation: str
    practice_exercise: str
    example_upgrade: str = ""


class QuestionReviewItem(BaseModel):
    round_type: RoundType
    question: str
    candidate_answer_excerpt: str
    adaptation_triggered: str = ""
    score: int = Field(ge=0, le=100)
    what_worked: str
    how_to_improve: str


class RoundSummaryScore(BaseModel):
    round_type: RoundType
    title: str
    interviewer_name: str
    score: int = Field(ge=0, le=100)
    key_takeaway: str


class AssessmentReport(BaseModel):
    report_id: str
    interview_id: str
    candidate_name: str
    target_role: str
    overall_score: int = Field(ge=0, le=100)
    hiring_recommendation: Literal[
        "Strong Hire", "Hire", "Lean Hire", "Needs Preparation", "Not Enough Evidence"
    ]
    executive_summary: str
    communication_vs_knowledge_insight: str
    technical_knowledge: DimensionEvaluation
    communication_skills: DimensionEvaluation
    problem_solving: DimensionEvaluation
    confidence_and_delivery: DimensionEvaluation
    areas_of_improvement: list[ImprovementRecommendation] = Field(default_factory=list)
    round_summaries: list[RoundSummaryScore] = Field(default_factory=list)
    question_reviews: list[QuestionReviewItem] = Field(default_factory=list)
    speaking_analytics: dict[str, float | int | str] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utc_now_iso)


class InterviewSession(BaseModel):
    id: str
    user_id: str = "dev-local"
    profile_id: str
    profile: CandidateProfile
    status: Literal["ready", "in_progress", "completed"] = "ready"
    gateway_session_id: str | None = None
    rounds: list[RoundConfig] = Field(default_factory=list)
    current_round_index: int = 0
    turns: list[InterviewTurn] = Field(default_factory=list)
    covered_topics: list[str] = Field(default_factory=list)
    consecutive_followups_on_topic: int = 0
    clarification_attempts_on_current_q: int = 0
    evidence_count: int = 0
    asked_prompts: list[str] = Field(default_factory=list)
    interruption_count: int = 0
    warning_count: int = 0
    current_question: str = ""
    ended_reason: str = ""
    live_partial_transcript: str = ""
    report: AssessmentReport | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
