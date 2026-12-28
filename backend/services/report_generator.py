from __future__ import annotations

import uuid
from statistics import mean

from backend.models import (
    AssessmentReport,
    DimensionEvaluation,
    ImprovementRecommendation,
    InterviewSession,
    InterviewTurn,
    QuestionReviewItem,
    RoundSummaryScore,
)
from backend.services.llm_client import llm_service


def _verdict_label(score: int) -> str:
    if score >= 85:
        return "Exceptional"
    if score >= 75:
        return "Strong"
    if score >= 63:
        return "Developing"
    return "Needs Focus"


def _recommendation_from_score(
    score: int,
) -> str:
    if score >= 84:
        return "Strong Hire"
    if score >= 74:
        return "Hire"
    if score >= 62:
        return "Lean Hire"
    return "Needs Preparation"


_NON_QUESTION_ADAPTATIONS = {
    "closing",
    "meta_clarification",
    "candidate_question_reply",
    "fragment_prompt",
    "guardrail_redirect",
    "guardrail_termination",
}
_UNSCORED_INTENTS = {"end_session", "clarification", "meta", "candidate_question", "fragment"}


def _pair_questions_and_answers(
    turns: list[InterviewTurn],
) -> list[tuple[InterviewTurn, InterviewTurn]]:
    pairs: list[tuple[InterviewTurn, InterviewTurn]] = []
    last_q: InterviewTurn | None = None
    for t in turns:
        if t.speaker == "interviewer":
            if t.adaptation_type not in _NON_QUESTION_ADAPTATIONS:
                last_q = t
        elif t.speaker == "candidate" and last_q is not None:
            if t.turn_intent in _UNSCORED_INTENTS:
                continue
            pairs.append((last_q, t))
            if not t.invalid_answer:
                last_q = None
    return pairs


async def generate_assessment_report(session: InterviewSession) -> AssessmentReport:
    p = session.profile
    candidate_turns = [
        t
        for t in session.turns
        if t.speaker == "candidate"
        and t.quick_eval is not None
        and t.turn_intent not in _UNSCORED_INTENTS
    ]
    valid_turns = [t for t in candidate_turns if not t.invalid_answer]
    invalid_count = sum(1 for t in candidate_turns if t.invalid_answer)
    qa_pairs = _pair_questions_and_answers(session.turns)

    # Aggregate quantitative speaking & evaluation metrics (strict 0 fallback when no scored answers)
    tech_scores = [
        t.quick_eval["technical"] for t in candidate_turns if t.quick_eval
    ] or [0]
    comm_scores = [
        t.quick_eval["communication"] for t in candidate_turns if t.quick_eval
    ] or [0]
    prob_scores = [
        t.quick_eval["problem_solving"] for t in candidate_turns if t.quick_eval
    ] or [0]
    conf_scores = [
        t.quick_eval["confidence"] for t in candidate_turns if t.quick_eval
    ] or [0]

    total_words = sum(
        t.delivery_metrics.word_count for t in candidate_turns if t.delivery_metrics
    )
    total_fillers = sum(
        t.delivery_metrics.filler_count for t in candidate_turns if t.delivery_metrics
    )
    total_hedges = sum(
        t.delivery_metrics.hedge_count for t in candidate_turns if t.delivery_metrics
    )
    total_structure = sum(
        t.delivery_metrics.structure_markers_count
        for t in candidate_turns
        if t.delivery_metrics
    )
    total_impact = sum(
        t.delivery_metrics.quantified_impact_mentions
        for t in candidate_turns
        if t.delivery_metrics
    )
    all_tech_terms: list[str] = []
    all_filler_words: list[str] = []
    for t in candidate_turns:
        if t.delivery_metrics:
            for term in t.delivery_metrics.technical_terms_used:
                if term not in all_tech_terms:
                    all_tech_terms.append(term)
            for fw in t.delivery_metrics.filler_words_found:
                if fw not in all_filler_words:
                    all_filler_words.append(fw)

    avg_words = round(total_words / max(1, len(candidate_turns)), 1)
    overall_filler_pct = round((total_fillers / max(1, total_words)) * 100, 2)

    tech_score = int(round(mean(tech_scores)))
    comm_score = int(round(mean(comm_scores)))
    prob_score = int(round(mean(prob_scores)))
    conf_score = int(round(mean(conf_scores)))

    # Slight adjustment for frequent interruptions (only when score > 0)
    interruption_penalty = 5 if (session.interruption_count >= 3 and conf_score > 0) else 0
    if interruption_penalty:
        conf_score = max(0, conf_score - interruption_penalty)

    turn_overall_scores: list[float] = []
    for t in candidate_turns:
        if not t.quick_eval:
            continue
        t_conf = max(0, t.quick_eval["confidence"] - interruption_penalty)
        t_overall = (
            t.quick_eval["technical"] * 0.30
            + t.quick_eval["communication"] * 0.25
            + t.quick_eval["problem_solving"] * 0.25
            + t_conf * 0.20
        )
        if t.technical_accuracy == "inaccurate" and t.rubric_score is not None:
            t_overall = min(t_overall, float(t.rubric_score * 20))
        turn_overall_scores.append(t_overall)

    overall_score = int(round(mean(turn_overall_scores))) if turn_overall_scores else 0

    # Prevent a 1-turn incomplete interview from earning a high score or Strong Hire/Hire verdict
    limited_evidence_cap = len(valid_turns) == 1
    if limited_evidence_cap:
        overall_score = min(overall_score, 68)

    speaking_analytics: dict[str, float | int | str] = {
        "total_responses": len(candidate_turns),
        "valid_responses": len(valid_turns),
        "invalid_answers_count": invalid_count,
        "limited_evidence_capped": int(limited_evidence_cap),
        "guardrail_warnings": session.warning_count,
        "ended_reason": session.ended_reason or "completed",
        "total_words_spoken": total_words,
        "avg_words_per_response": avg_words,
        "filler_word_count": total_fillers,
        "filler_rate_pct": overall_filler_pct,
        "hedge_phrase_count": total_hedges,
        "structure_markers_used": total_structure,
        "quantified_metrics_cited": total_impact,
        "barge_in_interruptions": session.interruption_count,
    }

    # Optional LLM enrichment on top of real transcript + telemetry (only when valid answers exist)
    if llm_service.is_configured and valid_turns:
        transcript_lines: list[str] = []
        for t in session.turns:
            line = f"[{t.round_type.upper()}] {t.speaker.upper()} ({t.interviewer_name or p.candidate_name}): {t.text}"
            if t.speaker == "candidate" and t.rubric_score is not None:
                extras: list[str] = [f"rubric={t.rubric_score}/5"]
                if t.technical_accuracy:
                    extras.append(f"accuracy={t.technical_accuracy}")
                if t.evaluation_summary:
                    extras.append(f"note={t.evaluation_summary}")
                if t.probe_angle:
                    extras.append(f"gap={t.probe_angle}")
                line += f"  [{' | '.join(extras)}]"
            transcript_lines.append(line)
        transcript_dump = "\n".join(transcript_lines)
        projects_ctx = "; ".join(
            f"{pr.name} ({', '.join(pr.tech_stack[:4])}): {pr.description[:120]}"
            for pr in p.projects[:3]
        ) or "None listed"
        stretch_ctx = ", ".join(p.jd_alignment.missing_or_stretch_skills[:5]) or "None specified"

        llm_report = await llm_service.complete_json(
            system_prompt=(
                "You are a Staff Engineering hiring committee writing a rigorous, evidence-grounded coaching report "
                "from a mock technical interview transcript. "
                "STRICT RULES:\n"
                "- Cite specific technical claims, mechanisms, trade-offs, numbers, errors, or omissions from the candidate's actual answers.\n"
                "- NEVER write generic boilerplate (avoid vague lines like 'Addressed prompts directly' or 'Good foundational knowledge' without concrete evidence).\n"
                "- If the candidate made a technical inaccuracy or gave a shallow answer, state it candidly and show the exact stronger technical answer.\n"
                "- Calibrate feedback to the candidate's target role level.\n"
                "Return strict JSON with keys: executive_summary, communication_vs_knowledge_insight, "
                "technical_knowledge {summary, strengths[], gaps[], evidence[]}, "
                "communication_skills {summary, strengths[], gaps[], evidence[]}, "
                "problem_solving {summary, strengths[], gaps[], evidence[]}, "
                "confidence_and_delivery {summary, strengths[], gaps[], evidence[]}, "
                "question_reviews [{question_index (0-based int matching Q&A order), what_worked, how_to_improve}], "
                "areas_of_improvement [{area, priority ('High'|'Medium'|'Low'), observed_weakness, actionable_recommendation, practice_exercise, example_upgrade}]."
            ),
            user_prompt=(
                f"Candidate: {p.candidate_name} | Target Role: {p.role_level}-level {p.target_role}\n"
                f"Resume Skills: {', '.join(p.technical_skills.all_skills[:12])}\n"
                f"Projects: {projects_ctx}\n"
                f"JD Stretch Skills: {stretch_ctx}\n"
                f"Scores: overall={overall_score}, technical={tech_score}, communication={comm_score}, "
                f"problem_solving={prob_score}, confidence={conf_score}\n"
                f"Telemetry: {speaking_analytics}\n"
                f"Q&A Count: {len(qa_pairs)}\n\n"
                f"TRANSCRIPT:\n{transcript_dump[:12000]}"
            ),
            temperature=0.25,
            timeout=25.0,
        )
    else:
        llm_report = None

    # Build round summaries
    round_summaries: list[RoundSummaryScore] = []
    for r in session.rounds:
        r_turns = [
            t
            for t in candidate_turns
            if t.round_type == r.round_type and t.quick_eval
        ]
        r_valid = [t for t in r_turns if not t.invalid_answer]
        if r_valid:
            r_score = int(
                round(
                    mean(
                        (
                            t.quick_eval["technical"]
                            + t.quick_eval["communication"]
                            + t.quick_eval["problem_solving"]
                            + t.quick_eval["confidence"]
                        )
                        / 4
                        for t in r_turns
                        if t.quick_eval
                    )
                )
            )
            takeaway = (
                f"Answered {len(r_valid)} question(s) with {r.follow_ups_asked} follow-up probe(s); "
                f"{'strong technical specificity.' if r_score >= 75 else 'add deeper concrete mechanics and metrics.'}"
            )
        else:
            r_score = 0
            takeaway = "Not enough evidence — no substantive answers were recorded."
        round_summaries.append(
            RoundSummaryScore(
                round_type=r.round_type,
                title=r.title,
                interviewer_name=r.interviewer_name,
                score=r_score,
                key_takeaway=takeaway,
            )
        )

    # Question-by-question reviews (prefer LLM evidence-grounded reviews when available)
    llm_q_reviews: dict[int, dict] = {}
    if isinstance(llm_report, dict) and isinstance(llm_report.get("question_reviews"), list):
        for pos, item in enumerate(llm_report["question_reviews"]):
            if isinstance(item, dict):
                q_idx = item.get("question_index")
                target_idx = q_idx if isinstance(q_idx, int) and not isinstance(q_idx, bool) else pos
                llm_q_reviews[target_idx] = item

    question_reviews: list[QuestionReviewItem] = []
    for pair_idx, (q_turn, a_turn) in enumerate(qa_pairs):
        dm = a_turn.delivery_metrics
        qe = a_turn.quick_eval or {}
        q_score = int(round(mean(qe.values()))) if qe else 0
        if a_turn.technical_accuracy == "inaccurate" and a_turn.rubric_score is not None:
            q_score = min(q_score, a_turn.rubric_score * 20)
        worked_parts: list[str] = []
        improve_parts: list[str] = []

        llm_qr = llm_q_reviews.get(pair_idx, {})
        llm_worked = str(llm_qr.get("what_worked") or "").strip()
        llm_improve = str(llm_qr.get("how_to_improve") or "").strip()

        if a_turn.invalid_answer or q_score == 0:
            worked_parts.append("No valid, on-topic answer was recorded for this question (0/5).")
            improve_parts.append(
                "Provide a direct, concrete answer tied to the interview question and your own experience."
            )
        elif llm_worked and llm_improve:
            worked_parts.append(llm_worked)
            improve_parts.append(llm_improve)
        elif dm:
            if a_turn.evaluation_summary:
                worked_parts.append(a_turn.evaluation_summary)
            if dm.technical_terms_used:
                worked_parts.append(
                    f"Anchored explanation with concrete domain terms ({', '.join(dm.technical_terms_used[:3])})."
                )
            if dm.structure_markers_count >= 1:
                worked_parts.append("Used clear causal/sequential signposting.")
            if dm.quantified_impact_mentions >= 1:
                worked_parts.append("Backed claims with measurable impact/scale indicators.")
            if not worked_parts:
                worked_parts.append("Addressed the interviewer's prompt directly.")

            if a_turn.technical_accuracy == "inaccurate":
                improve_parts.append(
                    "Verify the core technical claim here—the explanation contained an inaccuracy that should be corrected."
                )
            if a_turn.probe_angle:
                improve_parts.append(f"Go deeper on: {a_turn.probe_angle}")
            if dm.word_count < 20 and not a_turn.probe_angle:
                improve_parts.append(
                    "Expand beyond a headline summary—walk through context, your specific technical decision, and the measurable result."
                )
            if dm.quantified_impact_mentions == 0:
                improve_parts.append(
                    "Quantify outcomes (e.g., latency delta, error reduction %, throughput, or team scope)."
                )
            if dm.filler_rate_pct > 4.0:
                improve_parts.append(
                    f"Replace verbal fillers ({', '.join(dm.filler_words_found[:3])}) with a silent 1-second pause."
                )
            if dm.structure_markers_count == 0 and not a_turn.probe_angle:
                improve_parts.append(
                    "Frame complex answers using Situation -> Trade-off -> Action -> Result."
                )
            if not improve_parts:
                improve_parts.append(
                    "Proactively mention one edge case or trade-off before the interviewer has to probe."
                )

        question_reviews.append(
            QuestionReviewItem(
                round_type=q_turn.round_type,
                question=q_turn.text,
                candidate_answer_excerpt=(
                    a_turn.text[:240] + ("..." if len(a_turn.text) > 240 else "")
                ),
                adaptation_triggered=q_turn.adaptation_type or "opening",
                score=q_score,
                what_worked=" ".join(worked_parts),
                how_to_improve=" ".join(improve_parts),
            )
        )

    # If no substantive answers were recorded, return an honest "Not Enough Evidence" scorecard (no overclaiming!)
    if not valid_turns:
        def _empty_dim(name: str) -> DimensionEvaluation:
            return DimensionEvaluation(
                dimension=name,
                score=0,
                verdict="Not enough evidence",
                summary="Not enough evidence from this session to evaluate this dimension.",
                strengths=[],
                gaps=["Answer at least two technical questions with concrete details to earn an evidence-based score."],
                evidence=[],
            )

        display_name = p.first_name or p.candidate_name
        report = AssessmentReport(
            report_id=f"rep-{uuid.uuid4().hex[:10]}",
            interview_id=session.id,
            candidate_name=p.candidate_name,
            target_role=p.target_role,
            overall_score=0,
            hiring_recommendation="Not Enough Evidence",
            executive_summary=(
                f"Not enough evidence to assess {display_name} for {p.role_level}-level {p.target_role} yet "
                f"(0 substantive answers recorded)."
            ),
            communication_vs_knowledge_insight=(
                "Not enough evidence to compare technical depth and spoken communication yet."
            ),
            technical_knowledge=_empty_dim("Technical Knowledge"),
            communication_skills=_empty_dim("Communication Skills"),
            problem_solving=_empty_dim("Problem-Solving"),
            confidence_and_delivery=_empty_dim("Confidence & Delivery"),
            areas_of_improvement=[],
            round_summaries=round_summaries,
            question_reviews=question_reviews,
            speaking_analytics=speaking_analytics,
        )
        session.report = report
        return report

    # Construct the 4 core dimensions (combining LLM insights if available with deterministic telemetry)
    def _llm_dim(key: str) -> dict:
        if isinstance(llm_report, dict) and isinstance(llm_report.get(key), dict):
            return llm_report[key]
        return {}

    llm_tech = _llm_dim("technical_knowledge")
    llm_comm = _llm_dim("communication_skills")
    llm_prob = _llm_dim("problem_solving")
    llm_conf = _llm_dim("confidence_and_delivery")

    evidence_quotes = [
        f'"{t.text[:140]}{"..." if len(t.text) > 140 else ""}"'
        for t in valid_turns[:3]
    ]

    tech_eval = DimensionEvaluation(
        dimension="Technical Knowledge",
        score=tech_score,
        verdict=_verdict_label(tech_score),
        summary=(
            llm_tech.get("summary")
            or (
                f"Referenced {len(all_tech_terms)} resume/domain technologies ({', '.join(all_tech_terms[:5]) or 'core engineering concepts'}) "
                f"across {len(candidate_turns)} turns. "
                + (
                    "Demonstrated solid production grounding when discussing system components."
                    if tech_score >= 74
                    else "High-level familiarity is clear, though answers benefit from deeper low-level mechanics and trade-off justification."
                )
            )
        ),
        strengths=llm_tech.get("strengths")
        or [
            f"Connected answers to real stack components ({', '.join(all_tech_terms[:4]) or 'core stack'})."
            if all_tech_terms
            else f"Maintained alignment with {p.target_role} responsibilities.",
            "Handled adaptive technical follow-ups constructively without losing context.",
        ],
        gaps=llm_tech.get("gaps")
        or [
            f"Explicitly bridge JD stretch areas ({', '.join(p.jd_alignment.missing_or_stretch_skills[:3]) or 'tail-latency & failure modes'}).",
            "State concrete architectural alternatives you rejected and why.",
        ],
        evidence=llm_tech.get("evidence")
        or evidence_quotes[:2],
    )

    comm_eval = DimensionEvaluation(
        dimension="Communication Skills",
        score=comm_score,
        verdict=_verdict_label(comm_score),
        summary=(
            llm_comm.get("summary")
            or (
                f"Averaged {avg_words} words per response with {total_structure} structural signposts "
                f"and {total_impact} quantified outcome references. "
                + (
                    "Explanations were coherent, structured, and easy for an interviewer to follow."
                    if comm_score >= 74
                    else "Ideas are sound, but leading with a crisp top-line thesis before diving into details will sharpen clarity."
                )
            )
        ),
        strengths=llm_comm.get("strengths")
        or [
            "Addressed interviewer prompts directly without drifting off-topic.",
            f"Used {total_structure} logical transitions/signposts to organize multi-part thoughts."
            if total_structure > 0
            else "Kept spoken sentences conversational and natural.",
        ],
        gaps=llm_comm.get("gaps")
        or (
            ["Expand brief answers (< 25 words) with concrete context and measurable outcomes."]
            if avg_words < 30
            else ["Open answers with a 1-sentence headline before unpacking implementation details."]
        ),
        evidence=llm_comm.get("evidence")
        or evidence_quotes[:2],
    )

    prob_eval = DimensionEvaluation(
        dimension="Problem-Solving",
        score=prob_score,
        verdict=_verdict_label(prob_score),
        summary=(
            llm_prob.get("summary")
            or (
                "Evaluated how systematically hypotheses, constraints, trade-offs, and edge cases were reasoned through under dynamic follow-ups. "
                + (
                    "Showed structured engineering judgment and causal reasoning."
                    if prob_score >= 74
                    else "Surface your diagnostic framework out loud—state constraints first, compare two options, then justify your pick."
                )
            )
        ),
        strengths=llm_prob.get("strengths")
        or [
            "Adapted smoothly when the interviewer shifted from happy-path design to stress scenarios.",
            "Grounded problem-solving steps in practical engineering experience.",
        ],
        gaps=llm_prob.get("gaps")
        or [
            "Proactively call out failure modes, observability metrics, and rollback plans before prompted.",
            "Quantify constraints (latency budgets, consistency guarantees, blast radius) early in the answer.",
        ],
        evidence=llm_prob.get("evidence")
        or evidence_quotes[-2:],
    )

    conf_eval = DimensionEvaluation(
        dimension="Confidence & Delivery",
        score=conf_score,
        verdict=_verdict_label(conf_score),
        summary=(
            llm_conf.get("summary")
            or (
                f"Recorded a {overall_filler_pct}% filler-word rate ({total_fillers} fillers), "
                f"{total_hedges} hedging phrases, and {session.interruption_count} barge-in interruption(s). "
                + (
                    "Delivery came across composed, decisive, and ownership-oriented."
                    if conf_score >= 74
                    else "Reducing tentative qualifiers ('maybe', 'sort of', 'I guess') and owning 'I drove' vs. 'we did' will elevate executive presence."
                )
            )
        ),
        strengths=llm_conf.get("strengths")
        or [
            f"Maintained a controlled {overall_filler_pct}% filler-word ratio under real-time questioning."
            if overall_filler_pct <= 4.0
            else "Stayed engaged across multi-round transitions.",
            "Maintained steady conversational turn-taking with the interview panel.",
        ],
        gaps=llm_conf.get("gaps")
        or [
            f"Trim verbal fillers ({', '.join(all_filler_words[:4]) or 'um, like, basically'}) by pausing silently before answering.",
            "Replace tentative phrasing ('I think maybe we tried...') with active ownership ('I designed and validated...').",
        ],
        evidence=[
            f"Avg response length: {avg_words} words | Filler rate: {overall_filler_pct}% | Hedge count: {total_hedges} | Barge-ins: {session.interruption_count}"
        ],
    )

    # Actionable Areas of Improvement
    improvements: list[ImprovementRecommendation] = []
    if llm_report and isinstance(llm_report.get("areas_of_improvement"), list):
        for item in llm_report["areas_of_improvement"][:4]:
            try:
                improvements.append(ImprovementRecommendation(**item))
            except Exception:
                pass

    if not improvements:
        if total_impact < max(2, len(candidate_turns) // 2):
            improvements.append(
                ImprovementRecommendation(
                    area="Quantifying Engineering Impact",
                    priority="High",
                    observed_weakness=(
                        f"Only {total_impact} quantified metric indicator(s) appeared across {len(candidate_turns)} responses."
                    ),
                    actionable_recommendation=(
                        "Anchor every project walkthrough with at least one concrete before/after metric (p95 latency, throughput, error rate, or engineering hours saved)."
                    ),
                    practice_exercise=(
                        f"Write a 2-sentence 'Impact Card' for {p.projects[0].name if p.projects else 'your top resume project'} containing 2 hard numbers and practice speaking it in under 20 seconds."
                    ),
                    example_upgrade=(
                        "Instead of: 'We optimized the API and made it much faster.' -> Say: 'I redesigned our query caching layer in Redis, cutting p95 API latency from 420ms to 85ms at 3,000 requests per second.'"
                    ),
                )
            )
        if total_structure < len(candidate_turns):
            improvements.append(
                ImprovementRecommendation(
                    area="Top-Down Answer Structuring (Headline -> Mechanism -> Trade-off)",
                    priority="High",
                    observed_weakness=(
                        "Several responses jumped straight into implementation details without framing the core constraint or trade-off first."
                    ),
                    actionable_recommendation=(
                        "Lead technical answers with a 1-sentence headline, then enumerate 2-3 key decisions using explicit signposts ('First...', 'The core trade-off was...', 'As a result...')."
                    ),
                    practice_exercise=(
                        "Record a 60-second answer on your hardest bug; verify your first sentence states the root cause and business impact."
                    ),
                    example_upgrade=(
                        "Start with: 'There were two competing constraints—strict ordering and sub-100ms latency—so I chose partitioned queues over a global lock. First...'"
                    ),
                )
            )
        if overall_filler_pct > 2.5 or total_hedges > 1:
            improvements.append(
                ImprovementRecommendation(
                    area="Vocal Poise & Ownership Language",
                    priority="Medium",
                    observed_weakness=(
                        f"Detected {total_fillers} filler word(s) ({overall_filler_pct}%) and {total_hedges} hedging qualifier(s) that soften technical authority."
                    ),
                    actionable_recommendation=(
                        "Take a deliberate 1-second breath after the interviewer finishes speaking, and use first-person singular ('I architected', 'I benchmarked') for work you personally owned."
                    ),
                    practice_exercise=(
                        "Practice answering 3 rapid-fire follow-up questions while consciously pausing silently whenever tempted to say 'um', 'basically', or 'sort of'."
                    ),
                    example_upgrade=(
                        "Instead of: 'Um, we sort of tried adding retries...' -> Say: 'I implemented exponential backoff with jitter to prevent thundering-herd retries.'"
                    ),
                )
            )
        if p.jd_alignment.missing_or_stretch_skills:
            stretch_str = ", ".join(p.jd_alignment.missing_or_stretch_skills[:3])
            improvements.append(
                ImprovementRecommendation(
                    area=f"Bridging Target JD Stretch Skills ({stretch_str})",
                    priority="Medium",
                    observed_weakness=(
                        f"Target role ({p.target_role}) emphasizes {stretch_str}, which had lighter explicit coverage in your spoken examples."
                    ),
                    actionable_recommendation=(
                        f"Prepare transferable architecture analogies connecting your {', '.join(p.technical_skills.all_skills[:2]) or 'existing'} experience directly to {stretch_str}."
                    ),
                    practice_exercise=(
                        f"Draft one concrete design walkthrough showing how you would integrate {p.jd_alignment.missing_or_stretch_skills[0]} into {p.projects[0].name if p.projects else 'your recent service'}."
                    ),
                    example_upgrade=(
                        f"'While our production stack used {p.technical_skills.all_skills[0] if p.technical_skills.all_skills else 'our existing tooling'}, the partitioning and backpressure guarantees map directly to {p.jd_alignment.missing_or_stretch_skills[0]}...'"
                    ),
                )
            )

    gap_delta = tech_score - comm_score
    if gap_delta >= 8:
        comm_vs_know = (
            f"Your underlying technical familiarity ({tech_score}/100) outpaces how clearly it lands out loud ({comm_score}/100). "
            "You know the material, but concise top-down framing and quantified outcomes will ensure interviewers give you full credit for your engineering depth."
        )
    elif gap_delta <= -8:
        comm_vs_know = (
            f"Your spoken articulation and composure ({comm_score}/100) are strong assets that outpace the technical specificity surfaced so far ({tech_score}/100). "
            "Pair your polished delivery with deeper low-level mechanisms, failure modes, and hard metrics to excel in senior technical loops."
        )
    else:
        comm_vs_know = (
            f"Your technical depth ({tech_score}/100) and spoken communication ({comm_score}/100) are well balanced. "
            "Sharpening proactive trade-off discussion and quantifying impact will push you into the top tier of candidates."
        )

    hiring_rec = _recommendation_from_score(overall_score)
    if limited_evidence_cap and hiring_rec in ("Strong Hire", "Hire"):
        hiring_rec = "Lean Hire"

    llm_exec = (llm_report or {}).get("executive_summary")
    fallback_exec = (
        f"{p.candidate_name} completed {len(candidate_turns)} interactive turn(s) for the {p.target_role} simulation, "
        f"earning an overall readiness score of {overall_score}/100 ({hiring_rec}). "
        f"In this technical assessment, the interviewer observed {tech_eval.verdict.lower()} technical grounding "
        f"and {comm_eval.verdict.lower()} verbal structure."
    )
    if limited_evidence_cap:
        fallback_exec += (
            " Score and recommendation are capped due to limited evidence "
            "(only 1 substantive answer recorded)."
        )
    exec_summary = llm_exec or fallback_exec

    report = AssessmentReport(
        report_id=f"rep-{uuid.uuid4().hex[:10]}",
        interview_id=session.id,
        candidate_name=p.candidate_name,
        target_role=p.target_role,
        overall_score=overall_score,
        hiring_recommendation=hiring_rec,  # type: ignore[arg-type]
        executive_summary=exec_summary,
        communication_vs_knowledge_insight=(
            (llm_report or {}).get("communication_vs_knowledge_insight") or comm_vs_know
        ),
        technical_knowledge=tech_eval,
        communication_skills=comm_eval,
        problem_solving=prob_eval,
        confidence_and_delivery=conf_eval,
        areas_of_improvement=improvements,
        round_summaries=round_summaries,
        question_reviews=question_reviews,
        speaking_analytics=speaking_analytics,
    )
    session.report = report
    return report
