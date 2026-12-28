from __future__ import annotations

import io
import logging
import re
import uuid
from pypdf import PdfReader
from docx import Document

from backend.models import (
    CandidateProfile,
    JDAlignment,
    ResumeProject,
    RoleLevel,
    SkillCategories,
    WorkExperienceItem,
)
from backend.services.llm_client import llm_service

logger = logging.getLogger(__name__)


class ResumeValidationError(ValueError):
    """Raised when required resume fields cannot be extracted."""

    def __init__(self, message: str, missing_fields: list[str]) -> None:
        super().__init__(message)
        self.missing_fields = missing_fields


_MONTH_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

_LEADING_BULLET_GLYPH_RE = re.compile(r"(?m)^[\t ]*[\x80-\x9f\uf000-\uf8ff•●◦▪▸‣⁃]+[\t ]*")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\uf000-\uf8ff]+")

_BULLET_ACTION_VERBS = {
    "built",
    "designed",
    "implemented",
    "developed",
    "architected",
    "engineered",
    "created",
    "integrated",
    "traced",
    "enforced",
    "reduced",
    "improved",
    "configured",
    "deployed",
    "led",
    "managed",
    "optimized",
    "added",
    "extracted",
    "automated",
    "streamlined",
    "migrated",
    "scaled",
    "achieved",
    "delivered",
}


_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n[\s\S]*?\n---\s*(?:\n|$)")


def _normalize_resume_text(text: str) -> str:
    """Strip YAML frontmatter, replace PDF private-use/C1 bullet glyphs with '- ', and strip control characters."""
    cleaned = _YAML_FRONTMATTER_RE.sub("", text or "")
    normalized = _LEADING_BULLET_GLYPH_RE.sub("- ", cleaned)
    return _CONTROL_CHARS_RE.sub("", normalized)


def _is_project_bullet_or_continuation(line: str) -> bool:
    """Return True when a line looks like a bullet point or wrapped continuation, not a title."""
    cleaned = _CONTROL_CHARS_RE.sub("", line or "").strip()
    if not cleaned:
        return True
    if line.lstrip()[:1] in ("-", "*", "•") or bool(re.match(r"^[\x80-\x9f\uf000-\uf8ff]", line.lstrip())):
        return True
    if cleaned[0].islower():
        return True
    words = cleaned.split()
    if cleaned.endswith(".") and len(words) >= 4:
        return True
    first_word = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", words[0]).lower() if words else ""
    return first_word in _BULLET_ACTION_VERBS and len(words) >= 5


def _clean_project_title(raw: str) -> str:
    """Strip control chars, markdown links/emphasis, link labels like (Github), (Demo), URLs, and trailing dates."""
    title = _CONTROL_CHARS_RE.sub("", raw or "")
    title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title)
    title = re.sub(r"[*_`]+", "", title)
    title = re.sub(r"^[#*\-•]+\s*", "", title).strip()
    title = title.split("|")[0].split("—")[0].strip()
    title = re.sub(r"https?://\S+", "", title)
    # Remove parenthetical/bracketed link badges like (Github), ( Demo), [Live], [Code]
    title = re.sub(
        r"[\(\[]\s*(?:github|git|demo|live|link|repo|code|video|website|source|deployed)\s*[\)\]]",
        "",
        title,
        flags=re.I,
    )
    # Remove trailing date ranges or month+year like "November 2026", "Aug 2025 - Present", "2024"
    title = re.sub(
        rf"\s*(?:[-–]\s*)?{_MONTH_RE}\.?\s+20\d{{2}}(?:\s*[-–]\s*(?:{_MONTH_RE}\.?\s+20\d{{2}}|present|current))?\s*$",
        "",
        title,
        flags=re.I,
    )
    title = re.sub(r"\s*\(?\b20\d{2}\s*(?:[-–]\s*(?:20\d{2}|present|current))?\)?\s*$", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip(" -–:,;")
    return title


def sanitize_profile_projects(profile: CandidateProfile) -> bool:
    """Clean project titles, merge bogus bullet-as-project rows, and strip control chars."""
    changed = False
    cleaned_projects: list[ResumeProject] = []
    for pr in profile.projects:
        raw_name = pr.name or ""
        if _is_project_bullet_or_continuation(raw_name):
            bullet_text = _CONTROL_CHARS_RE.sub("", raw_name).strip(" -*•\t")
            if cleaned_projects and bullet_text:
                prev = cleaned_projects[-1]
                prev.description = f"{prev.description} {bullet_text}".strip()[:360]
            changed = True
            continue
        clean_title = _clean_project_title(raw_name)
        clean_desc = _CONTROL_CHARS_RE.sub("", pr.description or "").strip()
        if clean_title != raw_name or clean_desc != (pr.description or ""):
            pr.name = clean_title or raw_name
            pr.description = clean_desc
            changed = True
        if pr.name:
            cleaned_projects.append(pr)

    if cleaned_projects != profile.projects:
        profile.projects = cleaned_projects[:4]
        changed = True

    top_proj = profile.projects[0].name if profile.projects else ""
    new_focus = []
    for area in profile.jd_alignment.focus_areas:
        cleaned_area = _CONTROL_CHARS_RE.sub("", area).strip()
        if cleaned_area != area:
            changed = True
        new_focus.append(cleaned_area)
    profile.jd_alignment.focus_areas = new_focus

    cleaned_strat = _CONTROL_CHARS_RE.sub("", profile.jd_alignment.tailored_strategy).strip()
    if cleaned_strat != profile.jd_alignment.tailored_strategy:
        profile.jd_alignment.tailored_strategy = cleaned_strat
        changed = True
    if top_proj and "{" not in profile.jd_alignment.tailored_strategy and _CONTROL_CHARS_RE.search(profile.summary):
        profile.summary = _CONTROL_CHARS_RE.sub("", profile.summary).strip()
        changed = True
    return changed


LANGUAGE_CATALOG = {
    "python": "Python",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "sql": "SQL",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "ruby": "Ruby",
}

FRAMEWORK_CATALOG = {
    "react": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "express": "Express",
    "spring boot": "Spring Boot",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "graphql": "GraphQL",
    "grpc": "gRPC",
    "webrtc": "WebRTC",
    "tailwind": "Tailwind CSS",
}

INFRA_CATALOG = {
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "redis": "Redis",
    "mongodb": "MongoDB",
    "kafka": "Kafka",
    "rabbitmq": "RabbitMQ",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "terraform": "Terraform",
    "elasticsearch": "Elasticsearch",
    "prometheus": "Prometheus",
    "ci/cd": "CI/CD",
    "github actions": "GitHub Actions",
}

CONCEPT_CATALOG = {
    "microservices": "Microservices Architecture",
    "distributed systems": "Distributed Systems",
    "system design": "System Design",
    "machine learning": "Machine Learning",
    "rag": "Retrieval-Augmented Generation (RAG)",
    "llm": "Large Language Models",
    "multi-agent": "Multi-Agent Systems",
    "event-driven": "Event-Driven Architecture",
    "real-time": "Real-Time Streaming",
    "observability": "Observability & Telemetry",
    "caching": "Caching Strategies",
    "security": "Application Security",
    "oauth": "OAuth / Authentication",
}


def extract_text_from_upload(filename: str, content: bytes) -> str:
    if not content:
        raise ValueError("Uploaded file is empty")
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted PDF file: {exc}") from exc
        if getattr(reader, "is_encrypted", False):
            raise ValueError("Encrypted PDF resumes are not supported; please upload an unencrypted PDF or DOCX.")
        pages = [page.extract_text() or "" for page in reader.pages]
        return _normalize_resume_text("\n".join(pages)).strip()
    if lower.endswith(".docx"):
        try:
            doc = Document(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted DOCX file: {exc}") from exc
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        chunks: list[str] = []
        # Traverse paragraphs and tables in document order so project/experience
        # accomplishments inside tables stay anchored to their headings.
        for child in doc.element.body.iterchildren():
            if child.tag.endswith("}p"):
                p = Paragraph(child, doc)
                if p.text and p.text.strip():
                    chunks.append(p.text.strip())
            elif child.tag.endswith("}tbl"):
                table = Table(child, doc)
                for row in table.rows:
                    seen_cells: set[int] = set()
                    row_parts: list[str] = []
                    for cell in row.cells:
                        cell_id = id(cell._tc)
                        if cell_id in seen_cells:
                            continue
                        seen_cells.add(cell_id)
                        cell_text = "\n".join(
                            p.text.strip() for p in cell.paragraphs if p.text and p.text.strip()
                        )
                        if cell_text:
                            row_parts.append(cell_text)
                    if row_parts:
                        chunks.append("\n".join(row_parts))
        return _normalize_resume_text("\n".join(chunks)).strip()
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = content.decode("latin-1", errors="ignore")
    return _normalize_resume_text(decoded).strip()


def _detect_skills_in_text(text: str) -> SkillCategories:
    lowered = text.lower()

    def scan(catalog: dict[str, str]) -> list[str]:
        found: list[str] = []
        for token, canonical in catalog.items():
            pattern = rf"(?<![\w#+]){re.escape(token)}(?![\w#+])"
            if re.search(pattern, lowered) and canonical not in found:
                found.append(canonical)
        return found

    langs = scan(LANGUAGE_CATALOG)
    fws = scan(FRAMEWORK_CATALOG)
    infra = scan(INFRA_CATALOG)
    concepts = scan(CONCEPT_CATALOG)
    all_skills = list(dict.fromkeys([*langs, *fws, *infra, *concepts]))
    return SkillCategories(
        languages=langs,
        frameworks=fws,
        databases_and_infra=infra,
        concepts_and_domains=concepts,
        all_skills=all_skills,
    )


def _extract_name_and_years(resume_text: str) -> tuple[str, float]:
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    candidate_name = "Candidate"
    for ln in lines[:5]:
        cleaned = re.sub(r"[#*_|]", "", ln).strip()
        if (
            2 <= len(cleaned.split()) <= 4
            and "@" not in cleaned
            and ":" not in cleaned
            and not any(ch.isdigit() for ch in cleaned)
            and len(cleaned) <= 45
        ):
            candidate_name = cleaned
            break

    years = 0.0
    yr_match = re.search(
        r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w\s/-]{0,25})?experience\b",
        resume_text,
        re.I,
    ) or re.search(
        r"(\d+(?:\.\d+)?)\+?\s*yrs?\b",
        resume_text,
        re.I,
    )
    if yr_match:
        parsed_years = float(yr_match.group(1))
        if 0.0 <= parsed_years <= 50.0:
            years = parsed_years
    return candidate_name, years


def _extract_sections(resume_text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"header": [], "experience": [], "projects": [], "other": []}
    current = "header"
    for raw_line in _normalize_resume_text(resume_text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = re.sub(r"[^a-z\s]", "", line.lower()).strip()
        if low in {
            "experience",
            "work experience",
            "professional experience",
            "employment",
            "career history",
            "work history",
        }:
            current = "experience"
            continue
        if low in {
            "projects",
            "key projects",
            "selected projects",
            "technical projects",
            "personal projects",
            "academic projects",
        }:
            current = "projects"
            continue
        if low in {
            "education",
            "skills",
            "technical skills",
            "core competencies",
            "certifications",
            "summary",
            "professional summary",
        }:
            current = "other"
            continue
        sections[current].append(line)
    return sections


def _heuristic_projects_and_experience(
    resume_text: str, skills: SkillCategories
) -> tuple[list[ResumeProject], list[WorkExperienceItem]]:
    sections = _extract_sections(resume_text)
    projects: list[ResumeProject] = []
    work_items: list[WorkExperienceItem] = []

    # Parse projects
    proj_lines = sections["projects"]
    current_proj_name = ""
    current_proj_desc: list[str] = []
    for line in proj_lines:
        is_bullet = _is_project_bullet_or_continuation(line)
        if not is_bullet and len(line) < 110:
            if current_proj_name:
                cleaned_title = _clean_project_title(current_proj_name)
                if cleaned_title:
                    joined = " ".join(current_proj_desc) or cleaned_title
                    p_skills = _detect_skills_in_text(f"{cleaned_title} {joined}").all_skills
                    projects.append(
                        ResumeProject(
                            name=cleaned_title,
                            description=joined[:280],
                            tech_stack=p_skills[:6] or skills.all_skills[:4],
                            impact=current_proj_desc[0] if current_proj_desc else "",
                            probe_topics=[
                                "Architecture trade-offs and scaling bottlenecks",
                                "Failure modes and debugging",
                            ],
                        )
                    )
            current_proj_name = line.strip()
            current_proj_desc = []
        else:
            current_proj_desc.append(re.sub(r"^[-*•]\s*", "", line))
    if current_proj_name:
        cleaned_title = _clean_project_title(current_proj_name)
        if cleaned_title:
            joined = " ".join(current_proj_desc) or cleaned_title
            p_skills = _detect_skills_in_text(f"{cleaned_title} {joined}").all_skills
            projects.append(
                ResumeProject(
                    name=cleaned_title,
                    description=joined[:280],
                    tech_stack=p_skills[:6] or skills.all_skills[:4],
                    impact=current_proj_desc[0] if current_proj_desc else "",
                    probe_topics=[
                        "Data flow design and latency bottlenecks",
                        "Testing strategy and edge-case handling",
                    ],
                )
            )

    # Parse experience (never invent placeholder companies like "Recent Organization" or "Previous Team")
    exp_lines = sections["experience"]
    cur_header = ""
    cur_bullets: list[str] = []
    for line in exp_lines:
        is_bullet = line.startswith(("-", "*", "•"))
        if not is_bullet and len(line) < 110:
            if cur_header:
                parts = [p.strip() for p in re.split(r"\||—| - | at | @ ", cur_header) if p.strip()]
                role = parts[0] if parts else cur_header
                company = parts[1] if len(parts) > 1 else ""
                duration = parts[2] if len(parts) > 2 else ""
                if role and company:
                    work_items.append(
                        WorkExperienceItem(
                            company=company,
                            role=role,
                            duration=duration,
                            highlights=cur_bullets[:4],
                            deep_dive_areas=[
                                f"Technical ownership as {role} at {company}",
                                "System reliability and trade-offs",
                            ],
                        )
                    )
            cur_header = re.sub(r"^[#*]+\s*", "", line).strip()
            cur_bullets = []
        else:
            cur_bullets.append(re.sub(r"^[-*•]\s*", "", line))
    if cur_header:
        parts = [p.strip() for p in re.split(r"\||—| - | at | @ ", cur_header) if p.strip()]
        role = parts[0] if parts else cur_header
        company = parts[1] if len(parts) > 1 else ""
        duration = parts[2] if len(parts) > 2 else ""
        if role and company:
            work_items.append(
                WorkExperienceItem(
                    company=company,
                    role=role,
                    duration=duration,
                    highlights=cur_bullets[:4],
                    deep_dive_areas=[
                        f"Architectural decisions made at {company}",
                        "Measurable engineering impact and trade-offs",
                    ],
                )
            )

    return projects[:4], work_items[:4]


async def analyze_resume_and_jd(
    resume_text: str,
    target_role: str,
    job_description: str,
    role_level: RoleLevel = "mid",
) -> CandidateProfile:
    profile_id = f"prof-{uuid.uuid4().hex[:10]}"
    target_role = target_role.strip() or "Software Engineer"
    resume_text = _normalize_resume_text(resume_text)

    if llm_service.is_configured:
        llm_json = await llm_service.complete_json(
            system_prompt=(
                "You are an expert Technical Recruiter and Engineering Interviewer. "
                "Analyze the candidate's resume alongside the target role, role level, and job description. "
                "NEVER invent placeholder companies like 'Recent Organization' or fake projects. "
                "Leave work_experience or projects as [] if not present in the resume. "
                "Strip link labels like (Github) or (Demo) and dates from project names. "
                "Return strict JSON matching this schema:\n"
                "{\n"
                '  "candidate_name": "string",\n'
                '  "headline": "string",\n'
                '  "summary": "2-sentence overview",\n'
                '  "years_experience": number,\n'
                '  "technical_skills": {\n'
                '    "languages": ["..."],\n'
                '    "frameworks": ["..."],\n'
                '    "databases_and_infra": ["..."],\n'
                '    "concepts_and_domains": ["..."],\n'
                '    "all_skills": ["..."]\n'
                "  },\n"
                '  "projects": [{"name": "...", "description": "...", "tech_stack": ["..."], "impact": "...", "probe_topics": ["..."]}],\n'
                '  "work_experience": [{"company": "...", "role": "...", "duration": "...", "highlights": ["..."], "deep_dive_areas": ["..."]}],\n'
                '  "areas_of_expertise": ["..."],\n'
                '  "jd_alignment": {\n'
                '    "match_score": 0-100,\n'
                '    "matched_skills": ["..."],\n'
                '    "missing_or_stretch_skills": ["..."],\n'
                '    "focus_areas": ["..."],\n'
                '    "tailored_strategy": "string"\n'
                "  }\n"
                "}"
            ),
            user_prompt=(
                f"TARGET ROLE: {target_role} (Level: {role_level})\n\n"
                f"JOB DESCRIPTION:\n{job_description or f'Standard {role_level}-level engineering expectations.'}\n\n"
                f"CANDIDATE RESUME:\n{resume_text[:12000]}"
            ),
        )
        if llm_json:
            try:
                clean_llm = {k: v for k, v in llm_json.items() if v is not None}
                # Never let LLM keys overwrite server-controlled fields
                for reserved in ("id", "raw_resume_text", "target_role", "role_level", "job_description"):
                    clean_llm.pop(reserved, None)
                prof = CandidateProfile(
                    id=profile_id,
                    raw_resume_text=resume_text,
                    target_role=target_role,
                    role_level=role_level,
                    job_description=job_description,
                    **clean_llm,
                )
                if not prof.technical_skills.all_skills:
                    prof.technical_skills.all_skills = list(
                        dict.fromkeys(
                            [
                                *prof.technical_skills.languages,
                                *prof.technical_skills.frameworks,
                                *prof.technical_skills.databases_and_infra,
                                *prof.technical_skills.concepts_and_domains,
                            ]
                        )
                    )
                sanitize_profile_projects(prof)
                if (
                    not prof.technical_skills.all_skills
                    and not prof.projects
                    and not prof.work_experience
                ):
                    missing = ["technical_skills", "projects", "work_experience"]
                    raise ResumeValidationError(
                        "Could not extract technical skills, projects, or work experience from your resume. "
                        "Please include a Skills, Projects, or Experience section.",
                        missing_fields=missing,
                    )
                return prof
            except ResumeValidationError:
                raise
            except Exception as exc:
                invalid_fields: list[str] = []
                errors_fn = getattr(exc, "errors", None)
                if callable(errors_fn):
                    for err in errors_fn():
                        if isinstance(err, dict) and err.get("loc"):
                            invalid_fields.append(".".join(str(p) for p in err["loc"]))
                logger.warning(
                    "LLM resume profile validation failed (%s, fields=%s); falling back to local parser",
                    type(exc).__name__,
                    invalid_fields or ["unknown"],
                )

    # Deterministic, strict local extraction (no fabricated jobs or projects)
    candidate_name, years = _extract_name_and_years(resume_text)
    resume_skills = _detect_skills_in_text(resume_text)
    jd_skills = _detect_skills_in_text(f"{target_role}\n{job_description}")

    projects, work_experience = _heuristic_projects_and_experience(
        resume_text, resume_skills
    )

    missing_fields: list[str] = []
    if candidate_name == "Candidate":
        missing_fields.append("candidate_name")
    if not resume_skills.all_skills:
        missing_fields.append("technical_skills")
    if not projects:
        missing_fields.append("projects")
    if not work_experience:
        missing_fields.append("work_experience")

    # Fail loudly if we could not extract any usable resume substance
    if not resume_skills.all_skills and not projects and not work_experience:
        raise ResumeValidationError(
            "Could not extract technical skills, projects, or work experience from your resume. "
            "Please include a Skills, Projects, or Experience section.",
            missing_fields=missing_fields,
        )

    matched = [s for s in jd_skills.all_skills if s in resume_skills.all_skills]
    missing = [s for s in jd_skills.all_skills if s not in resume_skills.all_skills]

    if jd_skills.all_skills:
        ratio = len(matched) / max(1, len(jd_skills.all_skills))
        match_score = min(96, max(48, int(52 + ratio * 44)))
    else:
        match_score = min(92, 68 + min(20, len(resume_skills.all_skills) * 2))

    expertise: list[str] = []
    if resume_skills.frameworks or resume_skills.languages:
        expertise.append(
            f"Software Engineering ({', '.join((resume_skills.languages + resume_skills.frameworks)[:3])})"
        )
    if resume_skills.databases_and_infra:
        expertise.append(
            f"Data & Infrastructure ({', '.join(resume_skills.databases_and_infra[:3])})"
        )
    if resume_skills.concepts_and_domains:
        expertise.extend(resume_skills.concepts_and_domains[:3])
    if not expertise:
        expertise = ["Software Development", "Problem Solving"]

    focus_areas = [
        f"Explore {projects[0].name} design choices and trade-offs"
        if projects
        else f"Explore core {target_role} fundamentals",
        f"Probe {', '.join(missing[:3])}"
        if missing
        else f"Check practical debugging and system reasoning for {role_level}-level {target_role}",
    ]

    level_label = role_level.capitalize()
    role_title = (
        target_role
        if re.match(rf"^{re.escape(role_level)}(?:$|[\s/-])", target_role, re.I)
        else f"{level_label} {target_role}"
    )
    if work_experience and years > 0:
        headline = f"{role_title} • {years:g}+ yrs experience"
    elif projects:
        headline = f"{role_title} • Project-focused profile"
    else:
        headline = role_title

    exp_part = (
        f"{len(work_experience)} work role(s) and {len(projects)} project(s)"
        if work_experience
        else f"{len(projects)} project(s)"
    )
    summary = (
        f"{candidate_name} ({role_title}) with skills in "
        f"{', '.join(resume_skills.all_skills[:6]) or 'software engineering'}, "
        f"highlighting {exp_part}."
    )

    return CandidateProfile(
        id=profile_id,
        candidate_name=candidate_name,
        headline=headline,
        summary=summary,
        years_experience=years,
        raw_resume_text=resume_text,
        target_role=target_role,
        role_level=role_level,
        job_description=job_description,
        technical_skills=resume_skills,
        projects=projects,
        work_experience=work_experience,
        areas_of_expertise=expertise[:5],
        missing_fields=missing_fields,
        jd_alignment=JDAlignment(
            match_score=match_score,
            matched_skills=matched or resume_skills.all_skills[:5],
            missing_or_stretch_skills=missing[:5],
            focus_areas=focus_areas,
            tailored_strategy=(
                f"Focus technical questions at {role_level} level on "
                f"{projects[0].name if projects else 'core engineering fundamentals'} and "
                f"{', '.join((matched or resume_skills.all_skills)[:3]) or 'problem solving'}."
            ),
        ),
    )
