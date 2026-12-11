"""Studio Stages 1 & 2: Research Topic Generator and Problem Statement Formulation."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from agents.prompts import SYSTEM_RESEARCH_ARCHITECT
from core.llm_client import GeminiClient
from core.schemas import ProblemStatementData, ResearchProject, TopicIdea


class TopicListPayload(BaseModel):
    topics: List[TopicIdea] = Field(default_factory=list)


class TitleImprovementPayload(BaseModel):
    critique: str = ""
    needs_improvement: bool = True
    improved_titles: List[str] = Field(default_factory=list)


def suggest_improved_titles(
    user_title: str,
    domain: str,
    secondary_domains: list[str] | None = None,
    llm_client: GeminiClient | None = None,
) -> tuple[str, list[str]]:
    """Evaluate a student's proposed paper title and suggest refined academic alternatives."""
    clean_title = user_title.strip()
    if not clean_title:
        return "Enter a working title first to evaluate specificity and academic framing.", []

    domains_str = ", ".join([domain] + [d for d in (secondary_domains or []) if d])
    if llm_client and llm_client.is_configured:
        prompt = (
            f"Evaluate this student's proposed research paper title in the domain '{domains_str}':\n"
            f"Proposed Title: \"{clean_title}\"\n\n"
            f"Provide:\n"
            f"1) critique: 1-2 crisp sentences evaluating clarity, technical specificity, and academic suitability.\n"
            f"2) needs_improvement: boolean indicating if refinement would strengthen the title.\n"
            f"3) improved_titles: exactly 3 distinct, publication-grade academic title improvements preserving the user's core topic."
        )
        try:
            payload = llm_client.generate_structured(
                prompt,
                TitleImprovementPayload,
                system_instruction=SYSTEM_RESEARCH_ARCHITECT,
            )
            suggestions = [t.strip() for t in payload.improved_titles if t.strip() and t.strip().lower() != clean_title.lower()]
            if suggestions:
                return payload.critique or "Evaluated title clarity and academic specificity.", suggestions[:3]
        except Exception:
            pass

    # Deterministic academic refinement when offline
    words = clean_title.split()
    if len(words) < 5:
        critique = (
            f"'{clean_title}' is concise ({len(words)} words) and works as a broad topic, "
            f"but adding method, evaluation focus, or domain scope makes it stronger for {domain} venues."
        )
    else:
        critique = (
            f"'{clean_title}' captures your core direction well. Below are sharper academic phrasings "
            f"highlighting methodology and empirical validation—or you may retain your original title."
        )
    suggestions = [
        f"{clean_title}: A Systematic Framework and Empirical Evaluation in {domain}",
        f"Evidence-Guided {clean_title} for Reliable {domain} Applications",
        f"Design and Quantitative Benchmarking of {clean_title}",
    ]
    return critique, suggestions


def generate_research_topics(
    domain: str,
    secondary_domains: list[str],
    seed_interest: str,
    project: ResearchProject,
    llm_client: GeminiClient | None = None,
) -> list[TopicIdea]:
    """Generate structured research topic ideas grounded in session papers and gaps."""
    gap_ctx = "; ".join(f"{g.title} ({g.supporting_publication})" for g in project.research_gaps[:6])
    lit_ctx = "; ".join(w.title for w in project.discovered_works[:6] if not w.is_duplicate)
    domains_str = ", ".join([domain] + [d for d in secondary_domains if d])

    if llm_client and llm_client.is_configured:
        prompt = (
            f"Generate 4 focused academic research topic ideas in: {domains_str}.\n"
            f"Student Seed Interest: {seed_interest or 'General exploration'}\n"
            f"Identified Session Gaps: {gap_ctx or 'None yet'}\n"
            f"Discovered Literature: {lit_ctx or 'None yet'}\n"
            f"Each TopicIdea must include 2-3 crisp research_questions, rationale, novelty_level, "
            f"feasibility_score (1-10), and impact_score (1-10)."
        )
        try:
            payload = llm_client.generate_structured(prompt, TopicListPayload, system_instruction=SYSTEM_RESEARCH_ARCHITECT)
            if payload.topics:
                return payload.topics
        except Exception:
            pass

    focus = seed_interest.strip() or f"{domain} Optimization"
    return [
        TopicIdea(
            title=f"Evidence-Grounded {focus} with Uncertainty-Aware Validation",
            domain=domain,
            research_questions=[
                f"RQ1: How do existing {domain} pipelines perform under domain shift?",
                f"RQ2: Does incorporating structured evidence verification improve reliability on {focus}?",
            ],
            rationale="Targets reliability and empirical reproducibility gaps commonly seen in single-benchmark studies.",
            novelty_level="Moderate-High",
            feasibility_score=8.2,
            impact_score=8.0,
        ),
        TopicIdea(
            title=f"Lightweight Hybrid Architecture for {focus} in Resource-Constrained Settings",
            domain=domain,
            research_questions=[
                f"RQ1: What accuracy-latency trade-offs emerge across compact vs heavyweight models in {focus}?",
                "RQ2: Which architectural modules contribute most under systematic ablation?",
            ],
            rationale="Balances practical deployment constraints with rigorous ablation analysis.",
            novelty_level="Moderate",
            feasibility_score=8.7,
            impact_score=7.6,
        ),
        TopicIdea(
            title=f"Cross-Domain Benchmark and Robustness Analysis for {domains_str}",
            domain=domains_str,
            research_questions=[
                f"RQ1: How well do models trained in {domain} generalize across {secondary_domains[0] if secondary_domains else 'adjacent tasks'}?",
                "RQ2: Which failure modes persist across datasets?",
            ],
            rationale="Directly addresses multi-dataset generalization and failure-mode transparency.",
            novelty_level="High",
            feasibility_score=7.4,
            impact_score=8.5,
        ),
    ]


def generate_problem_statement(
    topic: str,
    project: ResearchProject,
    llm_client: GeminiClient | None = None,
) -> ProblemStatementData:
    """Draft structured Problem Statement, Objectives, Scope, Research Questions, and Hypotheses tailored to the topic."""
    clean_topic = (topic or project.selected_topic or project.title or project.domain).strip()
    gap_ctx = "\n".join(f"- {g.title}: {g.description} ({g.supporting_publication})" for g in project.research_gaps[:5])
    matching_idea = next(
        (t for t in project.topic_ideas if t.title.strip().lower() == clean_topic.lower()),
        None,
    )
    seed_rqs = matching_idea.research_questions if matching_idea else []
    report_ctx = ""
    if project.project_report_text.strip():
        report_ctx = (
            f"\nUSER PROJECT REPORT SUMMARY: {project.project_report_summary}\n"
            f"PROJECT REPORT DETAILS: {project.project_report_text[:3000]}\n"
        )

    if llm_client and llm_client.is_configured:
        prompt = (
            f"Formulate a complete Stage 2 ProblemStatementData strictly tailored to this research topic and project report:\n"
            f"Topic: {clean_topic}\nPrimary Domain: {project.domain}\n"
            f"Secondary Domains: {', '.join(project.secondary_domains) or 'None'}\n"
            f"Existing Seed Research Questions: {seed_rqs or 'None'}\n"
            f"Session Gaps:\n{gap_ctx or 'None uploaded yet'}\n"
            f"{report_ctx}"
            f"Write in fresh original academic wording (low plagiarism). "
            f"Include topic-specific problem_definition, motivation, 3-4 measurable objectives, scope_in, scope_out, "
            f"3 research_questions, and 2 testable hypotheses. Keep approved=False so the student can review and approve."
        )
        try:
            res = llm_client.generate_structured(prompt, ProblemStatementData, system_instruction=SYSTEM_RESEARCH_ARCHITECT)
            res.approved = False
            return res
        except Exception:
            pass

    domain_ctx = (
        f"{project.domain} ({', '.join(project.secondary_domains)})"
        if project.secondary_domains
        else project.domain
    )
    gap_note = (
        f" Specifically, prior studies highlight: {project.research_gaps[0].title}."
        if project.research_gaps
        else ""
    )
    rqs = list(seed_rqs) if seed_rqs else [
        f"RQ1: What algorithmic and environmental constraints degrade baseline performance in {clean_topic}?",
        f"RQ2: How effectively can a structured {project.domain} model improve accuracy and adaptability for {clean_topic}?",
        f"RQ3: What latency, reliability, and generalization trade-offs arise during {clean_topic} deployment?",
    ]
    hl = project.project_report_highlights or {}
    report_prob = hl.get("problem") or ""
    report_objs = hl.get("objectives") or []
    return ProblemStatementData(
        problem_definition=(
            report_prob
            or (
                f"Existing solutions for '{clean_topic}' within {domain_ctx} struggle with dynamic real-world variability, "
                f"limited cross-scenario generalization, and insufficient component-level validation.{gap_note} "
                f"Consequently, there is a need for a reliable, empirically benchmarked framework tailored to {clean_topic}."
            )
        ),
        motivation=(
            project.project_report_summary[:280]
            if project.project_report_summary
            else (
                f"Advancing '{clean_topic}' is critical to achieving safe, accurate, and reproducible performance "
                f"under realistic {domain_ctx} operating conditions."
            )
        ),
        objectives=(
            list(report_objs)
            if report_objs
            else [
                f"O1: Formulate and benchmark existing baseline approaches for {clean_topic} to quantify failure modes.",
                f"O2: Design and implement a modular {project.domain} architecture tailored to {clean_topic}.",
                f"O3: Evaluate the proposed system against baselines using quantitative accuracy, robustness, and efficiency metrics.",
                f"O4: Conduct ablation studies to isolate the contribution of each module in {clean_topic}.",
            ]
        ),
        scope_in=[
            f"Controlled experimental evaluation of {clean_topic} within {domain_ctx}",
            "Quantitative comparison against reproducible baselines",
            "Component ablation and failure-boundary analysis",
        ],
        scope_out=[
            f"Unverified proprietary deployments outside the {clean_topic} benchmark scope",
            "Hardware-specific low-level firmware tuning",
        ],
        research_questions=rqs,
        hypotheses=[
            f"H1: A structured domain-aware pipeline for {clean_topic} will outperform standard baselines on primary evaluation metrics.",
            f"H2: Systematic ablation will confirm statistically meaningful gains from the core architectural components in {clean_topic}.",
        ],
        approved=False,
    )
