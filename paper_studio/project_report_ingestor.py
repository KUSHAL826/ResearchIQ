"""Project Report / Synopsis Ingestion & Grounded Multi-Stage Draft Generator for Workspace B."""

from __future__ import annotations

import io
import re
from typing import Any

import docx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
import pymupdf as fitz

from agents.paper_writer import draft_manuscript_section
from agents.prompts import LOW_PLAGIARISM_INSTRUCTION, SYSTEM_RESEARCH_ARCHITECT
from core.config import MANUSCRIPT_SECTIONS
from core.llm_client import GeminiClient
from core.schemas import DocumentChunk, ManuscriptSectionState, ResearchProject, utc_now_iso
from core.vector_store import SessionVectorStore
from paper_studio.experiment_designer import generate_experiment_design
from paper_studio.implementation_helper import generate_implementation_plan
from paper_studio.live_docx_builder import rebuild_live_docx, sync_stage_to_word_doc
from paper_studio.methodology_designer import generate_methodology_design
from paper_studio.proposal_builder import generate_research_proposal
from paper_studio.topic_generator import generate_problem_statement


class _ProjectReportHighlights(BaseModel):
    summary: str = ""
    suggested_title: str = ""
    problem: str = ""
    methodology: str = ""
    tools_stack: str = ""
    datasets: str = ""
    results: str = ""
    objectives: list[str] = Field(default_factory=list)


def extract_project_report_text(raw_bytes: bytes, filename: str) -> str:
    """Extract clean plain text from an uploaded PDF, DOCX, TXT, or MD project report."""
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        try:
            pages_txt = [(doc.load_page(i).get_text("text") or "").strip() for i in range(doc.page_count)]
        finally:
            doc.close()
        return re.sub(r"\n{3,}", "\n\n", "\n\n".join(p for p in pages_txt if p)).strip()

    if lower.endswith(".docx"):
        d = docx.Document(io.BytesIO(raw_bytes))
        parts = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        for tb in d.tables:
            for row in tb.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts).strip()

    # Fallback plain text / markdown
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unsupported or unreadable project report file '{filename}'.")


def _build_report_chunks(text: str, filename: str) -> list[DocumentChunk]:
    if not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks: list[DocumentChunk] = []
    for idx, piece in enumerate(splitter.split_text(text), start=1):
        clean = piece.strip()
        if len(clean) >= 25:
            chunks.append(
                DocumentChunk(
                    paper_id="user_project_report",
                    paper_title=f"User Project Report ({filename})",
                    section="Project Report",
                    page_start=idx,
                    page_end=idx,
                    text=clean,
                    token_estimate=max(1, len(clean) // 4),
                )
            )
    return chunks


def _extract_highlights_heuristic(text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())

    def _find_matching(kws: tuple[str, ...]) -> str:
        hits = [s for s in sentences if any(k in s.lower() for k in kws)]
        return " ".join(hits[:2])[:420]

    tech_kws = ["python", "pytorch", "tensorflow", "scikit-learn", "streamlit", "fastapi", "react", "bert", "transformer", "cnn", "lstm", "xgboost", "faiss", "langchain", "sql", "opencv"]
    found_tools = [t for t in tech_kws if re.search(rf"\b{re.escape(t)}\b", text, re.IGNORECASE)]

    return {
        "summary": " ".join(sentences[:4])[:600],
        "suggested_title": lines[0][:140] if lines and len(lines[0]) > 8 else "",
        "problem": _find_matching(("problem", "challenge", "limitation", "issue", "motivation", "objective")),
        "methodology": _find_matching(("propose", "method", "architecture", "algorithm", "pipeline", "model", "framework")),
        "tools_stack": ", ".join(found_tools) if found_tools else _find_matching(("python", "framework", "library", "stack", "tool")),
        "datasets": _find_matching(("dataset", "corpus", "benchmark", "samples", "csv", "records")),
        "results": _find_matching(("accuracy", "f1", "precision", "recall", "rmse", "result", "outperform", "achieved", "%")),
        "objectives": [s[:160] for s in sentences if any(k in s.lower() for k in ("aim", "objective", "goal", "to build", "to develop"))][:4],
    }


def ingest_project_report(
    project: ResearchProject,
    raw_bytes: bytes | None,
    filename: str,
    pasted_text: str = "",
    vector_store: SessionVectorStore | None = None,
    llm_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """
    Parse, summarize, and index the student's project report or synopsis into the active project
    so all downstream Studio stages and manuscript drafts are grounded to their real project.
    """
    extracted = extract_project_report_text(raw_bytes, filename) if raw_bytes is not None else pasted_text.strip()
    if not extracted:
        raise ValueError("Project report content is empty.")

    project.project_report_filename = filename or "Pasted Project Details"
    project.project_report_text = extracted
    project.project_report_chunks = _build_report_chunks(extracted, project.project_report_filename)

    highlights: dict[str, Any] = {}
    if llm_client and llm_client.is_configured:
        try:
            prompt = (
                f"Analyze the student's project report below and extract structured project grounding.\n"
                f"{LOW_PLAGIARISM_INSTRUCTION}\n\n"
                f"PROJECT REPORT TEXT:\n{extracted[:14000]}"
            )
            res = llm_client.generate_structured(prompt, _ProjectReportHighlights, system_instruction=SYSTEM_RESEARCH_ARCHITECT)
            highlights = res.model_dump()
        except Exception:
            highlights = {}

    if not highlights:
        highlights = _extract_highlights_heuristic(extracted)

    project.project_report_summary = highlights.get("summary") or extracted[:500]
    project.project_report_highlights = highlights

    # Set working title if user hasn't entered one yet
    if (not project.original_title_input) and project.title == "Untitled Research Project" and highlights.get("suggested_title"):
        project.original_title_input = highlights["suggested_title"]

    # Rebuild FAISS index combining reference PDFs + project report chunks
    if vector_store is not None:
        all_chunks = [c for p in project.parsed_papers for c in p.chunks] + list(project.project_report_chunks)
        vector_store.build_from_chunks(all_chunks, llm_client=llm_client)

    project.unsaved_changes = True
    project.updated_at = utc_now_iso()
    return highlights


def generate_all_sections_from_report(
    project: ResearchProject,
    vector_store: SessionVectorStore,
    llm_client: GeminiClient | None = None,
    assets_cache: dict[str, bytes] | None = None,
) -> list[str]:
    """
    Generate grounded, original-wording drafts for all unapproved Workspace B stages (2, 5, 6, 7, 8)
    and unapproved Manuscript sections (Stage 10), then rebuild the live Word (.docx) file.
    NEVER overwrites any stage or manuscript section already approved by the user.
    """
    if not project.project_report_text.strip():
        raise ValueError("Upload or paste your project report details first.")

    topic = project.selected_topic or ("" if project.title == "Untitled Research Project" else project.title) or project.project_report_highlights.get("suggested_title") or project.domain
    if not project.selected_topic and topic:
        project.selected_topic = topic
        if project.title == "Untitled Research Project":
            project.title = topic[:140]
            project.proposal.title = topic

    updated_sections: list[str] = []

    if not project.problem_statement.approved:
        project.problem_statement = generate_problem_statement(topic, project, llm_client=llm_client)
        updated_sections.extend(sync_stage_to_word_doc(project, "problem", assets_cache=assets_cache))

    if not project.proposal.approved:
        project.proposal = generate_research_proposal(project, llm_client=llm_client)
        updated_sections.extend(sync_stage_to_word_doc(project, "proposal", assets_cache=assets_cache))

    if not project.methodology.approved:
        project.methodology = generate_methodology_design(project, llm_client=llm_client)
        project.saved_diagrams["architecture"] = project.methodology.mermaid_architecture
        project.saved_diagrams["workflow"] = project.methodology.mermaid_workflow
        project.saved_diagrams["data_pipeline"] = project.methodology.mermaid_data_pipeline
        updated_sections.extend(sync_stage_to_word_doc(project, "methodology", assets_cache=assets_cache))

    if not project.implementation.approved:
        project.implementation = generate_implementation_plan(project, llm_client=llm_client)
        updated_sections.extend(sync_stage_to_word_doc(project, "implementation", assets_cache=assets_cache))

    if not project.experiment_design.approved:
        project.experiment_design = generate_experiment_design(project, llm_client=llm_client)
        updated_sections.extend(sync_stage_to_word_doc(project, "experiments", assets_cache=assets_cache))

    # Draft any remaining unapproved manuscript sections grounded in the project report + RAG
    for sec_name in MANUSCRIPT_SECTIONS:
        sec = project.manuscript_sections.setdefault(sec_name, ManuscriptSectionState(name=sec_name))
        if sec.approved:
            continue
        hits = vector_store.search(f"{topic} {sec_name}", top_k=4, llm_client=llm_client) if vector_store.chunks else []
        ev_dicts = [{"paper_title": c.paper_title, "pages": f"pp. {c.page_start}-{c.page_end}", "text": c.text} for c, _ in hits]
        drafted = draft_manuscript_section(
            project,
            sec_name,
            ev_dicts,
            llm_client=llm_client,
            instruction_override=f"Base this strictly on the user's project report and write in original low-plagiarism phrasing.",
        )
        if drafted.strip() and (not sec.content.strip() or sec_name not in updated_sections):
            sec.content = drafted
            sec.word_count = len(drafted.split())
            sec.last_updated = utc_now_iso()
            if sec_name not in updated_sections:
                updated_sections.append(sec_name)

    project.unsaved_changes = True
    project.updated_at = utc_now_iso()
    rebuild_live_docx(project, assets_cache=assets_cache)
    return list(dict.fromkeys(updated_sections))
