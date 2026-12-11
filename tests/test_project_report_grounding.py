"""Tests for Project Report grounding in Workspace B, anti-plagiarism system instructions, and .riq persistence."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import docx
import pymupdf as fitz
from streamlit.testing.v1 import AppTest

from agents.master_orchestrator import build_approved_context_summary
from agents.paper_writer import draft_manuscript_section
from agents.prompts import LOW_PLAGIARISM_INSTRUCTION, SYSTEM_RESEARCH_ARCHITECT
from core.llm_client import GeminiClient
from core.project_manager import (
    cleanup_project_temp_dir,
    create_empty_project,
    export_project_to_riq_bytes,
    validate_and_import_riq_bytes,
)
from core.vector_store import SessionVectorStore
from paper_studio.project_report_ingestor import (
    extract_project_report_text,
    generate_all_sections_from_report,
    ingest_project_report,
)


def _sample_report_text() -> str:
    return (
        "Smart Solar Microgrid Fault Prediction Using Graph Neural Networks\n\n"
        "Problem Statement: Unexpected inverter faults cause voltage instability in rural solar microgrids. "
        "Our objective is to detect anomalies early before cascading outages occur.\n"
        "Methodology: We propose a spatiotemporal Graph Neural Network (GNN) combined with Kalman filtering "
        "written in Python and PyTorch.\n"
        "Dataset: Evaluated on the 12,000-sample MicrogridSim benchmark dataset.\n"
        "Results: Achieved 94.6% accuracy and 0.93 F1-score, outperforming baseline SVM by 7.2%."
    )


def test_anti_plagiarism_system_instruction_present_and_sent_to_llm() -> None:
    assert "low plagiarism" in SYSTEM_RESEARCH_ARCHITECT.lower() or "low-plagiarism" in SYSTEM_RESEARCH_ARCHITECT.lower()
    assert "own" in LOW_PLAGIARISM_INSTRUCTION.lower()

    proj = create_empty_project(title="Solar GNN Study")
    mock_llm = MagicMock(spec=GeminiClient)
    mock_llm.is_configured = True
    mock_llm.generate_text.return_value = "Original rewritten abstract prose."

    out = draft_manuscript_section(proj, "Abstract", [], llm_client=mock_llm)
    assert out == "Original rewritten abstract prose."
    call_kwargs = mock_llm.generate_text.call_args.kwargs
    assert "low plagiarism" in call_kwargs["system_instruction"].lower() or "low-plagiarism" in call_kwargs["system_instruction"].lower()
    assert "ORIGINALITY" in mock_llm.generate_text.call_args.args[0]


def test_extract_and_ingest_project_report_formats_and_riq_roundtrip() -> None:
    txt = _sample_report_text()

    # 1. DOCX extraction
    d = docx.Document()
    for para in txt.split("\n\n"):
        d.add_paragraph(para)
    dbuf = io.BytesIO()
    d.save(dbuf)
    assert "Graph Neural Network" in extract_project_report_text(dbuf.getvalue(), "report.docx")

    # 2. PDF extraction
    pdf_doc = fitz.open()
    pg = pdf_doc.new_page()
    pg.insert_textbox(fitz.Rect(72, 72, 540, 720), txt)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    assert "MicrogridSim" in extract_project_report_text(pdf_bytes, "report.pdf")

    # 3. Full ingestion + FAISS indexing + context grounding + .riq roundtrip
    proj = create_empty_project(title="Untitled Research Project", domain="Climate & Energy")
    try:
        vs = SessionVectorStore(proj.project_id)
        hl = ingest_project_report(proj, raw_bytes=pdf_bytes, filename="report.pdf", vector_store=vs)
        assert hl["problem"]
        assert "pytorch" in hl["tools_stack"].lower() or "python" in hl["tools_stack"].lower()
        assert len(proj.project_report_chunks) >= 1
        assert len(vs.search("MicrogridSim GNN", top_k=2)) >= 1
        assert "USER PROJECT REPORT" in build_approved_context_summary(proj)

        # Lock Abstract before generating all sections -> must NOT overwrite locked Abstract
        proj.manuscript_sections["Abstract"].content = "User locked abstract remains intact."
        proj.manuscript_sections["Abstract"].approved = True
        updated = generate_all_sections_from_report(proj, vs)
        assert len(updated) >= 4
        assert proj.manuscript_sections["Abstract"].content == "User locked abstract remains intact."
        assert "MicrogridSim" in proj.manuscript_sections["Experimental Setup"].content or "MicrogridSim" in proj.manuscript_sections["Results and Discussion"].content

        # .riq roundtrip preserves project report
        riq = export_project_to_riq_bytes(proj)
        restored, _, _ = validate_and_import_riq_bytes(riq)
        try:
            assert restored.project_report_filename == "report.pdf"
            assert "Graph Neural Network" in restored.project_report_text
            assert len(restored.project_report_chunks) == len(proj.project_report_chunks)
        finally:
            cleanup_project_temp_dir(restored.project_id)
    finally:
        cleanup_project_temp_dir(proj.project_id)


def test_workspace_b_ui_project_report_grounding_flow() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    at.radio[0].set_value("Workspace B — Paper Studio").run()
    assert not at.exception

    # Paste project report details in Stage 1 and click Load & Ground Project Report
    rep_ta = next(ta for ta in at.text_area if ta.key == "s1_proj_report_text")
    rep_ta.set_value(_sample_report_text()).run()
    ingest_btn = next(b for b in at.button if b.key == "s1_ingest_report_btn")
    ingest_btn.click().run()
    assert not at.exception
    assert not at.error, f"Unexpected UI error: {[e.value for e in at.error]}"

    # Generate all draft sections from the project report
    gen_all_btn = next(b for b in at.button if b.key == "s1_gen_all_from_report_btn")
    gen_all_btn.click().run()
    assert not at.exception
    assert not at.error, f"Unexpected UI error: {[e.value for e in at.error]}"

    proj = at.session_state["projects"][at.session_state["active_project_id"]]
    assert proj.problem_statement.problem_definition != ""
    assert proj.methodology.proposed_architecture != ""
    assert proj.manuscript_sections["Introduction"].content != ""
