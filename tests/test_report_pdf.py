"""Tests for unified A4 PDF, HTML, and Markdown report exports (PART A)."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from fastapi.testclient import TestClient
from pypdf import PdfReader

from api.main import app
from src.analytics import generate_business_pdf_report
from src.executive_briefing import generate_executive_briefing
from src.report_builder import _safe_text, build_report_pdf

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "superstore.csv"


def _load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def _page_has_graphics(page) -> bool:
    """Return True if the PDF page contains embedded images or vector drawing commands."""
    if len(page.images) > 0:
        return True
    contents = page.get_contents()
    if contents is None:
        return False
    data = contents.get_data()
    # Matplotlib vector charts emit path/stroke/fill operators (m, l, re, S, f)
    return len(data) > 1500 and (b" re\n" in data or b" l\n" in data or b" S\n" in data or b" f\n" in data)


def test_pdf_report_pages_have_title_text_and_graphics() -> None:
    df = _load_sample()
    # Simulate dark_background having been used elsewhere (e.g. voice chart)
    with plt.style.context("dark_background"):
        pass

    pdf_bytes = build_report_pdf(df, dataset_name="superstore.csv", period="30d", lang="en")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 3

    # Page 1: title text, dataset name, non-blank
    page1_text = (reader.pages[0].extract_text() or "").strip()
    assert "InsightIQ" in page1_text
    assert "superstore.csv" in page1_text

    # Every page is non-blank, and every section page (2..N) has both text and graphics
    for idx, page in enumerate(reader.pages):
        txt = (page.extract_text() or "").strip()
        assert len(txt) > 30, f"Page {idx + 1} appears blank"
        if idx >= 1:
            assert _page_has_graphics(page), f"Section page {idx + 1} missing chart graphics"


def test_business_pdf_and_executive_briefing_not_blank_after_dark_style() -> None:
    df = _load_sample()
    plt.style.use("dark_background")
    try:
        pdf_bytes, out_path = generate_business_pdf_report(df, dataset_name="superstore.csv", period="monthly", lang="roman_ur")
        assert out_path.exists()
        reader = PdfReader(io.BytesIO(pdf_bytes))
        assert len(reader.pages) >= 2
        for page in reader.pages:
            assert len((page.extract_text() or "").strip()) > 30

        brief = generate_executive_briefing(df, dataset_name="superstore.csv", period="30d", lang="en")
        assert brief["supported"] is True
        b_reader = PdfReader(io.BytesIO(brief["pdf_bytes"]))
        assert len(b_reader.pages) == 1
        b_text = (b_reader.pages[0].extract_text() or "").strip()
        assert "Executive Briefing" in b_text
        assert _page_has_graphics(b_reader.pages[0])
    finally:
        plt.style.use("default")


def test_urdu_script_fallback_to_roman_urdu() -> None:
    out = _safe_text("اردو متن", fallback_roman="Roman Urdu fallback")
    assert out == "Roman Urdu fallback"


def test_report_endpoint_pdf_html_md_and_section() -> None:
    client = TestClient(app)
    client.post("/load-sample")

    # Full PDF
    r_pdf = client.get("/report?period=30d&lang=en&format=pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    reader = PdfReader(io.BytesIO(r_pdf.content))
    assert len(reader.pages) >= 3

    # Single-section PDF (1 page)
    r_sec = client.get("/report?period=30d&lang=en&format=pdf&section=profit_leaks")
    assert r_sec.status_code == 200
    sec_reader = PdfReader(io.BytesIO(r_sec.content))
    assert len(sec_reader.pages) == 1
    assert "Profit Leaks" in (sec_reader.pages[0].extract_text() or "")
    assert _page_has_graphics(sec_reader.pages[0])

    # Self-contained HTML with print stylesheet and base64 chart
    r_html = client.get("/report?period=30d&lang=roman_ur&format=html")
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert "@media print" in r_html.text
    assert "data:image/png;base64," in r_html.text

    # Markdown
    r_md = client.get("/report?period=30d&lang=en&format=md")
    assert r_md.status_code == 200
    assert "# InsightIQ Report" in r_md.text
