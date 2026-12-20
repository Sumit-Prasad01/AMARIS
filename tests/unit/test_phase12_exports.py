"""Unit tests for Phase 12: BibTeX, RIS, Markdown, DOCX, LaTeX exports,
upgraded ZIP manifest/tables/evolution/graph archive, and Zotero import."""

from __future__ import annotations

import io
import json
import zipfile

from docx import Document

from frontend.export_ui import build_export_zip
from src.research_intelligence_system.utils.exporters import (
    build_bibtex,
    build_lit_review_docx,
    build_lit_review_latex,
    build_lit_review_markdown,
    build_ris,
    parse_zotero_bibtex,
    parse_zotero_csv,
)


def _sample_analysis():
    return {
        "papers": [
            {
                "paper_id": "p-1",
                "filename": "a" * 32 + "_Attention_Paper.pdf",
                "status": "complete",
                "quality_score": 8.7,
                "faithfulness_score": 0.94,
                "hallucination_score": 0.06,
                "refined_summary": "Self-attention replaces recurrence & improves throughput.",
                "summaries": {"methodology": "Multi-head attention."},
                "entities": {
                    "title": "Attention Is All You Need",
                    "authors": ["Ashish Vaswani", "Noam Shazeer"],
                    "year": 2017,
                    "arxiv_id": "1706.03762",
                    "models": ["Transformer"],
                    "datasets": ["WMT14"],
                    "metrics": ["BLEU"],
                    "methods": ["Self-Attention"],
                    "tasks": ["Machine Translation"],
                },
                "research_gaps": [
                    {
                        "gap": "Quadratic sequence complexity",
                        "novelty_score": 8.2,
                        "supporting_evidence": "p. 2",
                        "suggested_experiment": "Evaluate sparse attention",
                    }
                ],
                "triples": [
                    {
                        "subject": "Transformer",
                        "relation": "EVALUATED_ON",
                        "object": "WMT14",
                        "confidence": 0.95,
                    }
                ],
                "tables": [
                    {
                        "page": 5,
                        "caption": "Table 1",
                        "rows": [["Model", "BLEU"], ["Transformer", "28.4"]],
                    }
                ],
                "summary_sentence_support": [
                    {"sentence": "Self-attention replaces recurrence.", "best_page": 2, "is_supported": True}
                ],
                "references": [
                    {
                        "title": "Sequence to Sequence Learning",
                        "authors": ["Ilya Sutskever"],
                        "year": 2014,
                        "doi": "10.5555/seq2seq",
                        "venue": "NeurIPS",
                        "resolved": True,
                        "resolved_source": "openalex",
                    }
                ],
                "similar_papers": [
                    {
                        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
                        "authors": ["Jacob Devlin"],
                        "year": 2019,
                        "arxiv_id": "1810.04805",
                        "source": "semantic_scholar",
                    }
                ],
            }
        ],
        "comparison": {
            "comparison_table": {"headers": ["Paper", "BLEU"], "rows": [["Attention", "28.4"]]}
        },
        "literature_review": {
            "themes": ["Attention & scaling", "Long_context efficiency"],
            "review_text": "Transformers improved machine translation by 100%.\n\nSubsequent work scaled pre-training.",
            "research_gaps_summary": "Quadratic attention remains costly.",
            "future_directions": "Explore linear attention variants.",
            "overall_quality": 8.0,
            "bibliography": [
                {
                    "index": 1,
                    "title": "Sequence to Sequence Learning",
                    "formatted": "[1] Ilya Sutskever (2014). Sequence to Sequence Learning.",
                }
            ],
        },
        "evolution": {
            "curve": [
                {
                    "order": 1,
                    "paper_id": "p-1",
                    "year": 2017,
                    "nodes": 5,
                    "edges": 1,
                    "gaps": 1,
                    "node_delta": 5,
                    "edge_delta": 1,
                    "gaps_closed": 0,
                    "gaps_opened": 1,
                    "closure_rate": 0.0,
                    "velocity": 0.0,
                }
            ]
        },
    }


def test_bibtex_and_ris_exports():
    analysis = _sample_analysis()
    bib = build_bibtex(analysis["papers"])
    ris = build_ris(analysis["papers"])
    assert "eprint = {1706.03762}" in bib
    assert "doi = {10.5555/seq2seq}" in bib
    assert "BERT" in bib
    assert bib.count("@") == 3
    assert "TY  - JOUR" in ris
    assert "DO  - 10.5555/seq2seq" in ris
    assert ris.count("ER  - ") == 3


def test_literature_review_md_docx_and_latex():
    lit = _sample_analysis()["literature_review"]
    md = build_lit_review_markdown(lit)
    assert "# Literature Review" in md
    assert "## Bibliography" in md

    docx_bytes = build_lit_review_docx(lit)
    parsed = Document(io.BytesIO(docx_bytes))
    joined = "\n".join(p.text for p in parsed.paragraphs)
    assert "Literature Review" in joined
    assert "Sequence to Sequence Learning" in joined

    tex = build_lit_review_latex(lit, bib_stem="references")
    assert r"\documentclass[11pt]{article}" in tex
    assert r"\begin{document}" in tex
    assert r"\end{document}" in tex
    assert r"Attention \& scaling" in tex
    assert r"Long\_context" in tex
    assert r"100\%" in tex

    # Without inline bibliography, pairs with references.bib
    lit_no_bib = {**lit, "bibliography": []}
    tex_bib = build_lit_review_latex(lit_no_bib, bib_stem="references")
    assert r"\bibliography{references}" in tex_bib


def test_zotero_bibtex_and_csv_import():
    bib_text = """
@article{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Ashish Vaswani and Noam Shazeer},
  year = {2017},
  journal = {NeurIPS},
  doi = {10.5555/3295222.3295349},
  url = {https://arxiv.org/abs/1706.03762}
}
"""
    bib_items = parse_zotero_bibtex(bib_text)
    assert len(bib_items) == 1
    assert bib_items[0]["source"] == "zotero"
    assert bib_items[0]["year"] == 2017
    assert "Noam Shazeer" in bib_items[0]["authors"]

    csv_text = (
        "Title,Author,Publication Year,Publication Title,DOI,Url\n"
        '"BERT Paper","Jacob Devlin; Ming-Wei Chang",2019,NAACL,10.18653/v1/N19-1423,https://aclanthology.org/N19-1423\n'
    )
    csv_items = parse_zotero_csv(csv_text)
    assert len(csv_items) == 1
    assert csv_items[0]["doi"] == "10.18653/v1/n19-1423"
    assert csv_items[0]["year"] == 2019


def test_upgraded_export_zip_contains_all_phase12_artifacts():
    zip_bytes = build_export_zip(_sample_analysis())
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "metadata.json" in names
        assert "references.bib" in names
        assert "references.ris" in names
        assert "comparison.csv" in names
        assert "literature_review.md" in names
        assert "literature_review.docx" in names
        assert "literature_review.tex" in names
        assert "knowledge_graph.graphml" in names
        assert "knowledge_graph.json" in names
        assert "evolution.csv" in names
        assert "papers/Attention_Paper/paper.json" in names
        assert "papers/Attention_Paper/citations.json" in names
        assert "papers/Attention_Paper/tables/table_1.csv" in names

        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["format_version"] == "2.0"
        assert manifest["paper_count"] == 1
        assert "references.bib" in manifest["files"]

        kg = json.loads(zf.read("knowledge_graph.json"))
        assert len(kg["nodes"]) == 2
        assert kg["edges"][0]["relation"] == "EVALUATED_ON"
