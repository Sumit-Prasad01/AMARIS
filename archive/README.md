# Archived Files

These root-level files were moved here during Phase 0 cleanup because they are not part of the active AMARIS runtime:

- `app.py`: Legacy dual-process launcher referencing `frontend/ui.py`, which does not exist. Start the active entry points with `uvicorn api.main:app --port 8000` and `streamlit run frontend/app.py` (or via `Makefile` / Docker Compose).
- `main.py`: Historical standalone copy of `src/research_intelligence_system/knowledge_graph/triple_extractor.py`.
- `template.py`: Initial project scaffold generator referencing an earlier module layout.
