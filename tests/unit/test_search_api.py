from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes import search as search_route
from app.main import app


def test_search_route_returns_ranked_results(monkeypatch):
    def fake_retrieve(session, query_text, **kwargs):
        return [{
            "chunk": {
                "chunk_id": "c1",
                "source_file": "policy.pdf",
                "page_number": 2,
                "text": "Relevant policy text",
            },
            "score": 0.03,
            "ranks": {"nomic": 1, "bm25": 2},
            "source_scores": {"nomic": 0.9, "bm25": 1.2},
        }]

    def fake_session():
        yield object()

    monkeypatch.setattr(search_route, "retrieve_hybrid", fake_retrieve)
    app.dependency_overrides[search_route.get_db_session] = fake_session
    try:
        response = TestClient(app).post("/search", json={"query": "policy", "top_k": 3})
    finally:
        app.dependency_overrides.pop(search_route.get_db_session, None)

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 1
    assert payload["results"][0]["chunk_id"] == "c1"
    assert payload["results"][0]["ranks"] == {"nomic": 1, "bm25": 2}


def test_search_route_rejects_invalid_top_k():
    # FastAPI resolves dependencies even when request-body validation fails.
    # Override the database dependency so this validation test remains offline.
    def fake_session():
        yield object()

    app.dependency_overrides[search_route.get_db_session] = fake_session
    try:
        response = TestClient(app).post(
            "/search", json={"query": "policy", "top_k": 0}
        )
    finally:
        app.dependency_overrides.pop(search_route.get_db_session, None)

    assert response.status_code == 422
