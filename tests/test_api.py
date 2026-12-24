import pytest
from fastapi.testclient import TestClient

from safe_longtail.server import app

client = TestClient(app)


def test_search_handles_words_case_and_no_match():
    titles = [b["title"] for b in client.get("/api/search", params={"q": "AUSTEN pride"}).json()]
    assert "Pride and Prejudice" in titles
    assert client.get("/api/search", params={"q": "zzzzqq"}).json() == []
    assert client.get("/api/search").json() == []


def test_recommend_returns_two_valid_lists():
    liked = [1, 2, 10]
    result = client.post("/api/recommend", json={"liked": liked, "limit": "0.02"}).json()
    for name in ("original", "adjusted"):
        ids = [b["id"] for b in result[name]]
        assert len(set(ids)) == 10 and not set(ids) & set(liked)
    assert result["tail_after"] >= result["tail_before"]
    assert not any(b["new"] for b in result["original"])


@pytest.mark.parametrize("body", [
    {"liked": [1, 2]}, {"liked": [1, 1, 1]}, {"liked": [0, 1, 2]}, {"liked": [1, 2, 10001]}, {"liked": [1, 2, 3], "limit": "0.9"}])
def test_bad_requests_are_rejected(body):
    assert client.post("/api/recommend", json=body).status_code == 422


def test_pages_and_metrics():
    assert "Sách ít người biết" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    data = client.get("/api/metrics").json()
    assert data["metrics"]["users"] > 50_000 and len(data["policy"]["cuts"]) == 2
