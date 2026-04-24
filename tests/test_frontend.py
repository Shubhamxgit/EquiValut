from fastapi.testclient import TestClient

from equivault.api import app


client = TestClient(app)


def test_html_includes_frontend_form_and_assets() -> None:
    response = client.get("/")

    assert response.status_code == 200
    html = response.text
    assert 'id="audit-form"' in html
    assert 'name="target_column"' in html
    assert 'name="protected_column"' in html
    assert 'name="quasi_identifiers"' in html
    assert 'src="/static/app.js"' in html
    assert 'href="/static/styles.css"' in html


def test_javascript_targets_audit_api_and_hides_results_on_retry() -> None:
    response = client.get("/static/app.js")

    assert response.status_code == 200
    script = response.text
    assert 'fetch("/api/audit"' in script
    assert 'results.classList.add("hidden");' in script
    assert 'winnerName.textContent = payload.recommendation.optimal_technique;' in script


def test_stylesheet_contains_responsive_layout_rules() -> None:
    response = client.get("/static/styles.css")

    assert response.status_code == 200
    css = response.text
    assert ".form-grid" in css
    assert ".technique-grid" in css
    assert "@media (max-width: 900px)" in css
