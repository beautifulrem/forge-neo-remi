"""A model the backend refuses to run (``UnsupportedModelError``: an SVDQuant
FP4 file before RTX 50, an INT4 Flux file on one) reaches the caller with its
message: ``/sdapi/v1`` answers 422 as ``POST /api/v2/models/reload`` does (it
answered a 500 with an error id, the reason only in the server log), and a
WebUI job records it as its error."""

from __future__ import annotations

import pytest

from remi.jobs.store import FAILED
from remi.server.testing import FakeState, StubExecutor, server_app

REASON = "svdq-fp4_r32-flux.1-dev.safetensors: an SVDQuant FP4 checkpoint cannot run on this GPU (NVIDIA L4): FP4 files need an RTX 50-series GPU; use the INT4 file (svdq-int4_...)"


def refusal():
    from backend.loader import UnsupportedModelError

    return UnsupportedModelError(REASON)


@pytest.fixture
def sdapi_client(webui, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from modules import shared

    from remi.jobs import run_inline
    from remi.server import Services, create_app
    from remi.server.auth import Auth

    monkeypatch.setattr(shared, "state", FakeState())
    services = Services.create(tmp_path / "data", dispatch=run_inline, realtime=False, housekeeping=False)
    try:
        app = create_app(services=services, auth=Auth(), sdapi=True, start_services=False)
        with TestClient(app, base_url="http://127.0.0.1:7860", raise_server_exceptions=False) as client:
            yield client
    finally:
        services.close()


@pytest.mark.parametrize("route", ["txt2img", "img2img"])
def test_sdapi_answers_a_refused_model_422_with_its_reason(sdapi_client, monkeypatch, route):
    from modules.api import api

    def load_refused(p):
        raise refusal()

    monkeypatch.setattr(api, "process_images", load_refused)
    body = {"prompt": "a cat", "steps": 1, "width": 64, "height": 64}
    if route == "img2img":
        body["init_images"] = ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="]
    response = sdapi_client.post(f"/sdapi/v1/{route}", json=body)
    assert response.status_code == 422, response.text
    assert response.json() == {"detail": f"the model was not loaded: {REASON}"}


def test_an_unusable_model_stays_a_value_error():
    # callers that caught ValueError (the loader's own fallbacks) still do
    from remi.ui.errors import UnusableModel

    assert isinstance(refusal(), UnusableModel) and isinstance(refusal(), ValueError)


def test_other_failures_stay_a_500_without_their_text(sdapi_client, monkeypatch):
    from modules.api import api

    def broken(p):
        raise ValueError("secret path /home/someone/x")

    monkeypatch.setattr(api, "process_images", broken)
    response = sdapi_client.post("/sdapi/v1/txt2img", json={"prompt": "a cat", "steps": 1})
    assert response.status_code == 500 and "secret" not in response.text


def test_a_webui_job_shows_the_reason_as_its_error(webui, tmp_path):
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state, error=refusal())) as server:
        events: list = []
        server.services.bus.subscribe(type("R", (), {"send_event": lambda self, event: events.append(event), "send_frame": lambda self, frame: None})())
        created = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "a cat"}}).json()
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == FAILED and job["error"] == f"UnsupportedModelError: {REASON}"
        failed = [event for event in events if isinstance(event, dict) and event["type"] == "job.failed"]
        assert failed and failed[0]["error"] == f"UnsupportedModelError: {REASON}"


def test_v2_model_reload_answers_the_same_sentence(webui, tmp_path, monkeypatch):
    from modules import sd_models

    def load_refused():
        raise refusal()

    monkeypatch.setattr(sd_models, "forge_model_reload", load_refused)
    with server_app(tmp_path) as server:
        response = server.client.post("/api/v2/models/reload", json={"force": True})
    assert response.status_code == 422 and response.json()["detail"] == f"the model was not loaded: {REASON}"
