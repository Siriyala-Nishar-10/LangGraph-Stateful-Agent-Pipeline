
import pytest

import approval_graph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


def create_test_app(monkeypatch):
    """Create an isolated graph and track report sending."""

    sent_reports = []

    def fake_send_report(state):
        sent_reports.append(state.copy())
        return {"sent": True}

    monkeypatch.setattr(
        approval_graph, "send_report", fake_send_report
    )

    app = approval_graph.build_approval_graph(
        InMemorySaver()
    )

    return app, sent_reports


def initial_state():
    return {
        "question": "What is LangGraph?",
        "notes": "",
        "summary": "",
        "score": 0,
        "loops": 0,
        "approved": False,
        "sent": False,
    }


def test_run_pauses_before_sending(monkeypatch):
    app, sent_reports = create_test_app(monkeypatch)

    config = {
        "configurable": {"thread_id": "test-pause"}
    }

    app.invoke(initial_state(), config=config)

    snapshot = app.get_state(config)

    assert snapshot.next == ("approval",)
    assert snapshot.values.get("sent", False) is False
    assert len(sent_reports) == 0


def test_approve_sends_report(monkeypatch):
    app, sent_reports = create_test_app(monkeypatch)

    config = {
        "configurable": {"thread_id": "test-approve"}
    }

    app.invoke(initial_state(), config=config)

    result = app.invoke(
        Command(resume="approve"),
        config=config
    )

    assert result["approved"] is True
    assert result["sent"] is True
    assert len(sent_reports) == 1


def test_reject_never_sends_report(monkeypatch):
    app, sent_reports = create_test_app(monkeypatch)

    config = {
        "configurable": {"thread_id": "test-reject"}
    }

    app.invoke(initial_state(), config=config)

    result = app.invoke(
        Command(resume="reject"),
        config=config
    )

    assert result["approved"] is False
    assert result["sent"] is False
    assert len(sent_reports) == 0


def test_unknown_thread_id_does_not_send(monkeypatch):
    app, sent_reports = create_test_app(monkeypatch)

    config = {
        "configurable": {"thread_id": "unknown-thread"}
    }

    try:
        app.invoke(
            Command(resume="approve"),
            config=config
        )
    except Exception:
        pass

    assert len(sent_reports) == 0
