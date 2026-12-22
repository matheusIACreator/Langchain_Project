"""Testes offline com o grafo real e ferramentas determinísticas."""
from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document

from src.agents.corrective_rag import build_graph, select_sources


NEWTON = Document(page_content="Newton nasceu em 1643.")
OTHER = Document(page_content="Galileu observou Júpiter.")


def workflow(results, decisions, history=""):
    route = Mock(side_effect=lambda query: {"query": query})
    retrieve = Mock(side_effect=results)
    decide = Mock(side_effect=decisions)
    generate = Mock(return_value="Em 1643.")
    graph = build_graph(route=route, retrieve=retrieve, decide=decide,
                        generate=generate, abstain=lambda _: "Sem dados.")
    state = graph.invoke({"question": "Quando ele nasceu?", "history": history})
    return state, retrieve, decide, generate


def test_followup_filters_sources_and_preserves_question():
    history = "Usuário: Quem foi Newton?"
    query = "Quando Newton nasceu?"
    state, retrieve, _, generate = workflow([[OTHER, NEWTON]], [query, "[2]"], history)
    retrieve.assert_called_once_with(query, {"query": query}, broaden=False)
    assert state["sources"] == [NEWTON]
    assert state["attempts"] == 1
    assert state["status"] == "answered"
    question, context, previous = generate.call_args.args
    assert question == "Quando ele nasceu?" and previous == history
    assert "Newton" in context and "Galileu" not in context


def test_rewrite_routes_again_and_grades_against_original():
    state, retrieve, decide, _ = workflow(
        [[OTHER], [NEWTON]], ["[]", "Newton birth", "[1]"]
    )
    assert retrieve.call_args_list[-1] == call("Newton birth", {"query": "Newton birth"}, broaden=True)
    assert "Quando ele nasceu?" in decide.call_args.args[0]
    assert state["attempts"] == 2 and state["sources"] == [NEWTON]


@pytest.mark.parametrize("results,decisions", [
    ([[], []], ["birth"]),
    ([[OTHER], [OTHER]], ["[]", "birth", "[]"]),
    ([[OTHER], [OTHER]], ["invalid", "birth", "[2]"]),
])
def test_abstain_after_two_attempts(results, decisions):
    state, retrieve, _, generate = workflow(results, decisions)
    assert retrieve.call_count == 2
    generate.assert_not_called()
    assert state["status"] == "insufficient_evidence"
    assert state["sources"] == [] and state["answer"] == "Sem dados."


@pytest.mark.parametrize("raw", ["true", "[true]", "[0]", "[1, -1]", "[1.0]", "{}", ""])
def test_invalid_grades_never_select_sources(raw):
    assert select_sources(raw, [NEWTON]) == []


def test_api_restart_and_delete(monkeypatch, tmp_path):
    """Exercita a fachada com memória real, sem importar pesos ou ChromaDB."""
    import sys
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from unittest.mock import MagicMock
    from langchain_core.chat_history import InMemoryChatMessageHistory

    for name in ("config.settings", "transformers", "langchain_huggingface",
                 "src.vectorstore", "src.retrieval.hybrid_retriever",
                 "src.utils.language_detector", "langchain_community.chat_message_histories"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    sys.modules["config.settings"].DEBUG = False
    sys.modules["langchain_community.chat_message_histories"].ChatMessageHistory = InMemoryChatMessageHistory
    sys.modules["config.settings"].CHECKPOINT_DB = tmp_path / "nested" / "sessions.sqlite3"
    root = Path(__file__).resolve().parents[1]

    def load_module(name, path):
        spec = spec_from_file_location(name, root / path)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    load_module("src.memory.conversation_memory", "src/memory/conversation_memory.py")
    module = load_module("src.chains.rag_chain_multi", "src/chains/rag_chain_multi.py")
    cls = module.MultiFigureRAGChain
    monkeypatch.setattr(cls, "_setup_llm", Mock())
    decide = Mock(side_effect=["[1]", "[1]", "Quando Einstein nasceu?", "[1]", "[1]"])
    monkeypatch.setattr(cls, "_decide", decide)
    monkeypatch.setattr(cls, "_generate_answer", Mock(return_value="Resposta"))
    monkeypatch.setattr(cls, "_retrieve_documents", Mock(return_value=[NEWTON]))
    from fastapi.testclient import TestClient
    api = load_module("offline_api", "api.py")

    def chat(message, session_id=None):
        response = client.post("/chat", json={"message": message, "session_id": session_id})
        assert response.status_code == 200, response.text
        return response.json()

    with TestClient(api.app) as client:
        greeting = chat("Olá!")
        assert greeting["retrieval_attempts"] == 0
        decide.assert_not_called()
        a = greeting["session_id"]
        assert chat("Quem foi Newton?", a)["status"] == "answered"
        b = chat("Quem foi Einstein?")["session_id"]

    with TestClient(api.app) as client:
        assert client.get("/health").json()["active_sessions"] == 2
        assert client.delete(f"/conversation/{a}").json()["deleted"]
        assert not client.delete(f"/conversation/{a}").json()["deleted"]
        chat("Quando ele nasceu?", b)
        prompt = decide.call_args_list[2].args[0]
        assert "Einstein" in prompt and "Newton" not in prompt
        assert api.state.chain.sessions.memory_stats()["total_messages"] == 4

    with TestClient(api.app) as client:
        assert client.get("/health").json()["active_sessions"] == 1
        chat("Quem foi Galileu?", a)
        assert api.state.chain.sessions.memory_stats()["total_messages"] == 6
        assert api.state.chain.memory.get_chat_history() == []


def test_checkpoint_only_restores_window(tmp_path):
    from src.memory.checkpoints import ConversationStore

    path = tmp_path / "test.sqlite3"
    run = Mock(return_value={"answer": "ok", "source_documents": [NEWTON]})
    store = ConversationStore(path, run)
    try:
        for i in range(7):
            store.query("a", str(i))
    finally:
        store.close()

    restored = ConversationStore(path, run)
    try:
        state = restored.graph.get_state(restored.config("a")).values
        assert state == {"turns": [[str(i), "ok"] for i in range(2, 7)], "interactions": 7}
        assert restored.memory_stats()["is_full"]
        restored.query("a", "próxima")
        assert run.call_args.kwargs["history"] == state["turns"]
    finally:
        restored.close()


def test_failed_turn_preserves_previous_context(tmp_path):
    from src.memory.checkpoints import ConversationStore

    path = tmp_path / "failure.sqlite3"
    run = Mock(side_effect=[{"answer": "Newton"}, RuntimeError("erro no modelo")])
    store = ConversationStore(path, run)
    try:
        store.query("a", "Quem?")
        with pytest.raises(RuntimeError, match="erro no modelo"):
            store.query("a", "Falha")
    finally:
        store.close()

    retry = Mock(return_value={"answer": "1643"})
    restored = ConversationStore(path, retry)
    try:
        restored.query("a", "Quando nasceu?")
        retry.assert_called_once_with("Quando nasceu?", history=[["Quem?", "Newton"]])
        assert restored.memory_stats()["interactions"] == 2
    finally:
        restored.close()
