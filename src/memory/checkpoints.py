"""Checkpoints locais do LangGraph para sessões da API."""
import sqlite3
from pathlib import Path
from typing import Annotated, Callable, TypedDict

from langgraph.channels import UntrackedValue
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


WINDOW = 5


class ConversationState(TypedDict, total=False):
    turns: list[list[str]]
    interactions: int
    question: Annotated[str, UntrackedValue(str)]
    result: Annotated[dict, UntrackedValue(dict)]


class ConversationStore:
    """Um checkpoint ao fim de cada turno, sem persistir os documentos do RAG."""

    def __init__(self, path: Path, run_turn: Callable):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.saver = SqliteSaver(self.connection)

        def respond(state: ConversationState):
            turns = state.get("turns", [])
            count = state.get("interactions", 0)
            question = state["question"]
            result = run_turn(question, history=turns)
            if not result.get("is_greeting"):
                turns = (turns + [[question, result["answer"]]])[-WINDOW:]
                count += 1
            return {"turns": turns, "interactions": count, "result": result}

        builder = StateGraph(ConversationState)
        builder.add_node("respond", respond)
        builder.add_edge(START, "respond")
        builder.add_edge("respond", END)
        self.graph = builder.compile(checkpointer=self.saver)

    @staticmethod
    def config(session_id: str):
        return {"configurable": {"thread_id": session_id}}

    def query(self, session_id: str, question: str) -> dict:
        state = self.graph.invoke(
            {"question": question}, self.config(session_id), durability="exit"
        )
        return state["result"]

    def delete(self, session_id: str) -> bool:
        if self.saver.get(self.config(session_id)) is None:
            return False
        self.saver.delete_thread(session_id)
        return True

    def session_ids(self) -> list[str]:
        # SqliteSaver.list() desserializaria todos os checkpoints históricos.
        with self.saver.cursor(transaction=False) as cursor:
            cursor.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''")
            return [row[0] for row in cursor]

    def memory_stats(self) -> dict:
        pairs = interactions = 0
        full = False
        for session_id in self.session_ids():
            state = self.graph.get_state(self.config(session_id)).values
            size = len(state.get("turns", []))
            pairs += size
            interactions += state.get("interactions", 0)
            full |= size == WINDOW
        return {
            "total_messages": pairs * 2, "user_messages": pairs, "ai_messages": pairs,
            "interactions": interactions, "memory_type": "window",
            "window_size": WINDOW, "is_full": full,
        }

    def close(self):
        self.connection.close()
