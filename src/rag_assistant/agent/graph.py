"""Wire the nodes into a LangGraph state machine.

retrieve -> grade --(relevant)--------> generate -> cite -> END
              |--(nothing, retry left)-> rewrite_query -> retrieve
              |--(nothing, no retry)---> no_answer -> END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from rag_assistant.agent.nodes import Nodes, Retriever
from rag_assistant.agent.state import AgentState
from rag_assistant.llm import ChatModel


def build_graph(
    llm: ChatModel,
    retriever: Retriever,
    *,
    grade_documents: bool = True,
    max_rewrites: int = 1,
) -> Any:
    nodes = Nodes(
        llm=llm,
        retriever=retriever,
        grade_documents_enabled=grade_documents,
        max_rewrites=max_rewrites,
    )

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("generate", nodes.generate)
    graph.add_node("cite", nodes.cite)
    graph.add_node("no_answer", nodes.no_answer)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        nodes.route_after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query", "no_answer": "no_answer"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "cite")
    graph.add_edge("cite", END)
    graph.add_edge("no_answer", END)

    return graph.compile()
