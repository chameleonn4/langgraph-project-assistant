# 文件用途：展示一个仅回显用户输入的最小 LangGraph StateGraph 示例。
"""A tiny, dependency-light StateGraph example that echoes one user input."""

from __future__ import annotations

import operator
import sys
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class ExampleState(TypedDict, total=False):
    user_input: str
    answer: str
    steps: Annotated[list[str], operator.add]


def respond_node(state: ExampleState) -> dict:
    """Demonstrate how a node reads state and returns a partial update."""

    return {
        "answer": f"Graph received: {state['user_input']}",
        "steps": ["respond"],
    }


def build_graph():
    builder = StateGraph(ExampleState)
    builder.add_node("respond", respond_node)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile()


def run_once(graph, user_input: str) -> None:
    result = graph.invoke({"user_input": user_input, "steps": []})
    print(f"\n输入：{user_input}")
    print(f"答案：{result['answer']}")
    print(f"执行路径：{' -> '.join(result['steps'])}")


if __name__ == "__main__":
    graph = build_graph()
    if len(sys.argv) > 1:
        run_once(graph, " ".join(sys.argv[1:]))
    else:
        print("最小 StateGraph 示例（输入 quit 退出）")
        while True:
            try:
                user_input = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user_input.lower() in {"quit", "exit", "q"}:
                break
            if user_input:
                run_once(graph, user_input)
