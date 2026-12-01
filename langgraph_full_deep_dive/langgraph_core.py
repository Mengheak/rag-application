# Basic state
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from typing_extensions import TypedDict


class SimpleState(TypedDict):
    input: str
    output: str
    step: int


def demo_simple_graph():
    # define node (the function that do work)
    def process(state: SimpleState) -> dict:
        return {"output": state["input"].upper(), "step": state["step"] + 1}

    # create graph
    graph = StateGraph(SimpleState)

    # add nodes
    graph.add_node("process", process)

    # add edges (the connectors between nodes)
    graph.add_edge(START, "process")
    graph.add_edge("process", END)

    # (Execute the graph)/compile
    app = graph.compile()

    # Run app
    result = app.invoke({"input": "hello", "output": "", "step": 0})

    print("simple graph result:", result)
    print(
        f" Input: {result['input']}, Output: {result['output']}, Step: {result['step']}"
    )

if __name__ == "__main__":
    demo_simple_graph()