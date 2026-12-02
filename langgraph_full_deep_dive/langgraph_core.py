# Basic state
import operator

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from typing_extensions import TypedDict, Annotated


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

    # visualize the graph
    print("\n Mermaid graph")
    print(app.get_graph().draw_mermaid())

    # Save as png
    png_bytes = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(png_bytes)
    print("\n Graph saved as graph.png")

    # Run app
    result = app.invoke({"input": "hello", "output": "", "step": 0})

    print("simple graph result:", result)
    print(
        f" Input: {result['input']}, Output: {result['output']}, Step: {result['step']}"
    )


# State with reducers

class AccumulatingState(TypedDict):
    messages: Annotated[list[str], operator.add]
    count: Annotated[int, operator.add]


def demo_accumulating_state_graph():
    def step_one(state: AccumulatingState) -> dict:
        return {"messages": ["Step 1 executed"], "count": 1}

    def step_two(state: AccumulatingState) -> dict:
        return {"messages": ["Step 2 executed"], "count": 1}

    graph = StateGraph(AccumulatingState)
    graph.add_node("step_one", step_one)
    graph.add_node("step_two", step_two)

    graph.add_edge(START, "step_one")
    graph.add_edge("step_one", "step_two")
    # graph.add_edge("step_two", "step_one")
    graph.add_edge("step_two", END)

    app = graph.compile()

    result = app.invoke({"messages": ["Initial message"], "count": 0})
    print("\nAccumulating state:")
    print(f"Messages: {result['messages']}")
    print(f"Count: {result['count']}")

# Message state (Common pattern)

from langgraph.graph import add_messages
class MessageState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def demo_message_state():
    llm = ChatOllama(model="qwen2.5:3b", temperature=0)

    def chat_node(state: MessageState) -> dict:
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessageState)
    graph.add_node("chat_node", chat_node)

    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)

    app = graph.compile()
    result = app.invoke({"messages": [HumanMessage(content="Say Hello in Khmer")]})

    print("\nMessage state result:")
    for message in result["messages"]:
        role = "Human" if isinstance(message, HumanMessage) else "AI"
        print(f"{role}: {message.content}")
if __name__ == "__main__":
    # demo_simple_graph()
    # demo_accumulating_state_graph()

    demo_message_state()