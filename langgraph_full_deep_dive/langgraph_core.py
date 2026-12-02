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


# Multi-node graph
class MultiStepState(TypedDict):
    input: str
    analyzed: str
    enhanced: str
    final: str


def demo_multi_node_graph():
    llm = ChatOllama(model="qwen2.5:3b", temperature=0)

    def analyze_node(state: MultiStepState) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content=f"Analyze the following input and summarize it in one sentence: {state['input']}"
                )
            ]
        )
        return {"analyzed": response.content}

    def enhance(state: MultiStepState) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content=f"Take the following analysis and enhance it with more details: {state['analyzed']}"
                )
            ]
        )

        return {"enhanced": response.content}

    def finalize(state: MultiStepState) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content=f"Take the following enhanced analysis and finalize it into a concise summary: {state['enhanced']}"
                )
            ]
        )
        return {"final": response.content}

    graph = StateGraph(MultiStepState)
    graph.add_node("analyze_node", analyze_node)
    graph.add_node("enhance_node", enhance)
    graph.add_node("finalize_node", finalize)

    graph.add_edge(START, "analyze_node")
    graph.add_edge("analyze_node", "enhance_node")
    graph.add_edge("enhance_node", "finalize_node")
    graph.add_edge("finalize_node", END)

    app = graph.compile()

    result = app.invoke({"input": "LangGraph"})

    print("\nMulti-Node Graph Result:")
    print(f"  Input: {result['input']}")
    print(f"  Analyzed: {result['analyzed'][:100]}...")
    print(f"  Enhanced: {result['enhanced'][:100]}...")
    print(f"  Final: {result['final']}")

# First LangGraph exercise

class QAState(TypedDict):
    topic: str
    questions: str
    answer: str

def exercise_first_langgraph():
    llm = ChatOllama(model="qwen2.5:3b", temperature=0)
    def generate_questions(state: QAState) -> dict:
        response = llm.invoke([HumanMessage(content=f"Generate 3 questions about: {state['topic']} is the format of numbered list")])
        return {"questions": response.content}
    def answer_question(state: QAState) -> dict:
        response = llm.invoke([HumanMessage(content=f"Answer the first question from this list: \n{state['questions']}")])
        return {"answer": response.content}

    graph = StateGraph(QAState)
    graph.add_node("generate_questions", generate_questions)
    graph.add_node("answer_question", answer_question)

    graph.add_edge(START, "generate_questions")
    graph.add_edge("generate_questions", "answer_question")
    graph.add_edge("answer_question", END)

    app = graph.compile()
    result = app.invoke({"topic": "The journey to be a great AI engineer"})

    print("\nExercise Result:")
    print(f"  Topic: {result['topic']}")
    print(f"  Questions: {result['questions']}")
    print(f"  Answer: {result['answer']}")
if __name__ == "__main__":
    # demo_simple_graph()
    # demo_accumulating_state_graph()
    # demo_message_state()
    # demo_multi_node_graph()
    exercise_first_langgraph()