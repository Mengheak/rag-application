from langchain_ollama import ChatOllama
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from typing_extensions import TypedDict, Literal

llm = ChatOllama(model="qwen2.5:3b", temperature=0.7)

class RouterState(TypedDict):
    query: str
    query_type: str
    response: str

def demo_basic_routing():
    def classify_query(state: RouterState) -> dict:
        response = llm.invoke(
            f"Classify this query as 'question', 'command', or 'statement'. "
            f"Reply with just the word.\n\n{state['query']}"
        )
        return {"query_type": response.content.lower().strip()}

    def handle_question(state: RouterState) -> dict:
        response = llm.invoke(f"Answer this question: {state['query']}")
        return {"response": f"[Answer] {response.content}"}

    def handle_command(state: RouterState) -> dict:
        return {"response": f"[Executing] I'll help you with: {state['query']}"}

    def handle_statement(state: RouterState) -> dict:
        return {"response": f"[Acknowledged] Thanks for sharing: {state['query']}"}

    def route_by_type(state: RouterState) -> Literal["question", "command", "statement"]:
        query_type = state["query_type"]

        if "question" in query_type:
            return "question"
        elif "command" in query_type:
            return "command"
        else:
            return "statement"

    graph = StateGraph(RouterState)

    graph.add_node("classify", classify_query)
    graph.add_node("handle_question", handle_question)
    graph.add_node("handle_command", handle_command)
    graph.add_node("handle_statement", handle_statement)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_by_type,
        {
            "question": "handle_question",
            "command": "handle_command",
            "statement": "handle_statement",
        },
    )

    graph.add_edge("handle_question", END)
    graph.add_edge("handle_command", END)
    graph.add_edge("handle_statement", END)

    app = graph.compile()

    queries = [
        "What is the capital of France?",
        "Send an email to John",
        "I love programming",
    ]

    for query in queries:
        result = app.invoke({"query": query})
        print(f"Query: {query}")
        print(f"Type: {result['query_type']}")
        print(f"Response: {result['response']}")
        print("-" * 40)

# Conditional looping

class QualityState(TypedDict):
    content: str
    quality_score: float
    feedback: str
    final_content: str
    iteration: int

def demo_conditional_loop():
    def evaluate_quality(state: QualityState) -> dict:
        response = llm.invoke(
            f"Rate this content from 1-10, reply with just the number. \n\n"
            f"Content: {state['content']}"
        )

        try:
            score = float(response.content.strip())
        except:
            score = 5
        return {"quality_score": score}
    def improve_content(state: QualityState) -> dict:
        response = llm.invoke(
            f"Improve this content to be more engaging and clear: \n\n {state['content']}"
        )
        return {
            "content": response.content,
            "iteration": state["iteration"] + 1,
        }

    def finalize_quality(state: QualityState) -> dict:
        return {
            "final_content": state["content"],
            "feedback": f"Approved after {state['iteration']} iterations with score {state['quality_score']}",
        }

    def should_continue(state: QualityState) -> Literal["improve", "finalize"]:
        if state["quality_score"] >= 7:
            return "finalize"
        elif state["iteration"] >= 3:
            return "finalize"
        else:
            return "improve"

    graph = StateGraph(QualityState)

    graph.add_node("evaluate", evaluate_quality)
    graph.add_node("improve", improve_content)
    graph.add_node("finalize", finalize_quality)

    graph.add_edge(START, "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {
            "improve": "improve",
            "finalize": "finalize",
        }
    )
    graph.add_edge("improve", "evaluate")
    graph.add_edge("finalize", END)
    app = graph.compile()

    print(f"\n Conditional loop: \n")
    result = app.invoke(
        {
            "content": "Real madrid is better than Barcelona",
            "quality_score": 0,
            "iteration": 0,
            "feedback": "",
            "final_content": "",
        }
    )

    print(f"Original: Real madrid is better than Barcelona")
    print(f"Final: {result['final_content'][:200]}...")
    print(f"Feedback: {result['feedback']}")

if __name__ == "__main__":
    # demo_basic_routing()
    demo_conditional_loop()