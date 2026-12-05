from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from acl_rag_langchain.prompts import RAG_WORKFLOW_INSTRUCTIONS, SUBAGENT_DELEGATION_INSTRUCTIONS, \
    CHUNK_ANALYST_INSTRUCTIONS
from acl_rag_langchain.tools import search_documents, backend

max_concurrent_analysts = 3
INSTRUCTIONS = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + "=" * 80
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
    max_concurrent_analysts=max_concurrent_analysts
)
)

chunk_analyst_subagent = {
    "name": "chunk-analyst",
    "description": (
        "analyse one retreived documentation chunk file"
        "Pass the use question and a single file path under /retrieved/."
    ),
    "system_prompt": CHUNK_ANALYST_INSTRUCTIONS
}

model = init_chat_model(model="qwen2.5:3b", model_provider="ollama", temperature=0.1)

agent = create_deep_agent(
    model=model,
    tools=[search_documents],
    backend=backend,
    system_prompt=INSTRUCTIONS,
    subagents=[chunk_analyst_subagent],
)


if __name__ == "__main__":
    example_query = "what are the cause of climate change"

    result = agent.invoke(
        {"messages": [HumanMessage(content=example_query)]}
    )

    print(result["messages"][-1].content)
