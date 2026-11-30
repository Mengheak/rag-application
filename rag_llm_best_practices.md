# RAG and LLM engineering best practices

Use this guide when building a document search tool, an extraction pipeline, a knowledge assistant, or an agent. The running example is a Khmer–English router troubleshooting application using Ollama. The same engineering decisions apply when the model or framework changes.

## 1. Define success before choosing a model

- Write down the input, the evidence available at runtime, and the output a user can act on. For troubleshooting, success might be one supported diagnostic step with a source. For invoice extraction, success might be an exact amount and currency tied to a page.
- Choose the simplest baseline that can answer the question. A known product ID can go straight to a database lookup. A question about a manual benefits from retrieval-augmented generation (RAG), where the system finds source passages and gives them to the model. A question about today's signal strength requires a current measurement.
- Build a small labeled evaluation set before tuning. Include exact identifiers, paraphrases, Khmer, English, mixed-language questions, ambiguous requests, and cases the available sources cannot answer. Reserve some examples for the final comparison.

## 2. Prepare and maintain the knowledge base

- Inspect extracted text before indexing. Open an actual passage containing a table, a numbered procedure, and Khmer text. Check reading order, headings, and missing characters. An embedding faithfully represents the input it receives, including extraction mistakes.
- Split at meaningful boundaries. Keep a prerequisite with its instructions and a table row with its headers. Try a second chunk size only after inspecting failures. Excess overlap can fill the top results with nearly identical passages.
- Keep a stable document ID, section or page, product model, language, source version, and access scope with each chunk. Preserve these fields through retrieval and formatting so a user can check an answer against its source.
- Make ingestion repeatable. Reimporting an unchanged manual should leave the same searchable chunks. When a manual changes or is withdrawn, replace or remove its old chunks. Test an update by searching for a procedure that existed only in the old edition.

## 3. Choose embeddings and retrieval using evidence

- Record the embedding model, version, dimensions, and any required query/document prefixes. Use compatible encoders for queries and documents. When changing embedding models, build a new index and compare it on the same questions before switching.
- Evaluate multilingual retrieval directly. Pair a Khmer question with the English passage that should answer it. A chat model that writes fluent Khmer can still receive the wrong passage from its retriever.
- Start with similarity search. Inspect the top passages and their IDs before invoking the LLM. Tune the number of results against evidence coverage, duplicated text, and the available context budget.

| Observed retrieval problem | Experiment | Check whether it helped |
|---|---|---|
| An exact SKU or error code is missed | Combine keyword and vector search | Correct product appears for exact codes and paraphrases |
| Several top hits repeat the same paragraph | Deduplicate or try maximal marginal relevance (MMR) | Distinct useful passages survive without displacing the main answer |
| A child chunk describes the symptom but omits the fix | Retrieve the matching child and return its parent section | The complete procedure reaches the prompt within budget |
| The right passage appears far down the list | Retrieve a larger candidate set and rerank it | More correct passages reach the final prompt at acceptable latency |

## 4. Design the model call

- Give the model a concrete task, labeled evidence, and a rule for missing information. For a router-specific procedure, ask it to identify the model first if multiple manuals describe different menus.
- Budget the whole call. Allow room for instructions, recent messages, retrieved passages, tool results, the new question, and the answer. A 500-token limit on chat history covers only that part. On a local Ollama deployment, inspect the active context size with `ollama ps`.
- Compare models on real tasks. For a local 3B model, test instruction following, Khmer clarity, and exact extraction independently. A low temperature can reduce output variation; factual accuracy still needs evaluation.
- Use a schema for machine-consumed output. For example, require an answer, a list of source IDs, and an optional follow-up question. Validate the types and check that every cited ID was retrieved. Then verify the actual passage supports the claim. A valid source ID or a model-generated “high confidence” label alone cannot establish that.
- For a missing fact, allow a useful outcome such as “Which router model do you have?” Track cases where the system asks unnecessarily as well as cases where it guesses.

## 5. Handle state, tools, and access

- Keep the transcript, verified reference documents, and user-confirmed facts distinguishable. In the RUPP example, SQLite preserved both a correction and an earlier incorrect assistant answer. For exact recall, store the current conversation-scoped value with the message ID that established it.
- Test persistence by restarting with the same database and conversation ID. Use a second ID to test isolation. Keep demo seed messages outside normal startup so they cannot accidentally teach the answer again.
- Add tools when a task needs external state or an action. Give each tool a typed input and a defined failure result. For example, return “measurement unavailable” when a signal reading times out. Set a tool-call limit so the agent can finish or ask the user for help.
- Enforce document and tool permissions in application code. Treat retrieved text as source material even if it contains instructions. For actions with side effects, validate the target, obtain the authorization appropriate to the action, and make retries safe.

## 6. Evaluate and debug each stage

| Question | Practical test |
|---|---|
| Did retrieval find evidence? | For questions with one labeled supporting passage, count the fraction where that passage appears in the top k. If 16 of 20 succeed, the hit rate at k is 80%. |
| Did prompt construction preserve it? | Inspect a redacted formatted prompt. Check that the passage containing the fix survived trimming and retained its source label. |
| Can the model answer from good evidence? | Supply the known correct passage directly. If this succeeds while full RAG fails, inspect retrieval and context assembly first. |
| Is the answer correct and grounded? | Score factual correctness, support for each material claim, and citation accuracy separately. A true claim can still be unsupported by the cited manual. |
| Does it handle uncertainty? | Remove the required manual or router model. Verify that the answer identifies the missing information. |
| Does a change generalize? | Compare the old and new versions on the same held-out cases. Break down results by language and query type so a higher average cannot hide a Khmer regression. |

**Worked example.** A user asks “ពេល download game សំឡេង Zoom ដាច់ៗ។ តើធ្វើម៉េច?” Label the passage that explains how to test whether a download affects call quality. First inspect the retriever output. Then inspect what reached the model. If the right text arrived but the assistant still declares a definite cause, test a prompt that asks for one discriminating diagnostic step. A source can support a test without proving what happened on this particular network.

## 7. Release and operate the system

- Version the prompt, model, embedding configuration, and index together. Save the evaluation results for each release so a regression can be traced and a previous configuration restored.
- Trace individual stages. Record a request ID, retrieved source IDs, model and index versions, token usage when available, errors, and retrieval/generation latency. Prefer redacted examples for debugging. Restrict access to any retained source text or conversation logs.
- Measure user-visible quality alongside runtime cost. Track unsupported answers, successful resolutions, median and slow-end latency, and tokens per request. For local inference, include response time and memory usage. Optimize the slow or expensive stage observed in traces.
- Handle partial failures explicitly. If retrieval times out, surface the missing evidence. If a structured response fails validation, allow a bounded retry or return a clear failure. Include authorization scope and index version in retrieval cache keys.
- Pilot with representative cases, review failures, and turn each reproducible failure into a regression test. Re-run those tests when changing a prompt, model, splitter, or retriever.

## A first milestone for your local project

Index two router guides, one relevant and one plausible distractor. Prepare ten questions across Khmer, English, and mixed language, including two that neither guide answers. Save the supporting passage ID or expected clarification for each. Run retrieval alone, then generation with the correct passage, then the full chain. Record the first stage that fails for each question. Use those results to choose your next change.

## Further reading

- [LangChain retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)
- [LangSmith RAG evaluation tutorial](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)
- [Ollama context length](https://docs.ollama.com/context-length)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [OWASP guidance on prompt injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
