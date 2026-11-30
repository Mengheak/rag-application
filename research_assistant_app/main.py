from langchain_core.documents import Document

from research_assistant_app.research_assistant import AIResearchAssistant

if __name__ == "__main__":

    assistant = AIResearchAssistant()

    policy_docs = [
        Document(
            page_content=(
                "Mekong Digital — Remote Work Policy\n\n"
                "Full-time employees may work remotely up to two days per week. "
                "They must submit a request to their team lead at least one working "
                "day before each remote workday. The team lead must approve it.\n\n"
                "During their first 30 calendar days, employees must work on-site, "
                "even if their team lead approves remote work."
            ),
            metadata={"source": "remote_work_policy.md", "category": "remote_work"},
        ),
        Document(
            page_content=(
                "Mekong Digital — Equipment Reimbursement Policy\n\n"
                "Employees may claim up to $150 per calendar year for a keyboard, "
                "mouse, or monitor. They must get written approval from their team "
                "lead before buying the item.\n\n"
                "Employees must submit the receipt to Finance within 14 calendar "
                "days of purchase. Personal phone bills are not reimbursable."
            ),
            metadata={"source": "equipment_policy.md", "category": "equipment"},
        ),
        Document(
            page_content=(
                "Mekong Digital — Professional Training Policy\n\n"
                "After completing 90 calendar days of employment, employees may "
                "request up to $300 per calendar year for job-related courses. "
                "The department manager must approve the course before enrollment.\n\n"
                "The training budget is separate from the equipment budget. "
                "Unused training funds expire at the end of the calendar year."
            ),
            metadata={"source": "training_policy.md", "category": "training"},
        ),
    ]

    session_id = "document_rag"

    existing_sources = set(assistant.list_sources())
    new_docs = [
        doc for doc in policy_docs
        if doc.metadata["source"] not in existing_sources
    ]

    if new_docs:
        assistant.add_documents(new_docs)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            continue

        result = assistant.ask_structured(
            question=question,
            session_id=session_id,
            use_advanced=False,
        )

        print(f"\nAI: {result.answer}")
        print(f"Confidence: {result.confidence}")

        if result.sources:
            print(f"Sources: {', '.join(result.sources)}")

        if result.follow_up_questions:
            print("\nSuggested follow-up questions:")
            for suggestion in result.follow_up_questions:
                print(f"  - {suggestion}")
