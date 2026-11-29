
"""Human-in-the-loop approval and resume demonstration."""

from langgraph.types import Command
from approval_graph import approval_app


def run_approval_demo(decision, thread_id):
    config = {"configurable": {"thread_id": thread_id}}

    start = {
        "question": "What is LangGraph?",
        "notes": "",
        "summary": "",
        "score": 0,
        "loops": 0,
        "approved": False,
        "sent": False,
    }

    print(f"\nStarting workflow: {thread_id}")

    # Start workflow and pause at approval
    approval_app.invoke(start, config=config)

    snapshot = approval_app.get_state(config)

    print("Paused at:", snapshot.next)
    print("Report sent yet:", snapshot.values.get("sent", False))

    # Resume using human decision
    result = approval_app.invoke(
        Command(resume=decision),
        config=config
    )

    print("\nDecision:", decision)
    print("Final state:", result)
    print("Report sent:", result.get("sent", False))


if __name__ == "__main__":
    decision = input("Enter approval decision (approve/reject): ").strip().lower()

    if decision not in ("approve", "reject"):
        print("Invalid decision. Enter approve or reject.")
    else:
        run_approval_demo(decision, f"demo-{decision}")
