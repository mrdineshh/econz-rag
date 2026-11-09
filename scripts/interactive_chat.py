"""
scripts/interactive_chat.py

Interactive Terminal Interface for Testing Phase 7 Conversational Grounded Intelligence.

Usage:
    python scripts/interactive_chat.py

Commands:
    /reset    - Explicitly clear conversation context and start a new topic
    /state    - Display current active domains, entities, and recent turns
    /raw      - Toggle raw JSON output mode
    /help     - Show help instructions
    /exit     - Exit the chat session
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import dotenv
    dotenv.load_dotenv()
except ImportError:
    pass

from src.conversation.conversation_models import ConversationResponse
from src.conversation.conversation_store import get_conversation_store
from src.conversation.conversational_pipeline import process_conversation_turn


def print_banner():
    print("\n" + "=" * 76)
    print("  ECONZ GROUNDED RAG ASSISTANT — INTERACTIVE LOCAL TESTING")
    print("=" * 76)
    print("  Type your questions to test multi-turn conversations.")
    print("  Commands:")
    print("    /reset  - Clear context and start fresh")
    print("    /state  - Inspect active domains, entities, and context history")
    print("    /exit   - Quit the session")
    print("=" * 76 + "\n")


def format_response(resp: ConversationResponse, show_raw: bool = False):
    print("\n" + "─" * 76)
    print(f"Turn #{resp.turn_id} | Intent: {resp.resolved_query.turn_intent.value} | Latency: {resp.total_latency_ms:.0f}ms")
    print(f"Standalone Query: \"{resp.resolved_query.standalone_query}\"")
    
    if resp.resolved_query.active_domains:
        print(f"Active Domains  : {', '.join(resp.resolved_query.active_domains)}")
    if resp.resolved_query.active_entities:
        print(f"Active Entities : {', '.join(resp.resolved_query.active_entities)}")

    if resp.clarification_needed:
        print("\n[CLARIFICATION REQUEST]")
        print(f"  {resp.clarification_message}\n")
        print("─" * 76)
        return

    if resp.error:
        print(f"\n[ERROR]: {resp.error}\n")
        print("─" * 76)
        return

    gr = resp.grounded_response
    if not gr:
        print("\n[No response generated]\n")
        print("─" * 76)
        return

    if gr.out_of_scope:
        print("\n[OUT OF SCOPE]")
        print("  The query cannot be grounded in the available Econz Google Cloud knowledge base.\n")
        print("─" * 76)
        return

    print("\n[GROUNDED RESPONSE]")
    for section in gr.sections:
        print(f"\n### {section.label}")
        for claim in section.claims:
            level_tag = f"[{claim.level.value}]"
            cits = f" (Citations: {', '.join(claim.chunk_ids)})" if claim.chunk_ids else ""
            print(f"  • {level_tag} {claim.text}{cits}")

    print("\n[EVIDENCE METRICS]")
    print(f"  Summary    : {gr.evidence_summary}")
    print(f"  Model      : {gr.generation_model}")
    print(f"  Citations  : {len(gr.chunk_ids_used)} chunks used")
    if gr.chunk_ids_used:
        for cid in gr.chunk_ids_used:
            print(f"    - {cid}")

    print("─" * 76 + "\n")


def main():
    print_banner()
    store = get_conversation_store()
    conv_id = f"local_{uuid.uuid4().hex[:8]}"
    show_raw = False

    print(f"Session ID: {conv_id}\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat session.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/exit", "exit", "quit", ":q"):
            print("Goodbye!")
            break

        if user_input.lower() == "/help":
            print("\nCommands:")
            print("  /reset  - Clear context and start fresh")
            print("  /state  - Show current conversation state and active context")
            print("  /exit   - Quit\n")
            continue

        if user_input.lower() == "/reset":
            store.delete_state(conv_id)
            print(f"\n[OK] Context reset for session {conv_id}. Starting fresh.\n")
            continue

        if user_input.lower() == "/state":
            state = store.get_state(conv_id)
            if not state or not state.turns:
                print("\n[State]: Empty (no completed turns yet).\n")
            else:
                print(f"\n[State for {conv_id}]:")
                print(f"  Turn Count      : {len(state.turns)}")
                print(f"  Active Domains  : {state.active_domains}")
                print(f"  Active Entities : {state.active_entities}")
                print(f"  Last Query      : {state.last_standalone_query}")
                print(f"  Last Citations  : {state.last_chunk_ids}\n")
            continue

        try:
            resp = process_conversation_turn(
                user_query=user_input,
                conversation_id=conv_id,
                store=store,
            )
            format_response(resp, show_raw=show_raw)
        except Exception as e:
            print(f"\n[ERROR]: {e}\n")


if __name__ == "__main__":
    main()
