"""Command-line entry point.

    python app.py ingest                 # build the index from ./data
    python app.py ask "What is a VPC?"   # ask one question
    python app.py chat                   # ask many questions in a loop
"""

import argparse
import logging
import os

from rag.config import settings
from rag.pipeline import ask, ingest


def print_answer(question: str) -> None:
    answer = ask(question, settings)
    print(f"\n{answer.text}\n")
    if answer.sources:
        print("Sources:")
        for i, r in enumerate(answer.sources, 1):
            print(f"  [{i}] {r.chunk.source}  (score {r.score:.2f})")
    print()


def setup_logging() -> None:
    """Logs go to stderr so they never mix with the answer on stdout.

    RAG_LOG_LEVEL=DEBUG also shows every retrieved chunk with its score,
    which is the fastest way to debug a wrong answer.
    """
    logging.basicConfig(
        level=os.getenv("RAG_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Calm RAG - ask questions about your own documents")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Read ./data and build the search index")
    ask_p = sub.add_parser("ask", help="Ask a single question")
    ask_p.add_argument("question")
    sub.add_parser("chat", help="Ask questions in a loop (Ctrl+C to quit)")
    args = parser.parse_args()

    if args.command == "ingest":
        ingest(settings)
    elif args.command == "ask":
        print_answer(args.question)
    else:
        try:
            while True:
                q = input("You: ").strip()
                if q:
                    print_answer(q)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")


if __name__ == "__main__":
    main()
