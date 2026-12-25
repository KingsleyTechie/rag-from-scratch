"""Command line usage.

    python -m rag ask docs/ "How many leave days do staff get?"
    python -m rag chat docs/
    python -m rag ask docs/ "..." --llm        (uses LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)
"""

import argparse
import sys

from .generators import LLMGenerator
from .pipeline import RAGPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("ask", "chat"):
        p = sub.add_parser(name)
        p.add_argument("folder")
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--retriever", default="hybrid", choices=["bm25", "tfidf", "hybrid"])
        p.add_argument("-k", type=int, default=4)
        p.add_argument("--llm", action="store_true", help="generate with an OpenAI compatible endpoint")
    args = parser.parse_args(argv)

    rag = RAGPipeline(args.retriever, LLMGenerator() if args.llm else None, top_k=args.k).add_folder(args.folder)
    print(f"Indexed {len(rag.chunks)} chunks from {args.folder}\n")
    if args.cmd == "ask":
        print(rag.ask(args.question))
        return 0
    print("Type a question, or 'exit' to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if q:
            print(rag.ask(q))
    return 0


if __name__ == "__main__":
    sys.exit(main())
