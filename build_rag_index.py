#!/usr/bin/env python3
"""Build or rebuild the local Chroma retrieval index."""
from rag import build_index


if __name__ == "__main__":
    print(build_index(force=True))
