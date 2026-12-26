"""Backward-compatible CLI entry point for Gemini document embeddings."""
from app.embeddings.gemini import main


if __name__ == "__main__":
    raise SystemExit(main())
