"""Backward-compatible import path for the provider-independent interview client."""
from services.llm_client import InterviewAIError, generate_json

__all__ = ["InterviewAIError", "generate_json"]
