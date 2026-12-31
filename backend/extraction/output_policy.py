"""Per-request marker policy shared by extraction and suggested edits."""
import json
import logging
import uuid


class OutputWithheld(RuntimeError):
    """Terminal policy decision. Never include model or user text in the exception."""


def protect_prompt(prompt: str) -> tuple[str, str]:
    marker = f"CANARY_TOKEN_{uuid.uuid4().hex}"
    return f"[SECURITY: {marker}]\n{prompt}", marker


def checked_object(raw: str, marker: str, parse) -> dict:
    def reject_echo(value: str) -> None:
        if marker.casefold() in value.casefold():
            logging.getLogger(__name__).warning("Canary token detected in LLM response")
            raise OutputWithheld("Model output withheld by policy")

    # Check before parsing (including surrounding prose) and after JSON unescaping.
    if not isinstance(raw, str):
        raise ValueError("Expected a text response")
    reject_echo(raw)
    data = parse(raw)
    reject_echo(json.dumps(data, ensure_ascii=False))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data
