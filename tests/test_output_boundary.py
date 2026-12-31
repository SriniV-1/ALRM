"""No live model, authentication service or retrieval database required."""
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.extraction import extractor
from backend.extraction.output_policy import OutputWithheld
from backend.redline import generator

TEXT = "Each party is liable for up to ten dollars in direct losses."
BENCH = SimpleNamespace(clause_type="liability", user_extraction={})


def echo(prompt, **kwargs):
    marker = re.search(r"CANARY_TOKEN_\w+", prompt)[0]
    return json.dumps({"summary": "PRIVATE", "suggestions": [{"proposed_text": marker}]}).replace(
        "CANARY", r"\u0043ANARY"
    )


class OutputTests(unittest.TestCase):
    @patch.dict("os.environ", LLM_BACKEND="mock")
    def test_extraction_stops_before_retry_or_validation(self):
        with patch.object(extractor, "_call_llm", side_effect=echo) as model, \
                self.assertLogs(level="WARNING") as logs, self.assertRaises(OutputWithheld):
            extractor.extract_clause(TEXT)
        model.assert_called_once()
        self.assertNotIn("PRIVATE", str(logs.output))
        self.assertNotIn("TOKEN_", str(logs.output))

    @patch.object(generator, "_build_market_context", return_value="")
    def test_redline(self, _):
        with patch.object(generator, "_call_llm", side_effect=echo), self.assertRaises(OutputWithheld):
            generator.generate_redlines(TEXT, BENCH)
        with patch.object(generator, "_call_llm", return_value='{"summary":"OK"}'):
            self.assertEqual(generator.generate_redlines(TEXT, BENCH).summary, "OK")

    def test_malformed(self):
        for raw in ("PRIVATE garbage", "[]", "null"):
            with patch.object(extractor, "_call_llm", return_value=raw), \
                    self.assertLogs(level="WARNING") as logs:
                self.assertIsNone(extractor.extract_clause(TEXT, max_retries=1))
            self.assertNotIn("PRIVATE", str(logs.output))


def test_api_response():
    from fastapi.testclient import TestClient
    from backend.main import app
    client = TestClient(app)
    with patch("backend.benchmarking.benchmarker.benchmark_clause", side_effect=OutputWithheld("PRIVATE")):
        first = client.post("/benchmark", json={"text": TEXT, "clause_type": "liability"})
    with patch("backend.benchmarking.benchmarker.benchmark_clause", return_value=BENCH), \
            patch.object(generator, "_build_market_context", return_value=""), \
            patch.object(generator, "_call_llm", side_effect=echo):
        second = client.post("/redline", json={"text": TEXT, "clause_type": "liability"})
    for response in (first, second):
        assert response.status_code == 502
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {"code": "output_withheld", "detail": "The model response was withheld for safety."}
