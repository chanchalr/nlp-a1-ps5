"""Flask entry point: serves the frontend and the /api/check endpoint.

    GET  /            -> frontend/index.html
    POST /api/check   -> {"text": "..."} -> CheckResult as JSON

The endpoint also prints the original vs corrected text to the terminal, which
the assignment asks for explicitly.
"""

from __future__ import annotations

from dataclasses import asdict

from flask import Flask, jsonify, request, send_from_directory

import config
from checker.engine import SpellChecker

app = Flask(__name__, static_folder="frontend", static_url_path="")

# One engine instance per strategy, each loaded on first use and reused after.
# Strategy 1 (enable_kg=False) is lexical + contextual only; Strategy 2
# (enable_kg=True) adds the knowledge-graph boost. The request's enable_kg flag
# selects between them so the UI can compare the two.
_checkers: dict[bool, SpellChecker] = {}


def _get_checker(enable_kg: bool) -> SpellChecker:
    if enable_kg not in _checkers:
        _checkers[enable_kg] = SpellChecker(enable_kg=enable_kg)
    return _checkers[enable_kg]


@app.get("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.post("/api/check")
def api_check():
    payload = request.get_json(force=True)
    text = payload.get("text", "")
    enable_kg = bool(payload.get("enable_kg", False))
    result = _get_checker(enable_kg).check(text)
    print(f"[original]  {result.original_text}")
    print(f"[corrected] {result.corrected_text}")
    return jsonify(asdict(result))


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
