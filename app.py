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
from spellchecker.engine import SpellChecker

app = Flask(__name__, static_folder="frontend", static_url_path="")

# One engine instance per process (models loaded once). enable_kg is wired to a
# query flag so the UI/experiments can compare Strategy 1 vs 2.
_checker = SpellChecker(enable_kg=False)


@app.get("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.post("/api/check")
def api_check():
    payload = request.get_json(force=True)
    text = payload.get("text", "")
    result = _checker.check(text)
    print(f"[original]  {result.original_text}")
    print(f"[corrected] {result.corrected_text}")
    return jsonify(asdict(result))


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
