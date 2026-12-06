"""Flask app factory."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

def create_app(serve_frontend: bool = True) -> Flask:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_path)
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-only")
    app.config["MAX_CONTENT_LENGTH"] = 26 * 1024 * 1024

    origins = [o.strip() for o in
               os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")]
    CORS(app, resources={r"/api/*": {"origins": origins}})

    from . import auth, db, routes
    auth.init_app(app)
    db.init_app(app)
    app.register_blueprint(routes.bp)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": "file too large (max 25 MB)"}), 413

    @app.errorhandler(404)
    def not_found(_):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": f"server error: {type(e).__name__}"}), 500

    # Serve the built React app if it exists, so the whole thing runs on one port.
    dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
    if serve_frontend and os.path.isdir(dist):
        @app.get("/")
        def index():
            return send_from_directory(dist, "index.html")

        @app.get("/<path:path>")
        def static_files(path):
            if path.startswith("api/"):
                return jsonify({"error": "not found"}), 404
            full = os.path.join(dist, path)
            if os.path.isfile(full):
                return send_from_directory(dist, path)
            return send_from_directory(dist, "index.html")

    return app
