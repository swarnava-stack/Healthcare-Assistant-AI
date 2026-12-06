"""Local dev entry. The launcher uses `flask --app run:app run`, but you can
also run this directly:  python run.py"""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    print("API on http://127.0.0.1:5000   health: /api/health")
    app.run(debug=True, port=5000, host="127.0.0.1")
