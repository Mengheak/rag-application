import sqlite3
from contextlib import closing
from pathlib import Path


class History:
    """Save completed exchanges atomically, keeping concurrent sessions separate."""

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY, session TEXT NOT NULL,
                question TEXT NOT NULL, answer TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS turns_session ON turns(session, id)")

    def read(self, session: str, limit: int = 50):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT question, answer FROM turns WHERE session=? ORDER BY id DESC LIMIT ?",
                (session, limit),
            ).fetchall()
        return [{"question": q, "answer": a} for q, a in reversed(rows)]

    def save(self, session: str, question: str, answer: str):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO turns(session, question, answer) VALUES (?, ?, ?)",
                       (session, question, answer))
