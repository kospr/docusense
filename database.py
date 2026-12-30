import sqlite3
from typing import List, Tuple, Optional

class DatabaseManager:
    def __init__(self, db_path: str = "docusense.db") -> None:
        self.db_path = db_path
        self._init_tables()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_tables(self) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    subject TEXT DEFAULT "Общее",
                    pages_count INTEGER NOT NULL,
                    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    page_num INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES Documents(id) ON DELETE CASCADE
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    page_num INTEGER NOT NULL,
                    full_text TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES Documents(id) ON DELETE CASCADE
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS SearchHistory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    top_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def add_document(self, title: str, subject: str, pages_count: int) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO Documents (title, subject, pages_count) VALUES (?, ?, ?)",
                (title, subject, pages_count),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def add_pages_and_chunks(
        self,
        pages_data: List[Tuple[int, int, str]],
        chunks_data: List[Tuple[int, int, int, str, bytes]],
    ) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                "INSERT INTO Pages (doc_id, page_num, full_text) VALUES (?, ?, ?)",
                pages_data,
            )
            cursor.executemany(
                "INSERT INTO Chunks (doc_id, page_num, chunk_index, content, embedding) VALUES (?, ?, ?, ?, ?)",
                chunks_data,
            )
            conn.commit()

    def get_all_chunks(self, subject_filter: Optional[str] = None) -> List[Tuple[int, str, str, int, str, bytes]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if subject_filter and subject_filter not in ("Общее", "Все предметы"):
                cursor.execute("""
                    SELECT Documents.id, Documents.title, Documents.subject, Chunks.page_num, Chunks.content, Chunks.embedding
                    FROM Chunks
                    JOIN Documents ON Chunks.doc_id = Documents.id
                    WHERE Documents.subject = ?
                """, (subject_filter,))
            else:
                cursor.execute("""
                    SELECT Documents.id, Documents.title, Documents.subject, Chunks.page_num, Chunks.content, Chunks.embedding
                    FROM Chunks
                    JOIN Documents ON Chunks.doc_id = Documents.id
                """)
            return cursor.fetchall()

    def get_page_text(self, doc_id: int, page_num: int) -> str:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT full_text FROM Pages WHERE doc_id = ? AND page_num = ?",
                (doc_id, page_num),
            )
            row = cursor.fetchone()
            return row[0] if row else ""

    def get_documents(self) -> List[Tuple[int, str, str, int]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, title, subject, pages_count FROM Documents ORDER BY id DESC")
            return cursor.fetchall()

    def delete_document(self, doc_id: int) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM Documents WHERE id = ?", (doc_id,))
            conn.commit()

    def log_search(self, query: str, top_score: float) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO SearchHistory (query, top_score) VALUES (?, ?)",
                (query, top_score),
            )
            conn.commit()
