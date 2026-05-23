"""
database.py — SQLite database layer for the local photo indexer.

Handles connection management, schema creation, and all CRUD operations
for the indexed photos table.
"""

import sqlite3
import threading
from pathlib import Path
from typing import Optional


# Default database file lives next to the application code.
DEFAULT_DB_PATH = Path(__file__).parent / "photos.db"


class PhotoDatabase:
    """Thin wrapper around SQLite for the photos index."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        self._local = threading.local()

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        """Open (or return existing) database connection for the current thread."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False
            )
            conn.row_factory = sqlite3.Row          # dict-like rows
            conn.execute("PRAGMA journal_mode=WAL")  # better concurrency
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return self._local.conn

    def close(self) -> None:
        """Close the database connection if open in the current thread."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Create all tables if they don't already exist.
        Also handles simple migrations by adding missing columns for Phase 2–4."""
        conn = self.connect()

        # -- Phase 1-3: photos table -------------------------------------------
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS photos (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path      TEXT    NOT NULL UNIQUE,
                file_name      TEXT    NOT NULL,
                size_bytes     INTEGER NOT NULL,
                created_at     TEXT    NOT NULL,
                modified_at    TEXT    NOT NULL,
                width          INTEGER,
                height         INTEGER,
                format         TEXT,
                thumbnail_path TEXT,
                file_hash      TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_photos_file_path
                ON photos (file_path);
            """
        )

        # Migration: Add columns if they do not exist
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(photos)")
        existing_columns = [row["name"] for row in cursor.fetchall()]

        if "width" not in existing_columns:
            cursor.execute("ALTER TABLE photos ADD COLUMN width INTEGER")
        if "height" not in existing_columns:
            cursor.execute("ALTER TABLE photos ADD COLUMN height INTEGER")
        if "format" not in existing_columns:
            cursor.execute("ALTER TABLE photos ADD COLUMN format TEXT")
        if "thumbnail_path" not in existing_columns:
            cursor.execute("ALTER TABLE photos ADD COLUMN thumbnail_path TEXT")
        if "file_hash" not in existing_columns:
            cursor.execute("ALTER TABLE photos ADD COLUMN file_hash TEXT")

        # Create index on file_hash now that we are sure the column exists
        conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_file_hash ON photos (file_hash)")

        # -- Phase 4: faces / persons / person_faces tables --------------------
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                bbox_x     REAL    NOT NULL,
                bbox_y     REAL    NOT NULL,
                bbox_w     REAL    NOT NULL,
                bbox_h     REAL    NOT NULL,
                embedding  BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_faces_photo_id ON faces (photo_id);

            CREATE TABLE IF NOT EXISTS persons (
                id    INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT
            );

            CREATE TABLE IF NOT EXISTS person_faces (
                person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
                face_id    INTEGER NOT NULL REFERENCES faces(id)   ON DELETE CASCADE,
                PRIMARY KEY (person_id, face_id)
            );

            CREATE INDEX IF NOT EXISTS idx_person_faces_face   ON person_faces (face_id);
            CREATE INDEX IF NOT EXISTS idx_person_faces_person  ON person_faces (person_id);
            """
        )

        conn.commit()

    # ------------------------------------------------------------------
    # Write operations — photos
    # ------------------------------------------------------------------

    def insert_photo(
        self,
        file_path: str,
        file_name: str,
        size_bytes: int,
        created_at: str,
        modified_at: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        img_format: Optional[str] = None,
        thumbnail_path: Optional[str] = None,
        file_hash: Optional[str] = None,
    ) -> bool:
        """
        Insert a single photo record.

        Returns True if the row was inserted, False if it was skipped
        (duplicate file_path).
        """
        conn = self.connect()
        try:
            conn.execute(
                """
                INSERT INTO photos (
                    file_path, file_name, size_bytes, created_at, modified_at,
                    width, height, format, thumbnail_path, file_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (file_path, file_name, size_bytes, created_at, modified_at, width, height, img_format, thumbnail_path, file_hash),
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            # Duplicate file_path — skip silently.
            return False

    def insert_photos_bulk(
        self,
        records: list[tuple],
    ) -> int:
        """
        Bulk-insert photo records using INSERT OR REPLACE for deduplication.

        Each tuple: (file_path, file_name, size_bytes, created_at, modified_at,
                      width, height, format, thumbnail_path, file_hash)

        Returns the number of rows actually inserted.
        """
        conn = self.connect()
        cursor = conn.cursor()
        before = self.count_photos()
        cursor.executemany(
            """
            INSERT OR REPLACE INTO photos
                (file_path, file_name, size_bytes, created_at, modified_at,
                 width, height, format, thumbnail_path, file_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
        after = self.count_photos()
        return after - before

    # ------------------------------------------------------------------
    # Write operations — faces & persons (Phase 4)
    # ------------------------------------------------------------------

    def insert_face(
        self, photo_id: int,
        bbox_x: float, bbox_y: float, bbox_w: float, bbox_h: float,
        embedding_bytes: Optional[bytes] = None,
    ) -> int:
        """Insert a single face record. Returns the new face id."""
        conn = self.connect()
        cursor = conn.execute(
            """
            INSERT INTO faces (photo_id, bbox_x, bbox_y, bbox_w, bbox_h, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (photo_id, bbox_x, bbox_y, bbox_w, bbox_h, embedding_bytes),
        )
        conn.commit()
        return cursor.lastrowid

    def clear_persons(self) -> None:
        """Delete all person clusters (persons + person_faces). Faces are kept."""
        conn = self.connect()
        conn.execute("DELETE FROM person_faces")
        conn.execute("DELETE FROM persons")
        conn.commit()

    def insert_person(self, label: Optional[str] = None) -> int:
        """Create a new person record. Returns the new person id."""
        conn = self.connect()
        cursor = conn.execute("INSERT INTO persons (label) VALUES (?)", (label,))
        conn.commit()
        return cursor.lastrowid

    def link_face_to_person(self, face_id: int, person_id: int) -> None:
        """Link a face to a person via the person_faces junction table."""
        conn = self.connect()
        conn.execute(
            "INSERT OR IGNORE INTO person_faces (person_id, face_id) VALUES (?, ?)",
            (person_id, face_id),
        )
        conn.commit()

    def bulk_link_faces_to_person(self, face_ids: list[int], person_id: int) -> None:
        """Link multiple faces to a person in one transaction."""
        conn = self.connect()
        conn.executemany(
            "INSERT OR IGNORE INTO person_faces (person_id, face_id) VALUES (?, ?)",
            [(person_id, fid) for fid in face_ids],
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Read operations — photos
    # ------------------------------------------------------------------

    def list_photos(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Return up to *limit* photo records starting at *offset*."""
        conn = self.connect()
        rows = conn.execute(
            "SELECT * FROM photos ORDER BY id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_photos_with_duplicates(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Return photos with an attached duplicate_count."""
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT *, COUNT(*) OVER (PARTITION BY file_hash) as duplicate_count
            FROM photos
            ORDER BY id
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]

    def search_photos(
        self,
        q: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_size_kb: Optional[int] = None,
        max_size_kb: Optional[int] = None,
        has_faces: Optional[bool] = None,
        duplicates_only: Optional[bool] = None,
        person_id: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """
        Search and filter photos based on multiple criteria.
        Returns photos with their duplicate_count attached.
        """
        conn = self.connect()
        
        # We use a CTE to precalculate the duplicate count for all photos,
        # so we can filter by it before applying limit/offset.
        base_query = """
        WITH dup_photos AS (
            SELECT *, COUNT(*) OVER (PARTITION BY file_hash) as duplicate_count
            FROM photos
        )
        SELECT DISTINCT p.* 
        FROM dup_photos p
        """
        
        where_clauses = ["1=1"]
        params = []
        
        # Joins needed based on filters
        needs_faces = has_faces is not None or person_id is not None
        needs_person_faces = person_id is not None
        
        if needs_faces:
            base_query += " LEFT JOIN faces f ON f.photo_id = p.id AND f.bbox_w > 0"
        if needs_person_faces:
            base_query += " LEFT JOIN person_faces pf ON pf.face_id = f.id"

        if q:
            where_clauses.append("p.file_name LIKE ?")
            params.append(f"%{q}%")
            
        if start_date:
            where_clauses.append("p.created_at >= ?")
            params.append(start_date)
            
        if end_date:
            where_clauses.append("p.created_at <= ?")
            params.append(end_date)
            
        if min_size_kb is not None:
            where_clauses.append("p.size_bytes >= ?")
            params.append(min_size_kb * 1024)
            
        if max_size_kb is not None:
            where_clauses.append("p.size_bytes <= ?")
            params.append(max_size_kb * 1024)
            
        if duplicates_only:
            where_clauses.append("p.duplicate_count > 1")
            
        if has_faces is True:
            where_clauses.append("f.id IS NOT NULL")
        elif has_faces is False:
            # We want photos with NO real faces.
            # (Remember we insert dummy faces with bbox_w=0 for processed photos without faces)
            where_clauses.append("f.id IS NULL")
            
        if person_id is not None:
            where_clauses.append("pf.person_id = ?")
            params.append(person_id)

        full_query = base_query + " WHERE " + " AND ".join(where_clauses)
        full_query += " ORDER BY p.id DESC LIMIT ? OFFSET ?"
        
        params.extend([limit, offset])
        
        rows = conn.execute(full_query, params).fetchall()
        return [dict(row) for row in rows]

    def get_photo(self, photo_id: int) -> Optional[dict]:
        """Fetch a single photo by its ID."""
        conn = self.connect()
        row = conn.execute(
            "SELECT * FROM photos WHERE id = ?", (photo_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_all_file_metadata(self) -> dict[str, dict]:
        """Fetch all file paths with their metadata for fast duplicate checking."""
        conn = self.connect()
        rows = conn.execute(
            "SELECT file_path, modified_at, size_bytes, file_hash FROM photos"
        ).fetchall()
        return {row["file_path"]: dict(row) for row in rows}

    def count_photos(self) -> int:
        """Return total number of indexed photos."""
        conn = self.connect()
        (count,) = conn.execute("SELECT COUNT(*) FROM photos").fetchone()
        return count

    def count_unique_hashes(self) -> int:
        """Return total number of unique file hashes."""
        conn = self.connect()
        (count,) = conn.execute(
            "SELECT COUNT(DISTINCT file_hash) FROM photos WHERE file_hash IS NOT NULL"
        ).fetchone()
        return count

    def photo_exists(self, file_path: str) -> bool:
        """Check whether a photo with the given path is already indexed."""
        conn = self.connect()
        row = conn.execute(
            "SELECT 1 FROM photos WHERE file_path = ?", (file_path,)
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Read operations — faces & persons (Phase 4)
    # ------------------------------------------------------------------

    def photos_without_faces(self, limit: int | None = None) -> list[dict]:
        """Return all photos that have NOT been face-indexed yet (resume support)."""
        conn = self.connect()
        query = """
            SELECT p.* FROM photos p
            LEFT JOIN faces f ON f.photo_id = p.id
            WHERE f.id IS NULL
            ORDER BY p.id
        """
        if limit is not None:
            query += " LIMIT ?"
            rows = conn.execute(query, (limit,)).fetchall()
        else:
            rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]

    def get_faces_for_photo(self, photo_id: int) -> list[dict]:
        """Return all face records for a given photo."""
        conn = self.connect()
        rows = conn.execute(
            "SELECT id, photo_id, bbox_x, bbox_y, bbox_w, bbox_h FROM faces WHERE photo_id = ?",
            (photo_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_face(self, face_id: int) -> Optional[dict]:
        """Fetch a single face record by its ID (including embedding)."""
        conn = self.connect()
        row = conn.execute(
            "SELECT * FROM faces WHERE id = ?", (face_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_all_embeddings(self) -> list[tuple]:
        """Return (face_id, embedding_blob) for every face that has an embedding."""
        conn = self.connect()
        rows = conn.execute(
            "SELECT id, embedding FROM faces WHERE embedding IS NOT NULL"
        ).fetchall()
        return [(row["id"], row["embedding"]) for row in rows]

    def count_faces(self) -> int:
        """Return total number of detected faces."""
        conn = self.connect()
        (count,) = conn.execute("SELECT COUNT(*) FROM faces").fetchone()
        return count

    def list_persons_with_stats(self) -> list[dict]:
        """
        Return all persons with photo_count and a representative face/photo.

        Each dict has: person_id, label, photo_count,
                       representative_face_id, representative_photo_id
        """
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT
                pr.id                                AS person_id,
                pr.label,
                COUNT(DISTINCT f.photo_id)           AS photo_count,
                MIN(pf.face_id)                      AS representative_face_id
            FROM persons pr
            JOIN person_faces pf ON pf.person_id = pr.id
            JOIN faces f         ON f.id = pf.face_id
            GROUP BY pr.id
            ORDER BY photo_count DESC
            """
        ).fetchall()

        result = []
        for row in rows:
            d = dict(row)
            # Look up the photo_id for the representative face
            rep = conn.execute(
                "SELECT photo_id FROM faces WHERE id = ?",
                (d["representative_face_id"],),
            ).fetchone()
            d["representative_photo_id"] = rep["photo_id"] if rep else None
            result.append(d)
        return result

    def get_person_photos(self, person_id: int) -> list[dict]:
        """
        Return all photos (with face bboxes) for a given person.

        Each dict has all photo columns plus face_id, bbox_x/y/w/h.
        """
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT p.*, f.id AS face_id,
                   f.bbox_x, f.bbox_y, f.bbox_w, f.bbox_h
            FROM person_faces pf
            JOIN faces  f ON f.id = pf.face_id
            JOIN photos p ON p.id = f.photo_id
            WHERE pf.person_id = ?
            ORDER BY p.id
            """,
            (person_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count_persons(self) -> int:
        """Return total number of person clusters."""
        conn = self.connect()
        (count,) = conn.execute("SELECT COUNT(*) FROM persons").fetchone()
        return count
