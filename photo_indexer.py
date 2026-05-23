"""
photo_indexer.py — Recursively scan directories and index image files.

This module is the core scanning engine.  It walks one or more root
directories, filters for supported image extensions, collects file
metadata, and bulk-inserts new entries into the PhotoDatabase.
"""

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image

from database import PhotoDatabase


# Ensure thumbnails directory exists.
THUMBNAILS_DIR = Path(__file__).parent / "thumbnails"


# Supported image extensions (lower-case, with leading dot).
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".webp",
})


class PhotoIndexer:
    """Scans directories for images and writes metadata to the DB."""

    def __init__(self, db: PhotoDatabase) -> None:
        self.db = db
        THUMBNAILS_DIR.mkdir(exist_ok=True)
        self.new_thumbnails = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_file_hash(path: str, chunk_size: int = 1024 * 1024) -> str:
        """Compute SHA-256 hash of a file reading in chunks."""
        hasher = hashlib.sha256()
        with open(path, 'rb') as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    def scan(self, folders: Iterable[str | Path]) -> Tuple[int, int]:
        """
        Recursively scan *folders* for image files and index them.

        Parameters
        ----------
        folders : iterable of str or Path
            Root directories to scan.

        Returns
        -------
        tuple
            (Number of new photos added, Number of new thumbnails generated)
        """
        records: list[tuple] = []
        self.new_thumbnails = 0

        # Pre-fetch existing metadata to avoid N+1 DB queries and skip unchanged files
        existing_files = self.db.get_all_file_metadata()

        for folder in folders:
            folder = Path(folder).resolve()
            if not folder.is_dir():
                print(f"[WARN] Skipping non-existent directory: {folder}")
                continue

            print(f"[SCAN] Walking {folder} …")
            for dirpath, _dirnames, filenames in os.walk(folder):
                for fname in filenames:
                    ext = Path(fname).suffix.lower()
                    if ext not in SUPPORTED_EXTENSIONS:
                        continue

                    full_path = Path(dirpath) / fname
                    try:
                        record = self._build_record(full_path, existing_files.get(str(full_path)))
                        records.append(record)
                    except OSError as exc:
                        # Permission errors, broken symlinks, etc.
                        print(f"[WARN] Could not read {full_path}: {exc}")

        if not records:
            print("[INFO] No new image files discovered.")
            return 0, self.new_thumbnails

        new_count = self.db.insert_photos_bulk(records)
        print(f"[INFO] Discovered {len(records)} image(s), "
              f"inserted {new_count} new record(s).")
        return new_count, self.new_thumbnails

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_record(self, path: Path, existing_data: dict | None) -> tuple:
        """
        Collect filesystem metadata, image details, and content hash for a single file.
        Skips expensive operations (hashing/Pillow) if file is unmodified since last index.

        Returns
        -------
        tuple
            (file_path, file_name, size_bytes, created_at, modified_at, width, height, format, thumbnail_path, file_hash)
        """
        stat = path.stat()
        file_path = str(path)
        file_name = path.name
        size_bytes = stat.st_size

        created_at = datetime.fromtimestamp(
            stat.st_ctime, tz=timezone.utc
        ).isoformat()
        modified_at = datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat()

        # Phase 3 fast-path: Skip hashing and image processing if unmodified
        if (
            existing_data
            and existing_data.get("modified_at") == modified_at
            and existing_data.get("size_bytes") == size_bytes
            and existing_data.get("file_hash")
        ):
            # We must fetch the full row to reuse everything
            row = self.db.get_photo_by_path(file_path) if hasattr(self.db, 'get_photo_by_path') else None
            # If we don't have the full row, we'll still avoid re-hashing but need to fetch other data
            # Wait, `get_all_file_metadata` only fetched limited fields. 
            # I'll just use the DB to fetch the full existing row to copy it completely.
            existing_full = self.db.connect().execute("SELECT * FROM photos WHERE file_path = ?", (file_path,)).fetchone()
            if existing_full:
                row = dict(existing_full)
                return (
                    row["file_path"], row["file_name"], row["size_bytes"], row["created_at"], row["modified_at"],
                    row["width"], row["height"], row["format"], row["thumbnail_path"], row["file_hash"]
                )

        width, height, img_format, thumbnail_path, file_hash = None, None, None, None, None

        # Compute content hash for Phase 3
        try:
            file_hash = self._compute_file_hash(file_path)
        except Exception as exc:
            print(f"[WARN] Failed to compute hash for {file_path}: {exc}")

        try:
            with Image.open(path) as img:
                width, height = img.size
                img_format = img.format

                # Generate a stable thumbnail filename using SHA-256 of the file path
                path_hash = hashlib.sha256(file_path.encode("utf-8")).hexdigest()
                thumb_filename = f"{path_hash}.jpg"
                thumb_path = THUMBNAILS_DIR / thumb_filename

                thumbnail_path = str(thumb_path)

                # Generate thumbnail only if it doesn't already exist
                if not thumb_path.exists():
                    img.thumbnail((256, 256))
                    thumb_img = img.convert("RGB")
                    thumb_img.save(thumb_path, "JPEG", quality=85)
                    self.new_thumbnails += 1

        except Exception as exc:
            print(f"[WARN] Failed to process image metadata/thumbnail for {file_path}: {exc}")

        return (file_path, file_name, size_bytes, created_at, modified_at, width, height, img_format, thumbnail_path, file_hash)
