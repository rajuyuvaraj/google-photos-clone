#!/usr/bin/env python3
"""
main.py — Demo entry-point for the local photo indexer.

Usage
-----
    # Scan specific folders:
    python main.py "D:\\Photos" "C:\\Users\\Me\\Pictures"

    # Scan default demo folders (edit DEFAULT_FOLDERS below):
    python main.py
"""

import json
import sys

from database import PhotoDatabase
from photo_indexer import PhotoIndexer


# Fallback folders used when no CLI args are supplied.
# Edit these to match your machine.
DEFAULT_FOLDERS: list[str] = [
    # r"D:\Photos",
    # r"C:\Users\Me\Pictures",
]


def main() -> None:
    # 1. Determine which folders to scan.
    folders = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_FOLDERS
    if not folders:
        print("Usage:  python main.py <folder1> [folder2] …")
        print("   Or:  edit DEFAULT_FOLDERS in main.py and run without args.")
        sys.exit(1)

    print("=" * 60)
    print("  [*]  Local Photo Indexer - Phase 3 Demo")
    print("=" * 60)
    print()

    # 2. Initialize the database.
    db = PhotoDatabase()
    db.initialize()
    print(f"[DB] Database ready at {db.db_path}")
    print(f"[DB] Photos already indexed: {db.count_photos()}")
    print()

    # 3. Run the scan.
    indexer = PhotoIndexer(db)
    new_count, thumb_count = indexer.scan(folders)
    print()

    # 4. Summary.
    total = db.count_photos()
    unique_hashes = db.count_unique_hashes()
    duplicate_files = total - unique_hashes

    print(f"[+] New photos added     : {new_count}")
    print(f"[+] Thumbnails generated : {thumb_count}")
    print(f"[=] Total indexed        : {total}")
    print(f"[=] Unique files (hashes): {unique_hashes}")
    print(f"[!] Duplicate files      : {duplicate_files}")
    print()

    # 5. Print the first 10 rows as formatted JSON.
    first_ten = db.list_photos(limit=10)
    if first_ten:
        print("-" * 60)
        print("  First 10 indexed photos:")
        print("-" * 60)
        print(json.dumps(first_ten, indent=2, ensure_ascii=False))
    else:
        print("(no photos in database yet)")

    db.close()


if __name__ == "__main__":
    main()
