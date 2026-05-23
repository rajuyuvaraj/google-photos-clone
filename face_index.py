#!/usr/bin/env python3
"""
face_index.py — CLI entry point for face detection, embedding, and clustering.

Usage
-----
    # Process all un-indexed photos + cluster:
    python face_index.py

    # Process only the first 50 un-indexed photos + cluster:
    python face_index.py --limit 50

    # Only run clustering (skip face detection):
    python face_index.py --cluster-only
"""

import argparse
import sys

from database import PhotoDatabase
from face_indexer import FaceIndexer
from face_clusterer import cluster_faces


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Face detection, embedding, and clustering for local photos."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Maximum number of photos to process (None = all remaining)",
    )
    parser.add_argument(
        "--cluster-only", action="store_true",
        help="Skip face detection; only run clustering on existing embeddings.",
    )
    parser.add_argument(
        "--eps", type=float, default=0.7,
        help="DBSCAN eps for clustering (default: 0.7). Lower = stricter.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  [*]  Face Indexer + Clusterer — Phase 4")
    print("=" * 60)
    print()

    # 1. Initialize DB.
    db = PhotoDatabase()
    db.initialize()
    print(f"[DB] Total photos   : {db.count_photos()}")
    print(f"[DB] Existing faces : {db.count_faces()}")
    print(f"[DB] Existing persons: {db.count_persons()}")
    print()
    
    limit = args.limit
    photos = db.photos_without_faces(limit=limit)
    print(f"[INFO] Face indexing limit: {limit if limit is not None else 'ALL remaining photos'}")
    print(f"[INFO] Photos without faces in DB: {len(photos)}")
    print()

    # 2. Face detection + embedding (unless --cluster-only).
    if not args.cluster_only:
        indexer = FaceIndexer(db)
        new_faces = indexer.index_faces(limit=args.limit)
        print()
    else:
        print("[SKIP] Face detection skipped (--cluster-only).")
        print()

    # 3. Clustering.
    n_persons = cluster_faces(db, eps=args.eps)
    print()

    # 4. Summary.
    print("-" * 60)
    print(f"[=] Total faces   : {db.count_faces()}")
    print(f"[=] Total persons : {db.count_persons()}")
    remaining = len(db.photos_without_faces())
    print(f"[=] Photos remaining (no faces): {remaining}")
    print("-" * 60)

    db.close()


if __name__ == "__main__":
    main()
