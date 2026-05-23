"""
face_clusterer.py — Cluster face embeddings into person groups using DBSCAN.

Loads all face embeddings from the database, runs DBSCAN with cosine distance,
and writes person/cluster assignments back to the DB.

Can be run standalone:
    python face_clusterer.py

Or imported:
    from face_clusterer import cluster_faces
    n_persons = cluster_faces(db)
"""

import struct
import numpy as np
from sklearn.cluster import DBSCAN

from database import PhotoDatabase


def _blob_to_embedding(blob: bytes, dim: int = 512) -> np.ndarray:
    """Convert a raw float32 BLOB back to a numpy array."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def cluster_faces(
    db: PhotoDatabase,
    eps: float = 0.7,
    min_samples: int = 2,
) -> int:
    """
    Cluster all face embeddings into person groups using DBSCAN.

    Parameters
    ----------
    db : PhotoDatabase
        Initialized database connection.
    eps : float
        DBSCAN neighborhood radius (cosine distance).
        Lower = stricter grouping.  0.7 is a good starting point.
    min_samples : int
        Min faces to form a cluster.

    Returns
    -------
    int
        Number of person clusters created.
    """
    print("[CLUSTER] Loading face embeddings from DB …")
    raw = db.get_all_embeddings()

    # Filter out sentinel faces (no embedding) and zero-bbox markers
    valid = [(fid, blob) for fid, blob in raw if blob and len(blob) > 0]

    if len(valid) < min_samples:
        print(f"[CLUSTER] Only {len(valid)} face(s) with embeddings — need at least {min_samples}. Skipping.")
        return 0

    face_ids = [fid for fid, _ in valid]
    embeddings = np.array([_blob_to_embedding(blob) for _, blob in valid])

    # L2-normalize for cosine distance (DBSCAN metric='euclidean' on
    # L2-normalized vectors is equivalent to cosine distance)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings_norm = embeddings / norms

    print(f"[CLUSTER] Running DBSCAN on {len(embeddings_norm)} embeddings (eps={eps}, min_samples={min_samples}) …")
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
    labels = clustering.fit_predict(embeddings_norm)

    # Count unique clusters (label -1 = noise / unclustered)
    unique_labels = set(labels)
    unique_labels.discard(-1)
    n_clusters = len(unique_labels)
    n_noise = (labels == -1).sum()

    print(f"[CLUSTER] Found {n_clusters} person cluster(s), {n_noise} unclustered face(s).")

    # Clear old person data and write new clusters
    print("[CLUSTER] Writing person clusters to DB …")
    db.clear_persons()

    persons_created = 0
    for cluster_label in sorted(unique_labels):
        mask = labels == cluster_label
        cluster_face_ids = [face_ids[i] for i in range(len(face_ids)) if mask[i]]

        person_id = db.insert_person(label=None)
        db.bulk_link_faces_to_person(cluster_face_ids, person_id)
        persons_created += 1

    print(f"[CLUSTER] Done — {persons_created} person(s) created.")
    return persons_created


# ------------------------------------------------------------------
# Standalone entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    db = PhotoDatabase()
    db.initialize()

    print("=" * 60)
    print("  [*]  Face Clustering — Phase 4")
    print("=" * 60)
    print()

    n = cluster_faces(db)

    print()
    print(f"[=] Total persons : {n}")
    print(f"[=] Total faces   : {db.count_faces()}")

    db.close()
