"""
face_indexer.py — Detect faces and compute embeddings for indexed photos.

Uses MTCNN for face detection and InceptionResnetV1 (pretrained on VGGFace2)
for 512-D face embeddings.  Everything runs locally on CPU.

Usage
-----
    from face_indexer import FaceIndexer
    indexer = FaceIndexer(db)
    new_faces = indexer.index_faces(limit=50)
"""

import sys
import numpy as np
import torch
from PIL import Image

from database import PhotoDatabase


class FaceIndexer:
    """Detect faces in photos and store bounding boxes + embeddings in the DB."""

    def __init__(self, db: PhotoDatabase) -> None:
        self.db = db
        self._mtcnn = None
        self._resnet = None

    # ------------------------------------------------------------------
    # Lazy model loading — only load heavy models when first needed
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        """Load MTCNN and InceptionResnetV1 on first use."""
        if self._mtcnn is not None:
            return

        from facenet_pytorch import MTCNN, InceptionResnetV1

        print("[FACE] Loading MTCNN face detector …")
        self._mtcnn = MTCNN(
            keep_all=True,
            device=torch.device("cpu"),
            min_face_size=40,          # skip very small faces
            thresholds=[0.6, 0.7, 0.7],
            post_process=True,         # normalize to [-1, 1] for resnet
        )

        print("[FACE] Loading InceptionResnetV1 embedding model …")
        self._resnet = InceptionResnetV1(pretrained="vggface2").eval()
        print("[FACE] Models ready.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_faces(self, limit: int | None = None) -> int:
        """
        Detect faces in photos that haven't been processed yet.

        Parameters
        ----------
        limit : int or None
            Max number of photos to process.  None = all remaining.

        Returns
        -------
        int
            Total number of new face records created.
        """
        self._load_models()

        photos = self.db.photos_without_faces()
        if limit is not None:
            photos = photos[:limit]

        if not photos:
            print("[FACE] All photos already face-indexed.")
            return 0

        total_faces = 0
        total = len(photos)

        for i, photo in enumerate(photos, 1):
            photo_id = photo["id"]
            file_path = photo["file_path"]

            # Progress indicator
            pct = (i / total) * 100
            sys.stdout.write(
                f"\r[FACE] [{i}/{total}] ({pct:.0f}%) Processing {photo['file_name'][:40]:<40}"
            )
            sys.stdout.flush()

            try:
                n = self._process_single_photo(photo_id, file_path)
                total_faces += n
            except Exception as exc:
                print(f"\n[WARN] Failed to process faces for {file_path}: {exc}")

        # Final newline after progress bar
        print()
        print(f"[FACE] Done — {total_faces} face(s) detected across {total} photo(s).")
        return total_faces

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _process_single_photo(self, photo_id: int, file_path: str) -> int:
        """
        Run face detection + embedding on one photo.
        Returns number of faces found.
        """
        try:
            img = Image.open(file_path).convert("RGB")
        except Exception:
            return 0

        img_width, img_height = img.size

        # Detect faces — returns (boxes, probs) or (None, None)
        boxes, probs = self._mtcnn.detect(img)

        if boxes is None or len(boxes) == 0:
            # No faces found — insert a sentinel so we don't re-process.
            # We store a "no-faces" marker by NOT inserting anything but we
            # need to mark the photo as processed.  We'll insert a dummy face
            # with bbox all zeros and no embedding.
            self.db.insert_face(photo_id, 0.0, 0.0, 0.0, 0.0, None)
            return 0

        # Get aligned face tensors for embedding
        face_tensors = self._mtcnn(img)
        if face_tensors is None:
            self.db.insert_face(photo_id, 0.0, 0.0, 0.0, 0.0, None)
            return 0

        # Ensure we have a batch dimension
        if face_tensors.dim() == 3:
            face_tensors = face_tensors.unsqueeze(0)

        # Compute embeddings in one forward pass
        with torch.no_grad():
            embeddings = self._resnet(face_tensors).numpy()

        count = 0
        for j, box in enumerate(boxes):
            if j >= len(embeddings):
                break

            x1, y1, x2, y2 = box

            # Normalize bbox to [0, 1]
            bbox_x = max(0.0, float(x1) / img_width)
            bbox_y = max(0.0, float(y1) / img_height)
            bbox_w = min(1.0, float(x2 - x1) / img_width)
            bbox_h = min(1.0, float(y2 - y1) / img_height)

            # Serialize embedding as raw float32 bytes (512 * 4 = 2048 bytes)
            emb_bytes = embeddings[j].astype(np.float32).tobytes()

            self.db.insert_face(photo_id, bbox_x, bbox_y, bbox_w, bbox_h, emb_bytes)
            count += 1

        return count
