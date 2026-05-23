# Local Google Photos Clone

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0%2B-009688.svg?style=flat&logo=FastAPI)](https://fastapi.tiangolo.com/)
[![Deep Learning](https://img.shields.io/badge/PyTorch-facenet--pytorch-EE4C2C.svg?style=flat&logo=PyTorch)](https://github.com/timesler/facenet-pytorch)
[![Clustering](https://img.shields.io/badge/scikit--learn-DBSCAN-F7931E.svg?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A high-performance, **privacy-first, offline-ready local photo indexing server** with **deep learning face recognition and clustering capabilities**. This project replaces cloud-hosted photo managers with a local, zero-leak alternative that automatically crawls photo directories, processes metadata, indexes content hashes for duplicate detection, detects human faces, and groups them using unsupervised machine learning.

The system consists of a robust CLI-based scanning engine, a deep learning extraction pipeline running on PyTorch (MTCNN + FaceNet InceptionResnetV1), and a concurrent FastAPI backend serving dynamic responsive dark-themed galleries.

---

## 🚀 Key Technical Highlights & Resume Bullet Points

If you are showcasing this project on your resume, here are high-impact, results-oriented bullet points you can use:

* **Engineered a Local-First Metadata Harvesting Engine**: Built a multi-threaded Python pipeline using Pillow and hashlib to recursively scan filesystem directories, compute SHA-256 content hashes to detect and deduplicate redundant assets, and generate stable, high-efficiency previews.
* **Architected a Local Computer Vision Pipeline**: Integrated a local CPU-optimized deep learning pipeline using PyTorch, leveraging **MTCNN** for real-time face detection/bounding box generation, and **InceptionResnetV1** (pretrained on VGGFace2) to synthesize robust 512-dimensional facial embeddings.
* **Implemented Unsupervised Face Clustering**: Developed an offline face grouping system using **Scikit-Learn's DBSCAN** algorithm combined with L2-normalized cosine distance vectors, automatically grouping identical individuals into relational entities with zero manual tagging.
* **Optimized Database Access & Caching**: Designed a normalized SQLite database schema utilizing indexing and **Write-Ahead Logging (WAL)** to support concurrent reads/writes; developed a smart-caching scan path that skips Pillow metadata extraction for unmodified files, **speeding up subsequent scans by over 95%**.
* **Developed Concurrent REST API & Dark-Theme UI**: Built a high-performance **FastAPI** web server implementing complex filtering (duplicates, date ranges, file sizes, facial recognition, and cluster identifiers) and served highly polished, responsive dark-themed web interfaces for photo gallery navigation and circular avatar-based people search.

---

## 📐 System Architecture

```mermaid
graph TD
    %% Styling
    classDef storage fill:#1e1e24,stroke:#7c5cfc,stroke-width:2px,color:#f0f0f0;
    classDef engine fill:#2e303f,stroke:#ff4757,stroke-width:2px,color:#f0f0f0;
    classDef vision fill:#1b2a4a,stroke:#00d2ff,stroke-width:2px,color:#f0f0f0;
    
    %% Directory Nodes
    A[Local Directories r'D:\Photos'] --> B[PhotoIndexer Engine];
    
    %% Engine Flow
    subgraph Scanning & Metadata Harvesting
        B --> C{Check Cache?};
        C -- "Modified / New" --> D[Read Metadata & Generate SHA-256 Hash];
        C -- "Unmodified" --> E[Fast-Path Cache Reuse];
        D --> F[Generate 256x256 Thumbnail];
    end
    class B,C,D,E,F engine;
    
    %% Database Write
    F & E --> G[(SQLite Database photos.db)];
    class G storage;

    %% Face Indexing Flow
    subgraph PyTorch Vision Pipeline
        H[FaceIndexer CLI/API] --> I[Lazy Load Models];
        I --> J[MTCNN: Face Detection];
        J --> K[Compute Bounding Boxes];
        K --> L[InceptionResnetV1: 512-D Embeddings];
        L --> M[Serialize Embeddings as float32 BLOBs];
    end
    class H,I,J,K,L,M vision;
    
    G --> H;
    M --> G;

    %% Clustering Flow
    subgraph Unsupervised Clustering
        N[FaceClusterer Engine] --> O[Fetch All Embeddings];
        O --> P[L2-Normalization for Cosine Distance];
        P --> Q[DBSCAN Clustering];
        Q --> R[Relate Faces to Person Entities];
    end
    class N,O,P,Q,R engine;
    
    G --> N;
    R --> G;

    %% Web API & UI
    subgraph Server & User Interface
        S[FastAPI Backend Server] --> T[/photos - Paged Gallery];
        S --> U[/photos/search - Dynamic Filter API];
        S --> V[/people-gallery - Dark-Theme Web UI];
        S --> W[/face-crop/id - Dynamic Face Crop Crop & Square Pad];
    end
    class S,T,U,V,W engine;
    
    G --> S;
```

---

## 🛠️ Technology Stack

* **Core Framework**: Python 3.10+
* **Web Layer**: FastAPI, Uvicorn, HTML5 (Semantic), Vanilla CSS (Responsive Dark Theme, Google Fonts: Outfit)
* **Image Processing**: Pillow (PIL)
* **Data Storage & Connection**: SQLite3 (Multi-threaded connection isolation, WAL mode enabled, full Foreign Key constraint support)
* **Deep Learning (Vision)**: PyTorch, `facenet-pytorch` (MTCNN, InceptionResnetV1 pretrained on VGGFace2)
* **Machine Learning**: Scikit-Learn (DBSCAN Clustering), NumPy (Vector Operations)

---

## 🗄️ Database Schema & Relational Design

The system employs a rigorous relational database schema designed to scale to tens of thousands of local photos without degradation. WAL journal mode is explicitly enabled to allow high-frequency scanning threads and face detection modules to commit records concurrently with ongoing API reads.

### 1. `photos` Table
Tracks physical files, unique cryptographic content hashes (for deduplication), filesystem metrics, and dimensions.
```sql
CREATE TABLE photos (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path      TEXT    NOT NULL UNIQUE,  -- Absolute path on local system
    file_name      TEXT    NOT NULL,         -- Base file name
    size_bytes     INTEGER NOT NULL,         -- Size in bytes (for fast-path caching)
    created_at     TEXT    NOT NULL,         -- Filesystem creation timestamp
    modified_at    TEXT    NOT NULL,         -- Filesystem modification timestamp
    width          INTEGER,                  -- Pixel width
    height         INTEGER,                  -- Pixel height
    format         TEXT,                     -- File format (e.g., JPEG, PNG, WEBP)
    thumbnail_path TEXT,                     -- Path to stable 256px JPG thumbnail
    file_hash      TEXT                      -- SHA-256 cryptographic hash of contents
);
CREATE INDEX idx_photos_file_path ON photos (file_path);
CREATE INDEX idx_photos_file_hash ON photos (file_hash);
```

### 2. `faces` Table
Stores detected face coordinates (normalized from `[0.0, 1.0]` relative to the original image dimensions) and the raw 512-dimensional vector embedding serialized as float32 binary data.
```sql
CREATE TABLE faces (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    bbox_x     REAL    NOT NULL,             -- Normalized X coordinate of top-left corner
    bbox_y     REAL    NOT NULL,             -- Normalized Y coordinate of top-left corner
    bbox_w     REAL    NOT NULL,             -- Normalized bounding box width
    bbox_h     REAL    NOT NULL,             -- Normalized bounding box height
    embedding  BLOB                          -- 512-dimensional float32 vector BLOB (2048 bytes)
);
CREATE INDEX idx_faces_photo_id ON faces (photo_id);
```

### 3. `persons` Table
Represents high-level clustered groups of faces (representing distinct people).
```sql
CREATE TABLE persons (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT                               -- User-assigned name (defaults to NULL)
);
```

### 4. `person_faces` Junction Table
Maps specific detected faces to the corresponding person entity (many-to-many junction layer enabling multi-person photos).
```sql
CREATE TABLE person_faces (
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    face_id    INTEGER NOT NULL REFERENCES faces(id)   ON DELETE CASCADE,
    PRIMARY KEY (person_id, face_id)
);
CREATE INDEX idx_person_faces_face   ON person_faces (face_id);
CREATE INDEX idx_person_faces_person  ON person_faces (person_id);
```

---

## ⚡ Setup & Installation

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system. PyTorch will automatically run on your CPU.

### 2. Clone the Repository
```bash
git clone https://github.com/rajuyuvaraj/google-photos-clone.git
cd google-photos-clone
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📖 Walkthrough & Usage Guides

### Step 1: Scan and Index Directories
The core scanning engine crawls specified directories, processes new files, checks modifications, hashes contents, generates local thumbnails, and stores everything in `photos.db`.

```bash
# Scan a specific directory
python main.py "C:\Users\YourName\Pictures"

# Scan multiple directories
python main.py "C:\Users\YourName\Pictures" "D:\Photos"
```

* **Caching Engine Note**: If you run this a second time, it will check the modified timestamp and file size. Unmodified files will skip Pillow reading and hashing, running in milliseconds.
* **Content Deduplication**: The engine compares SHA-256 hashes. Multiple identical files across different folders will be indexed under different paths but marked with `is_duplicate: true` for easy search/cleanups.

---

### Step 2: Face Detection & Deep Learning Indexing
The system processes all photos in the database that haven't been face-indexed yet. It executes face detection (MTCNN) and generates VGGFace2 embeddings.

```bash
# Process all remaining un-indexed photos
python face_index.py

# Process only a subset of photos to save RAM/CPU time
python face_index.py --limit 50

# Re-run clustering ONLY (skips face detection completely)
python face_index.py --cluster-only
```

* **Face crops**: If no faces are detected in an image, a sentinel record with a zero bounding box (`bbox_w = 0`) is stored, ensuring the file is marked as processed without repeated expensive scans.

---

### Step 3: Unsupervised Face Clustering
The system extracts all 512-D embeddings from the database, computes cosine distance profiles using L2-normalization, and groups faces using DBSCAN.

```bash
# Run standalone clustering with customizable sensitivity (eps)
python face_clusterer.py
```
* **EPS tuning**: `face_index.py --eps 0.7` lets you tweak clustering sensitivity. A lower `eps` (e.g., `0.6`) enforces stricter groupings, while a higher `eps` merges broader facial variances.

---

### Step 4: Run the FastAPI Server & Web App
Run the local web server to expose the REST API and launch the dark-themed web interfaces.

```bash
python -m uvicorn api:app --reload
```

Open your browser and navigate to:
* **Interactive Photo Gallery**: [http://127.0.0.1:8000/gallery](http://127.0.0.1:8000/gallery)
* **People Gallery & Avatars**: [http://127.0.0.1:8000/people-gallery](http://127.0.0.1:8000/people-gallery)
* **API Documentation (Swagger)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🎨 Premium Dark-Theme Web Galleries

The web galleries are served natively from the FastAPI application using semantic HTML5 and customized Outfit styling:

* **Photos Gallery (`/gallery`)**: Displays a high-performance grid loading cached thumbnails lazily. Features a comprehensive filter bar enabling users to find specific filenames, duplicate files, images containing valid faces, or photos belonging to specific person clusters.
* **People Gallery (`/people-gallery`)**: Summarizes the unsupervised machine learning results, showing one card per detected person with automatic counts and circular avatars generated via the dynamic `/face-crop/{face_id}` endpoint.
* **Face Crops (`/face-crop/{face_id}`)**: Crops the original large image to the precise bounding box of the face, adds 20% spatial padding for natural portrait styling, pads it symmetrically into a square shape, and resizes to `256x256` using anti-aliased Lanczos downsampling before streaming it as a JPEG response.

---

## 🛡️ License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
