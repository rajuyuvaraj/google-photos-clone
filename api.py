"""
api.py — FastAPI application for the local Google Photos clone.

Phase 4: Adds /people, /people/{id}, /face-crop/{id}, /cluster-faces,
         and /people-gallery endpoints.

Run with:
    python -m uvicorn api:app --reload
"""

from contextlib import asynccontextmanager
import io
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from database import PhotoDatabase


db = PhotoDatabase()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    db.initialize()
    yield
    # Shutdown
    db.close()


app = FastAPI(
    title="Local Google Photos Clone API",
    description="Phase 4 API — photos, duplicates, faces, people.",
    lifespan=lifespan,
)


# ======================================================================
# Phase 1–3 endpoints
# ======================================================================

@app.get("/photos")
def get_photos(
    page: int = Query(1, ge=1, description="Page number, starting from 1"),
    page_size: int = Query(50, ge=1, le=1000, description="Number of items per page"),
):
    """List indexed photos with pagination and duplicate flags."""
    offset = (page - 1) * page_size
    photos = db.list_photos_with_duplicates(limit=page_size, offset=offset)

    for p in photos:
        p["is_duplicate"] = p.get("duplicate_count", 0) > 1

    return photos


@app.get("/thumbnail/{photo_id}")
def get_thumbnail(photo_id: int):
    """Serve the thumbnail image file for a given photo ID."""
    photo = db.get_photo(photo_id)
    if not photo:
        raise HTTPException(status_code=404, detail="Photo not found")

    thumb_path = photo.get("thumbnail_path")
    if not thumb_path or not os.path.exists(thumb_path):
        raise HTTPException(status_code=404, detail="Thumbnail not found")

    return FileResponse(thumb_path)


@app.get("/photos/search")
def search_photos(
    q: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_size_kb: Optional[int] = None,
    max_size_kb: Optional[int] = None,
    has_faces: Optional[bool] = None,
    duplicates_only: Optional[bool] = None,
    person_id: Optional[int] = None,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(500, ge=1, le=1000),
):
    """Filter and search photos."""
    offset = (page - 1) * page_size
    photos = db.search_photos(
        q=q,
        start_date=start_date,
        end_date=end_date,
        min_size_kb=min_size_kb,
        max_size_kb=max_size_kb,
        has_faces=has_faces,
        duplicates_only=duplicates_only,
        person_id=person_id,
        limit=page_size,
        offset=offset,
    )

    for p in photos:
        p["is_duplicate"] = p.get("duplicate_count", 0) > 1

    return photos


@app.get("/gallery", response_class=HTMLResponse)
def get_gallery():
    """Responsive dark-theme photo gallery with search/filters."""
    persons = db.list_persons_with_stats()
    
    html = _gallery_head("LOCAL PHOTOS")
    
    # Filter Bar UI
    html += """
        <div class="filter-bar">
            <form id="filter-form" onsubmit="event.preventDefault(); fetchPhotos();">
                <input type="text" id="filter-q" placeholder="Search filenames...">
                <label><input type="checkbox" id="filter-dup"> Duplicates only</label>
                <label><input type="checkbox" id="filter-faces"> Has faces</label>
                <select id="filter-person">
                    <option value="">Any Person</option>
    """
    for p in persons:
        pid = p["person_id"]
        label = p.get("label") or f"Person {pid}"
        html += f'<option value="{pid}">{label}</option>'
        
    html += """
                </select>
                <button type="submit">Apply</button>
            </form>
        </div>
        <div class="grid" id="photo-grid"></div>
        
        <script>
            async function fetchPhotos() {
                const params = new URLSearchParams();
                
                const q = document.getElementById('filter-q').value;
                const dup = document.getElementById('filter-dup').checked;
                const faces = document.getElementById('filter-faces').checked;
                const personId = document.getElementById('filter-person').value;
                
                if (q) params.append('q', q);
                if (dup) params.append('duplicates_only', 'true');
                if (faces) params.append('has_faces', 'true');
                if (personId) params.append('person_id', personId);
                
                // Update URL for copy-pasting
                window.history.replaceState({}, '', '/gallery?' + params.toString());
                
                const res = await fetch('/photos/search?' + params.toString());
                const photos = await res.json();
                
                const grid = document.getElementById('photo-grid');
                grid.innerHTML = '';
                
                photos.forEach(p => {
                    const isDup = p.is_duplicate;
                    const badge = isDup ? '<div class="badge">Duplicate</div>' : '';
                    const sizeKb = Math.floor(p.size_bytes / 1024);
                    const w = p.width || '?';
                    const h = p.height || '?';
                    
                    grid.innerHTML += `
                        <div class="card">
                            ${badge}
                            <img src="/thumbnail/${p.id}" alt="${p.file_name}" loading="lazy">
                            <div class="info">
                                <div class="filename" title="${p.file_name}">${p.file_name}</div>
                                <div class="meta">${w}×${h} · ${sizeKb} KB</div>
                            </div>
                        </div>
                    `;
                });
            }
            
            // Initialize from URL params
            window.addEventListener('DOMContentLoaded', () => {
                const params = new URLSearchParams(window.location.search);
                if (params.get('q')) document.getElementById('filter-q').value = params.get('q');
                if (params.get('duplicates_only')) document.getElementById('filter-dup').checked = true;
                if (params.get('has_faces')) document.getElementById('filter-faces').checked = true;
                if (params.get('person_id')) document.getElementById('filter-person').value = params.get('person_id');
                
                fetchPhotos();
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


# ======================================================================
# Phase 4 endpoints — Faces & People
# ======================================================================

@app.get("/face-crop/{face_id}")
def get_face_crop(face_id: int):
    """Dynamically crop a face from the original image and return as JPEG."""
    face = db.get_face(face_id)
    if not face:
        raise HTTPException(status_code=404, detail="Face not found")

    # Skip sentinel / zero-bbox markers
    if face["bbox_w"] == 0 or face["bbox_h"] == 0:
        raise HTTPException(status_code=404, detail="No valid face crop")

    photo = db.get_photo(face["photo_id"])
    if not photo or not os.path.exists(photo["file_path"]):
        raise HTTPException(status_code=404, detail="Original photo not found")

    from PIL import Image

    img = Image.open(photo["file_path"]).convert("RGB")
    iw, ih = img.size

    # Convert normalized bbox back to pixel coordinates
    x = int(face["bbox_x"] * iw)
    y = int(face["bbox_y"] * ih)
    w = int(face["bbox_w"] * iw)
    h = int(face["bbox_h"] * ih)

    # Add 20% padding for a nicer crop
    pad_x = int(w * 0.2)
    pad_y = int(h * 0.2)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x)
    y2 = min(ih, y + h + pad_y)

    cropped = img.crop((x1, y1, x2, y2))

    # Make it square for nice circular display
    size = max(cropped.size)
    square = Image.new("RGB", (size, size), (30, 30, 36))
    offset_x = (size - cropped.width) // 2
    offset_y = (size - cropped.height) // 2
    square.paste(cropped, (offset_x, offset_y))
    square = square.resize((256, 256), Image.LANCZOS)

    buf = io.BytesIO()
    square.save(buf, format="JPEG", quality=90)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/jpeg")


@app.get("/people")
def get_people():
    """List all person clusters with photo counts and representative face."""
    return db.list_persons_with_stats()


@app.get("/people/{person_id}")
def get_person_photos(person_id: int):
    """Return all photos (with face bboxes) for a given person."""
    photos = db.get_person_photos(person_id)
    if not photos:
        raise HTTPException(status_code=404, detail="Person not found or has no photos")
    return photos


@app.post("/cluster-faces")
def trigger_clustering(eps: float = Query(0.7, description="DBSCAN eps parameter")):
    """Re-run face clustering on all existing embeddings."""
    from face_clusterer import cluster_faces

    n = cluster_faces(db, eps=eps)
    return {"persons_created": n, "total_faces": db.count_faces()}


@app.get("/people-gallery", response_class=HTMLResponse)
def people_gallery():
    """Dark-themed People gallery — one card per person with face crop."""
    persons = db.list_persons_with_stats()

    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>People — Local Photos</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg: #0f1014;
                --surface: #1e1e24;
                --surface-hover: #2a2a32;
                --text: #f0f0f0;
                --text-muted: #a0a0a0;
                --accent: #7c5cfc;
                --accent-glow: rgba(124, 92, 252, 0.35);
                --accent2: #00d2ff;
            }
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                background: var(--bg);
                color: var(--text);
                font-family: 'Outfit', sans-serif;
                padding: 40px 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                min-height: 100vh;
            }
            h1 {
                font-weight: 300;
                letter-spacing: 4px;
                margin-bottom: 12px;
                font-size: 2.5rem;
            }
            .subtitle {
                color: var(--text-muted);
                font-size: 1rem;
                margin-bottom: 40px;
            }
            .grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
                gap: 28px;
                width: 100%;
                max-width: 1200px;
            }
            .card {
                background: var(--surface);
                border-radius: 20px;
                padding: 28px 20px 22px;
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                cursor: pointer;
                transition: transform 0.3s cubic-bezier(0.2, 0.8, 0.2, 1),
                            box-shadow 0.3s ease,
                            background 0.3s ease;
                text-decoration: none;
                color: inherit;
            }
            .card:hover {
                transform: translateY(-6px);
                box-shadow: 0 12px 30px rgba(0,0,0,0.4), 0 0 20px var(--accent-glow);
                background: var(--surface-hover);
            }
            .avatar {
                width: 120px;
                height: 120px;
                border-radius: 50%;
                object-fit: cover;
                margin-bottom: 16px;
                border: 3px solid transparent;
                background: linear-gradient(var(--surface), var(--surface)) padding-box,
                            linear-gradient(135deg, var(--accent), var(--accent2)) border-box;
                transition: border-color 0.3s, transform 0.3s;
            }
            .card:hover .avatar {
                transform: scale(1.05);
            }
            .name {
                font-weight: 600;
                font-size: 1rem;
                margin-bottom: 4px;
            }
            .count {
                color: var(--text-muted);
                font-size: 0.85rem;
            }
            .empty {
                text-align: center;
                padding: 80px 20px;
                color: var(--text-muted);
                font-size: 1.1rem;
            }
            .empty code {
                background: var(--surface);
                padding: 4px 10px;
                border-radius: 6px;
                font-size: 0.95rem;
            }
            .nav {
                margin-bottom: 32px;
                display: flex;
                gap: 12px;
            }
            .nav a {
                color: var(--text-muted);
                text-decoration: none;
                padding: 8px 18px;
                border-radius: 10px;
                background: var(--surface);
                font-size: 0.9rem;
                transition: background 0.2s, color 0.2s;
            }
            .nav a:hover, .nav a.active {
                background: var(--accent);
                color: white;
            }
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/gallery">Photos</a>
            <a href="/people-gallery" class="active">People</a>
        </div>
        <h1>PEOPLE</h1>
    """

    if not persons:
        html += """
        <div class="empty">
            <p>No people detected yet.</p>
            <p style="margin-top:12px">Run face indexing first:</p>
            <p style="margin-top:8px"><code>python face_index.py --limit 50</code></p>
        </div>
        """
    else:
        html += f'<p class="subtitle">{len(persons)} person(s) found</p>'
        html += '<div class="grid">'

        for p in persons:
            pid = p["person_id"]
            label = p.get("label") or f"Person {pid}"
            count = p["photo_count"]
            face_id = p["representative_face_id"]

            html += f"""
                <a class="card" href="/gallery?person_id={pid}">
                    <img class="avatar" src="/face-crop/{face_id}" alt="{label}" loading="lazy">
                    <div class="name">{label}</div>
                    <div class="count">{count} photo{'s' if count != 1 else ''}</div>
                </a>
            """

        html += "</div>"

    html += "</body></html>"
    return HTMLResponse(content=html)


# ======================================================================
# Shared HTML helpers
# ======================================================================

def _gallery_head(title: str) -> str:
    """Return the opening HTML + CSS for the photo gallery pages."""
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title} — Local Photos</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {{
                --bg: #0f1014;
                --surface: #1e1e24;
                --text: #f0f0f0;
                --text-muted: #a0a0a0;
                --accent: #ff4757;
                --accent-glow: rgba(255, 71, 87, 0.4);
            }}
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            body {{
                background-color: var(--bg);
                color: var(--text);
                font-family: 'Outfit', sans-serif;
                padding: 40px 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
            }}
            h1 {{
                font-weight: 300;
                letter-spacing: 4px;
                margin-bottom: 40px;
                font-size: 2.5rem;
            }}
            .nav {{
                margin-bottom: 32px;
                display: flex;
                gap: 12px;
            }}
            .nav a {{
                color: var(--text-muted);
                text-decoration: none;
                padding: 8px 18px;
                border-radius: 10px;
                background: var(--surface);
                font-size: 0.9rem;
                transition: background 0.2s, color 0.2s;
            }}
            .nav a:hover, .nav a.active {{
                background: var(--accent);
                color: white;
            }}
            .grid {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
                gap: 24px;
                width: 100%;
                max-width: 1400px;
            }}
            .card {{
                background: var(--surface);
                border-radius: 16px;
                overflow: hidden;
                position: relative;
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                transition: transform 0.3s cubic-bezier(0.2, 0.8, 0.2, 1), box-shadow 0.3s ease;
            }}
            .card:hover {{
                transform: translateY(-8px);
                box-shadow: 0 12px 25px rgba(0,0,0,0.4);
            }}
            .card img {{
                width: 100%;
                height: 220px;
                object-fit: cover;
                display: block;
                transition: opacity 0.3s;
            }}
            .card:hover img {{ opacity: 0.9; }}
            .info {{ padding: 16px; }}
            .filename {{
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                font-weight: 400;
                font-size: 0.95rem;
                margin-bottom: 4px;
            }}
            .meta {{
                font-size: 0.8rem;
                color: var(--text-muted);
            }}
            .badge {{
                position: absolute;
                top: 12px;
                right: 12px;
                background: var(--accent);
                color: white;
                font-size: 0.75rem;
                font-weight: 600;
                padding: 6px 12px;
                border-radius: 20px;
                text-transform: uppercase;
                box-shadow: 0 0 10px var(--accent-glow);
                backdrop-filter: blur(4px);
            }}
            .filter-bar {{
                background: var(--surface);
                padding: 16px 24px;
                border-radius: 12px;
                margin-bottom: 32px;
                width: 100%;
                max-width: 1400px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }}
            .filter-bar form {{
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                align-items: center;
                justify-content: center;
            }}
            .filter-bar input[type="text"], .filter-bar select {{
                background: var(--bg);
                border: 1px solid #333;
                color: var(--text);
                padding: 10px 16px;
                border-radius: 8px;
                font-family: 'Outfit', sans-serif;
                font-size: 0.95rem;
                outline: none;
                transition: border-color 0.2s;
            }}
            .filter-bar input[type="text"]:focus, .filter-bar select:focus {{
                border-color: var(--accent);
            }}
            .filter-bar label {{
                display: flex;
                align-items: center;
                gap: 8px;
                cursor: pointer;
                font-size: 0.95rem;
            }}
            .filter-bar input[type="checkbox"] {{
                accent-color: var(--accent);
                width: 18px;
                height: 18px;
                cursor: pointer;
            }}
            .filter-bar button {{
                background: var(--accent);
                color: white;
                border: none;
                padding: 10px 24px;
                border-radius: 8px;
                font-family: 'Outfit', sans-serif;
                font-size: 0.95rem;
                font-weight: 600;
                cursor: pointer;
                transition: transform 0.2s, box-shadow 0.2s;
            }}
            .filter-bar button:hover {{
                transform: translateY(-2px);
                box-shadow: 0 4px 12px var(--accent-glow);
            }}
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/gallery" class="active">Photos</a>
            <a href="/people-gallery">People</a>
        </div>
        <h1>{title}</h1>
    """
