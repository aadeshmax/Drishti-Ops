# Drishti-Ops

**ISRO DMSP Agentic AI Disaster Assessment & Emergency Response Platform**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-0D0D0D?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-0071E3?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18 + Vite](https://img.shields.io/badge/React_18-Vite_5-0D0D0D?style=flat-square&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Google Cloud Run](https://img.shields.io/badge/Deploy-Cloud_Run-10B981?style=flat-square&logo=googlecloud&logoColor=white)](https://cloud.google.com/run)
[![Georef Accuracy](https://img.shields.io/badge/NavIC_MPE-1.99m_%3C_10m-10B981?style=flat-square)](backend/modules/vision_georef.py)

**Drishti-Ops** is a production-ready, zero-failure tactical command workbench built for the **ISRO Disaster Management Support Programme (DMSP)** targeting rapid urban flood response across **Velachery & Adyar, Chennai**. It fuses airborne EO/IR UAV telemetry, **ISRO NavIC (IRNSS) L5/S-band** pinhole georeferencing, **Sentinel-1 SAR** Otsu flood change detection, live meteorological telemetry, and a **3-agent LangGraph War Room** into a single-container Google Cloud Run application.

---

## Tactical Command UI

### Matte Charcoal Dark Mode
![Drishti-Ops Tactical Command UI — Dark Mode](docs/ui-dark.jpg)

### Minimalist Light Mode
![Drishti-Ops Tactical Command UI — Light Mode](docs/ui-light.jpg)

---

## Animated System Architecture

![Drishti-Ops Animated Pipeline Architecture](docs/drishti-architecture.svg)

```mermaid
flowchart LR
    UAV["EO/IR UAV Feed + NavIC L5/S Telemetry"] --> V["Vision & Georef Engine<br/>(OpenCV + Pinhole NED <10m CEP + Gemini 4 Hydrogen)"]
    SAR["Sentinel-1 C-Band Pre/Post SAR"] --> S["Spatial Router<br/>(Log-Ratio + Otsu + Shapely + A* Rerouting)"]
    V -->|"Georeferenced Detections"| S
    V -->|"Visual Damage Report"| W["3-Agent LangGraph War Room<br/>(Groq openai/gpt-oss-120b + Open-Meteo)"]
    S -->|"Severed Roads & Safe A* ETAs"| W
    W -->|"Checksummed $IRNSS Packets"| UI["Tactical Command UI<br/>(React 18 + Leaflet + GSAP + Tailwind)"]
```

---

## ISRO DMSP Digital Twin Architecture

### 1. UAV Vision & ISRO NavIC (IRNSS) L5/S Pinhole Georeferencing (`backend/modules/vision_georef.py`)
- **Photorealistic EO/IR UAV Feed**: Synthesizes and annotates a browser-playable VP8 WebM stream (`annotated_uav.webm` with `annotated_keyframe.jpg` poster fallback) featuring muddy floodwater waves, multi-lane corridors, concrete rooftops, optical vignette, center reticle, corner-bracket bounding boxes, and a scrolling ISRO NavIC NMEA `$GNRMC` telemetry HUD (`12.9815°N 080.2180°E | ALT 120.4m | NAVIC IRNSS L5/S LOCK | 14 SATS`).
- **3D Pinhole Ray-Ground Projection**: Projects detection pixel centroids $(u, v)$ through the inverse camera intrinsic matrix $K^{-1}$ and ZYX gimbal rotation matrix ($R_{\text{body}\to\text{NED}}$) onto the ground plane ($z = -\text{alt}_{\text{AGL}}$) to output WGS-84 coordinates.
- **Validated `<10m` CEP Accuracy**: A 50-sample Monte Carlo evaluation injecting $\pm 1.5\text{ m}$ NavIC/GNSS noise and $\pm 0.5^\circ$ gimbal attitude jitter achieves **`1.99m` Mean Positioning Error** (`100%` within the `10.0m` mission CEP target).
- **Multimodal Verification & Tactical Exports**: Verifies peak-detection keyframes via **Gemini 4 Hydrogen** (`google-genai`) with an instant deterministic fallback, and exports georeferenced detections as **GeoJSON** (`/api/vision/export/geojson`) and **CSV** (`/api/vision/export/csv`).

### 2. Sentinel-1 C-Band SAR Otsu Water-Masking & A* Road-Severing Rerouting (`backend/modules/spatial_router.py`)
- **Multi-Temporal SAR Change Detection**: Computes pre/post Sentinel-1 C-band IW GRD backscatter log-ratio differencing ($10 \log_{10}(\sigma_{\text{post}} / \sigma_{\text{pre}})$), applies **Otsu thresholding** and morphological open/close filtering to extract flood inundation masks, and calculates polygon area and centroid metadata.
- **Shapely Road Severing & Admissible A* Rerouting**: Intersects road network edges against SAR flood polygons and UAV `road_blocked` detections, severs inundated corridors (isolating `Z3 Pallikaranai Marsh Edge` as `boat_or_air_only`), and computes optimal minimum-ETA detours from emergency depots (`D1`, `D2`, `D3`) to reachable sectors (`Z1`, `Z2`, `Z4`) using `NetworkX` **A\* (`astar_path`)** with an admissible geodesic travel-time heuristic.
- **Memoized Static Spatial Context**: Precomputes and caches SAR raster masks, road `LineString` geometries, and the base `NetworkX` graph via `@lru_cache` so repeated API requests execute in milliseconds.

### 3. Deterministic Multi-Factor Casualty Triage & 3-Agent LangGraph War Room (`backend/modules/agent_warroom.py`)
- **3-Node LangGraph Pipeline**:
  1. **Perception Analyst** — Fuses per-zone UAV detections, SAR flood depth, and Gemini damage reports into normalized `life_risk` and `structural_damage` scores.
  2. **Spatial Reasoner** — Cross-references SAR-severed roads and A* ETAs to classify `boat_air_only` vs `road_detour_convoy` sectors and compute `access_isolation`.
  3. **Dispatch Commander** — Computes strictly deterministic weighted casualty triage scores, allocates real depot fleets (`rescue_boats`, `ambulances`, `ndrf_squads`, `supply_drones`) with **zero double-booking**, and synthesizes explainable rationales via **Groq (`openai/gpt-oss-120b`)** with instant offline fallback.
- **Deterministic 45 / 30 / 25 Priority Formula**:
  $$\text{Priority Score} = 0.45 \times \text{Life Risk} + 0.30 \times \text{Structural Damage} + 0.25 \times \text{Access Isolation}$$
- **ISRO NavIC Emergency Broadcast Packets**: Generates checksummed NMEA-style `$IRNSS,DMSP,...*XX` dispatch packets (XOR checksum verified) ready for one-click copy to field responders.
- **Live Chennai Weather Telemetry**: Integrates Open-Meteo precipitation, wind speed, and surface pressure for Velachery/Chennai (60s TTL cache + 2.5s timeout + offline fallback).

---

## Interactive UI & Tactical Animations

Designed with a minimalist Apple / ChatGPT aesthetic (instant **Light & Matte Charcoal Dark Mode**, zero purple/neon gradients, strict WCAG AA contrast):

- **Tactical Boot Overlay (`BootOverlay.tsx`)**: Full-screen `z-[9999]` orbital NavIC L5/S radar sweep with smooth eased lock progress bar and `Esc` / Skip support.
- **GSAP Staggered Dashboard Reveal (`App.tsx`)**: Smooth `power3.out` stagger reveal for KPI cards and panels, paired with animated KPI number rollups (keeping `.leaflet-container` transform-free).
- **EO/IR Scanning Laser Sweep (`VideoTelemetryPanel.tsx`)**: Animated Apple-blue laser telemetry scanline over the UAV viewport during active mission assessment.
- **Animated Dijkstra Safe Routes & Flood Surge Simulator (`TacticalMapPanel.tsx`)**: Flowing dashed polylines (`safe-route-flow`) along verified detours, live toggle between **`+1.2m Moderate Surge`** and **`+2.4m Cyclone Michaung Peak`**, and one-click **Google Maps Satellite** deep-links per detection.

---

## Security & Production Hardening

- **Path-Traversal & Dotfile Guard**: Raw-URI middleware and `/data/` + `/media/` handlers block `..`, URL-encoded traversal (`%2e%2e`), symlinks, and hidden dotfiles (`.env`).
- **Strict Input Validation**: FastAPI `Query(...)` and `Body(...)` constraints validate `sample_count`, `min_confidence`, `zone_id`, `surge`, and `surge_m`, rejecting invalid inputs with sanitized HTTP `422` responses.
- **Zero Traceback Leakage**: Global exception handlers return clean JSON errors without exposing stack traces, paired with `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers.
- **Non-Root Container**: Runs as unprivileged user `drishti` (`uid 10001`) in `python:3.11-slim`.

---

## Project Structure

```text
drishti-ops/
├── Dockerfile                        # Multi-stage Node 20 + Python 3.11 Cloud Run image
├── .dockerignore                     # Excludes node_modules, venv, .env, generated media
├── .gitignore                        # Keeps Git repo lightweight (< 1 MB)
├── docs/
│   └── drishti-architecture.svg      # Animated SVG system architecture diagram
├── backend/
│   ├── main.py                       # FastAPI routes, security middleware, SPA static host
│   ├── schemas.py                    # Pydantic v2 API contracts
│   ├── requirements.txt              # Lightweight CPU-only Python dependencies
│   ├── data/
│   │   └── seed_mission.json         # Chennai Velachery/Adyar crisis scenario
│   ├── modules/
│   │   ├── vision_georef.py          # EO/IR feed, NavIC pinhole georef, Gemini verification
│   │   ├── spatial_router.py         # Sentinel-1 SAR Otsu mask, Shapely severing, Dijkstra
│   │   └── agent_warroom.py          # LangGraph 3-agent War Room + Groq + Open-Meteo
│   └── tests/
│       └── test_pipeline.py          # Unit + integration test suite
└── frontend/
    ├── package.json                  # React 18, Vite, Tailwind, Leaflet, GSAP, Lucide
    ├── vite.config.ts                # Local dev proxy (/api, /media, /data -> :8000)
    └── src/
        ├── App.tsx                   # Command header, KPI strip, 3-column layout, theme toggle
        ├── api.ts                    # Relative-URL typed API client
        ├── types.ts                  # TypeScript mirror of schemas.py
        └── components/
            ├── BootOverlay.tsx       # z-[9999] orbital NavIC L5/S boot sequence
            ├── VideoTelemetryPanel.tsx   # WebM EO/IR player, <10m MPE scorecard, exports
            ├── TacticalMapPanel.tsx      # Leaflet map, SAR overlay, Flood Surge Simulator
            └── AgentDispatchPanel.tsx    # 45/30/25 bars, dispatch orders, NavIC packets, trace
```

---

## Deployment: Google Cloud Run (Single Container)

Drishti-Ops packages the compiled React SPA (`frontend/dist`) and FastAPI backend into a single Cloud Run container listening on `${PORT:-8080}`:

```bash
# Build and deploy directly from source to Google Cloud Run
gcloud run deploy drishti-ops \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --set-env-vars "GROQ_API_KEY=your_groq_key,GEMINI_API_KEY=your_gemini_key"
```

Or run locally with Docker:

```bash
docker build -t drishti-ops .
docker run --rm -p 8080:8080 drishti-ops
```

Open `http://localhost:8080` and click **Run Mission Assessment**.

---

## Local Development & Verification

### 1. Environment (Optional)
Create `backend/.env` to enable live Groq (`openai/gpt-oss-120b`) and Gemini (`gemini-4-hydrogen`) synthesis. Without keys, Drishti-Ops runs seamlessly in deterministic offline fallback mode.

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

### 2. Backend (FastAPI)
```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend (Vite + React)
```bash
cd frontend
npm ci
npm run dev
```

### 4. Run Tests & Production Build
```bash
python -m pytest backend/tests/test_pipeline.py -v
cd frontend && npm run build
```

---

## Sample API Payloads & Live Verification

### `GET /api/health`
```json
{
  "status": "ok",
  "service": "drishti-ops",
  "dmsp_mission_id": "ISRO-DMSP-CHN-2026-01",
  "dmsp_sector": "Velachery-Adyar, Chennai",
  "navic_constellation": "IRNSS L5/S-band (14 Sats)",
  "sar_sensor": "Sentinel-1 C-band IW GRD"
}
```

### `POST /api/mission/assess?surge=moderate`
```json
{
  "dmsp_mission_id": "ISRO-DMSP-CHN-2026-01",
  "dmsp_sector": "Velachery-Adyar, Chennai",
  "navic_constellation": "IRNSS L5/S-band (14 Sats)",
  "sar_sensor": "Sentinel-1 C-band IW GRD",
  "vision": {
    "georef_metrics": { "mean_error_m": 1.99, "within_10m_pct": 100.0, "target_m": 10.0 }
  },
  "spatial": {
    "blocked_road_pct": 42.9,
    "affected_zones": [{ "zone_id": "Z3", "access_mode": "boat_or_air_only" }]
  },
  "dispatch": {
    "dispatch_orders": [
      {
        "zone_id": "Z3",
        "priority_score": 99.8,
        "assigned_depot": "Adyar Coastal Boat Base",
        "recommended_units": ["3x Rescue Boats (D3)", "2x Supply Drones (D3)"]
      }
    ]
  }
}
```

### Live Verification Commands
```bash
# 1. Verify health & ISRO DMSP domain metadata
curl -s http://localhost:8080/api/health

# 2. Execute full Vision -> SAR Spatial -> LangGraph War Room assessment
curl -s -X POST "http://localhost:8080/api/mission/assess?surge=peak"

# 3. Export georeferenced detections as GeoJSON & CSV
curl -s "http://localhost:8080/api/vision/export/geojson?min_confidence=0.8" -o detections.geojson
curl -s "http://localhost:8080/api/vision/export/csv" -o detections.csv
```
