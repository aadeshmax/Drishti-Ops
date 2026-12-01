# Drishti-Ops

**ISRO DMSP Agentic AI Disaster Assessment & Emergency Response Platform**

Drishti-Ops is an end-to-end tactical command workbench designed for rapid urban flood assessment and emergency dispatch over **Velachery / Adyar, Chennai**. It fuses airborne EO/IR UAV telemetry, ISRO NavIC (IRNSS) L5/S pinhole georeferencing, Sentinel-1 SAR flood change detection, live meteorological telemetry, and a 3-agent LangGraph War Room into a zero-failure, offline-resilient decision platform.

---

## Architecture Overview

```mermaid
flowchart LR
    UAV["EO/IR UAV Feed + NavIC L5/S Telemetry"] --> V["Vision & Georef Engine<br/>(OpenCV + Pinhole NED + Gemini 4 Hydrogen)"]
    SAR["Sentinel-1 Pre/Post SAR"] --> S["Spatial Router<br/>(Log-Ratio + Otsu + Shapely + Dijkstra)"]
    V -->|"Georeferenced Detections"| S
    V -->|"Visual Damage Report"| W["3-Agent LangGraph War Room<br/>(Groq openai/gpt-oss-120b + Open-Meteo)"]
    S -->|"Severed Roads & Safe ETAs"| W
    W --> UI["Tactical Command UI<br/>(React 18 + Leaflet + Tailwind)"]
```

### 1. UAV Vision & ISRO NavIC (IRNSS) L5/S Pinhole Georeferencing (`backend/modules/vision_georef.py`)
- **Photorealistic EO/IR UAV Feed**: Generates and annotates a browser-playable VP8 WebM stream (`annotated_uav.webm`, with `annotated_keyframe.jpg` poster fallback) featuring textured muddy floodwater waves, multi-lane asphalt corridors, concrete rooftops, optical grain/vignette, center reticle, corner-bracket bounding boxes, and a live scrolling ISRO NavIC NMEA `$GNRMC` telemetry ticker (`12.9815°N 080.2180°E | ALT 120.4m | NAVIC IRNSS L5/S LOCK | 14 SATS`).
- **3D Pinhole Georeferencing**: Projects pixel centroids through the camera intrinsic matrix $K^{-1}$ and ZYX gimbal rotation matrix ($R_{\text{body}\to\text{NED}}$) onto the ground plane ($z = -\text{alt}_{\text{AGL}}$) to compute WGS-84 coordinates.
- **Validated Sub-10m Accuracy**: 50-sample Monte Carlo evaluation injecting $\pm 1.5\text{ m}$ NavIC/GNSS noise and $\pm 0.5^\circ$ gimbal jitter achieves **`1.99m` mean positioning error** (well under the `10.0m` mission target).
- **Multimodal Verification & Exports**: Verifies peak-detection keyframes via **Gemini 4 Hydrogen** (`google-genai`) with an instant deterministic fallback, and exports georeferenced detections as **GeoJSON** (`/api/vision/export/geojson`) and **CSV** (`/api/vision/export/csv`).

### 2. Sentinel-1 SAR Otsu Road-Severing & Tactical Routing (`backend/modules/spatial_router.py`)
- **Multi-Temporal SAR Change Detection**: Computes pre/post Sentinel-1 backscatter log-ratio differencing ($10 \log_{10}(\sigma_{\text{post}} / \sigma_{\text{pre}})$), applies **Otsu thresholding** and morphological filtering to extract flood inundation masks, and computes polygon areas and centroids.
- **Shapely Road Severing & Dijkstra Safe Detours**: Intersects road network edges against SAR flood polygons and UAV `road_blocked` detections, severs inundated corridors, and computes shortest safe travel-time detours from emergency depots (`D1`, `D2`, `D3`) via `NetworkX` Dijkstra.
- **Interactive Flood Surge Simulator (`TacticalMapPanel.tsx`)**: Real-time toggle between **`+1.2m Moderate Surge`** and **`+2.4m Cyclone Michaung Peak`** dynamically scales SAR inundation extent and highlights critical evacuation corridors on the Leaflet tactical map, alongside Google Maps Satellite deep-links per detection.

### 3. 3-Agent LangGraph War Room & Live Met Telemetry (`backend/modules/agent_warroom.py`)
- **Multi-Agent Pipeline**:
  1. **Perception Analyst** — Fuses per-zone UAV detections, SAR flood depth, and Gemini visual damage reports into normalized `life_risk` and `structural_damage` scores.
  2. **Spatial Reasoner** — Cross-references SAR-severed roads and Dijkstra ETAs to classify `boat_air_only` vs `road_detour_convoy` sectors and compute `access_isolation`.
  3. **Dispatch Commander** — Computes strictly deterministic weighted triage scores, allocates real depot fleets (`rescue_boats`, `ambulances`, `ndrf_squads`, `supply_drones`) with **zero double-booking**, and synthesizes explainable rationales via **Groq (`openai/gpt-oss-120b`)**.
- **Deterministic 45 / 30 / 25 Priority Scoring**:
  $$\text{Priority Score} = 0.45 \times \text{Life Risk} + 0.30 \times \text{Structural Damage} + 0.25 \times \text{Access Isolation}$$
- **Live Chennai Weather Telemetry**: Fetches current precipitation, wind speed, and surface pressure for Velachery/Chennai from Open-Meteo (2.5s timeout with clean offline fallback) and weaves conditions directly into the `executive_brief` and the War Room `Live Met Telemetry` badge.

---

## Project Structure

```text
drishti-ops/
├── backend/
│   ├── .env                          # GROQ_API_KEY & GEMINI_API_KEY (optional; offline fallback built-in)
│   ├── main.py                       # FastAPI routes, CORS, /media static mount
│   ├── schemas.py                    # Pydantic v2 API contracts
│   ├── requirements.txt              # Python dependencies
│   ├── data/
│   │   ├── seed_mission.json         # Chennai Velachery/Adyar crisis scenario
│   │   ├── annotated_uav.webm        # Generated VP8 EO/IR annotated UAV stream
│   │   └── annotated_keyframe.jpg    # Peak-detection poster fallback
│   └── modules/
│       ├── vision_georef.py          # EO/IR feed, NavIC pinhole georef, Gemini verification
│       ├── spatial_router.py         # Sentinel-1 SAR Otsu mask, Shapely severing, Dijkstra
│       └── agent_warroom.py          # LangGraph 3-agent War Room + Groq + Open-Meteo
└── frontend/
    └── src/
        ├── App.tsx                   # Command header, KPI strip, 3-column layout, light/dark toggle
        ├── api.ts                    # Typed backend client
        ├── types.ts                  # TypeScript mirror of schemas.py
        └── components/
            ├── VideoTelemetryPanel.tsx   # WebM EO/IR player, <10m MPE scorecard, Gemini card, exports
            ├── TacticalMapPanel.tsx      # Leaflet map, SAR overlay, Flood Surge Simulator, safe routes
            └── AgentDispatchPanel.tsx    # Live Met badge, 45/30/25 bars, dispatch orders, agent trace
```

---

## Quickstart

### Prerequisites
- Python 3.11+
- Node.js 18+

### 1. Configure Environment (Optional)
Create `backend/.env` to enable live Groq (`openai/gpt-oss-120b`) and Gemini (`gemini-4-hydrogen`) synthesis. Without keys, Drishti-Ops runs seamlessly in deterministic offline fallback mode.

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

### 2. Start the Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Start the Frontend (Vite + React)
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` and click **Run Mission Assessment** to execute the full Vision → Spatial → War Room pipeline.
