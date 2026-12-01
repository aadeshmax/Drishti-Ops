# AGENTS.md — Drishti-Ops Sprint Rules

## Tech Stack & Models
- Backend: Python 3.11+, FastAPI, Pydantic v2, LangGraph, `langchain-groq` (`openai/gpt-oss-120b`), `google-genai` (`gemini-4-hydrogen`), NumPy, OpenCV, ONNXRuntime, Shapely, NetworkX, python-dotenv.
- Frontend: React 18, Vite, TypeScript, Tailwind CSS, `leaflet`, `react-leaflet`, `lucide-react`, `gsap`, `@gsap/react`.

## Design & UI System (Strict — Apple / ChatGPT Aesthetic)
- Vibe: Minimalist Apple / OpenAI ChatGPT aesthetic. Tactile, calm, high-whitespace.
- Forbidden: NO purple/blue/neon gradients, NO glowing box-shadows, NO custom mouse-tracking cursor effects, NO multi-colored badges, NO generic robot/sparkles icons (use clean Lucide icons like `Radio`, `Compass`, `ShieldAlert`, `Navigation`, `Sun`, `Moon`).
- Light & Dark Mode (Instant top-right Sun/Moon pill toggle via `dark` class on `<html>`):
  - Light Mode: Canvas `#FFFFFF`, Surface `#F9F9FB`, Cards `#FFFFFF` with `1px solid #E5E7EB` border, Primary Text `#0D0D0D`, Secondary `#6E6E80`, Primary CTA `#0D0D0D` pill button with `#FFFFFF` text.
  - Dark Mode (Matte Charcoal): Canvas `#212121`, Surface `#171717`, Cards `#2F2F2F` with `1px solid rgba(255,255,255,0.08)` border, Primary Text `#ECECEC`, Secondary `#9B9B9F`, Primary CTA `#FFFFFF` pill button with `#0D0D0D` text.
  - Accent: `#0071E3` (Apple blue) for active focus states and active toggles only. Reserve semantic red/cyan/emerald strictly for map overlays and compact status dots.
- Typography & Micro-Interactions:
  - `Inter` font (`font-mono` for coordinates, FPS, error meters, timestamps, priority math), `tracking-tight` headings, `leading-relaxed` body, `rounded-2xl` cards, `rounded-full` buttons/inputs.
  - Tactile controls: `transition-all duration-200 ease-out active:scale-[0.98]`.
  - GSAP: Use `useGSAP()` from `@gsap/react` for subtle card entrance (`power3.out`, `0.5s`, `y: 16` stagger, `transform` & `opacity` only). NEVER animate `.leaflet-container` or map wrappers with GSAP transforms.

## Data, Keys & Zero-Failure Fallback Rules
- NO auth, NO SQL databases, NO live external OSM/Sentinel API fetches during runtime.
- Load all scenario data from `backend/data/seed_mission.json` (Velachery/Adyar, Chennai flood crisis).
- Load `GROQ_API_KEY` and `GEMINI_API_KEY` via `dotenv` in `backend/main.py`.
- Every Groq and Gemini call MUST wrap in `try/except` with an instant deterministic fallback so the demo works offline.

## Multi-Agent Coordination & File Ownership
- Never modify files outside your assigned scope.
- NEVER edit Phase 1 frozen files in Phase 2: `backend/main.py`, `backend/schemas.py`, `backend/requirements.txt`, `backend/data/seed_mission.json`, `frontend/package.json`, `frontend/src/types.ts`, `frontend/src/api.ts`, `frontend/src/App.tsx`.
- Backend modules live in `backend/modules/` (`snake_case.py`); frontend panels live in `frontend/src/components/` (`PascalCase.tsx`).
- Never install new dependencies in Phase 2. Always verify TypeScript builds (`npm run build`) and FastAPI startup before finishing.
- ENV: Windows. Never start long-running servers (`uvicorn`, `npm run dev`). Wrap any shell check in `cmd /c "..."` so it terminates immediately.


drishti-ops/
├── AGENTS.md                             # [Phase 0] Strict rules for all agents
├── backend/
│   ├── .env                              # [Phase 0 - Manual] GROQ_API_KEY & GEMINI_API_KEY
│   ├── requirements.txt                  # [Phase 1 - FROZEN] All Python deps upfront
│   ├── main.py                           # [Phase 1 - FROZEN] FastAPI routes, CORS, dotenv, /media mount
│   ├── schemas.py                        # [Phase 1 - FROZEN] Pydantic v2 contracts
│   ├── data/
│   │   ├── seed_mission.json             # [Phase 1 - FROZEN] Chennai Velachery/Adyar crisis data
│   │   └── sample_uav.mp4                # [Phase 1 / Optional Manual Swap] Source UAV clip
│   └── modules/
│       ├── vision_georef.py              # [Worker 1] Edge CV + Pinhole Georef + <10m MPE + Gemini Vision + CSV/GeoJSON
│       ├── spatial_router.py             # [Worker 2] SAR log-ratio mask + Shapely road severing + Dijkstra safe routing
│       └── agent_warroom.py              # [Worker 3] LangGraph 3-agent War Room (Groq openai/gpt-oss-120b + fallback)
└── frontend/
    ├── package.json                      # [Phase 1 - FROZEN] React, Vite, Tailwind, Leaflet, Lucide
    ├── index.html                        # [Phase 1 - FROZEN]
    ├── vite.config.ts                    # [Phase 1 - FROZEN]
    └── src/
        ├── main.tsx                      # [Phase 1 - FROZEN]
        ├── App.tsx                       # [Phase 1 - FROZEN] Header, KPI strip, 3-column command layout
        ├── types.ts                      # [Phase 1 - FROZEN] Exact TS mirror of schemas.py
        ├── api.ts                        # [Phase 1 - FROZEN] Typed fetch helpers
        └── components/
            ├── VideoTelemetryPanel.tsx   # [Worker 1] Annotated MP4, FPS, <10m MPE card, Gemini damage card, exports
            ├── TacticalMapPanel.tsx      # [Worker 2] Dark Leaflet map, SAR overlay, routes, Google Maps satellite deep-link
            └── AgentDispatchPanel.tsx    # [Worker 3] 3-agent LangGraph trace, weighted priority bars, dispatch cards this one ryt?