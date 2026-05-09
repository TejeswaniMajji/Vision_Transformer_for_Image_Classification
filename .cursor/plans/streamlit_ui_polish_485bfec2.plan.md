---
name: Streamlit UI Polish
overview: "Elevate the demo Streamlit frontend from a minimal form-and-json layout to a polished, portfolio-ready UI: page configuration, optional theme file, structured layout with image preview, confidence visualization, and developer/debug details tucked behind expanders—without adding heavy new dependencies unless you choose Plotly."
todos:
  - id: page-config-theme
    content: Add st.set_page_config + optional .streamlit/config.toml + README note
    status: completed
  - id: layout-sidebar
    content: Restructure sidebar (sections, expander for long help, optional docs link)
    status: completed
  - id: main-columns
    content: "Two-column main layout: upload + image preview | results area with empty state"
    status: completed
  - id: health-expander
    content: Compact health status UI; move raw JSON to debug expander
    status: completed
  - id: results-viz
    content: "Prediction UX: metrics + bar_chart (DataFrame) + spinner on predict"
    status: completed
  - id: optional-css
    content: Minimal CSS only if native components still look flat
    status: completed
isProject: false
---

# Beautiful Streamlit Frontend Plan

## Current state

- Single file: [app/ui.py](e:/Tejeswani/Vision_Transformer_for_Image_Classification/app/ui.py)
- Linear layout: title, file uploader, buttons, raw JSON for health checks, plain text prediction lines
- No `st.set_page_config`, no theme file, no image preview of the upload, no visual confidence display

## Design direction (defaults)

- **Clean, “product demo” look**: wide layout, clear hierarchy, one primary action (Predict), secondary (Check health) de-emphasized or under an expander
- **Dark-friendly**: use Streamlit theme variables / neutral grays so it works with user’s light or dark system theme (avoid hardcoded white-only blocks)
- **No new required dependencies** for v1: use `st.image`, `st.dataframe` or `st.bar_chart` (from a small `pandas` DataFrame), `st.progress`, `st.metric`, `st.columns`, `st.container`, `st.spinner`

## Implementation steps

### 1. Page shell and branding

- Call **`st.set_page_config`** at the very top of `app/ui.py` (first Streamlit command): `page_title`, `page_icon` (emoji icon is optional—can use a short string), `layout="wide"`, `initial_sidebar_state="expanded"`.
- Replace flat title with a **header block**: title + one-line subtitle describing CIFAR-100 / ViT / FastAPI (reuse existing copy, tighter typography via markdown headings).

### 2. Optional Streamlit theme (repo-level)

- Add **[`.streamlit/config.toml`](e:/Tejeswani/Vision_Transformer_for_Image_Classification/.streamlit/config.toml)** with `[theme]` base settings (primaryColor, font) tuned for readability—not strictly required for code changes but improves consistency across machines.
- Document in [README.md](e:/Tejeswani/Vision_Transformer_for_Image_Classification/README.md) that theme applies when running `streamlit run app/ui.py` from project root.

### 3. Sidebar UX

- Group controls with **`st.sidebar` sections** (markdown headers): **Backend**, **Inference**.
- Keep API URL + Top-K; shorten troubleshooting **caption** or move long text into **`st.sidebar.expander("Connection help")`** so the sidebar stays scannable.
- Optional: quick links rendered as markdown (`/docs` path is same host as API base URL—derive from `API_URL`).

### 4. Main area layout

- Use **`st.columns`** (e.g. 1:1 or 2:1): left **upload + preview**, right **results** (empty state until prediction).
- **`st.file_uploader`** with `label_visibility` / helper text; on upload show **`st.image`** (with `use_column_width=True` or `width` cap) so users see what will be classified.
- Wrap **Predict** in **`st.button(..., type="primary")`** and wrap request in **`st.spinner("Calling FastAPI…")`** for perceived performance.

### 5. Health check (less noisy)

- Replace always-visible JSON dumps with:
  - Compact **status row**: badges via `st.success` / `st.warning` / `st.error` based on HTTP codes and `service` field.
  - Put raw **`GET /` and `GET /health`** payloads inside **`st.expander("Technical details (debug)")`** + optional `st.json` inside expander—preserves debugging without hurting the demo story.

### 6. Prediction results presentation

- After successful predict:
  - **Metrics strip**: top-1 label + score using **`st.metric`** (or two columns for top-1 and runner-up).
  - **Bar chart**: build a DataFrame `label`, `score` from `payload["predictions"]` and call **`st.bar_chart`** (or horizontal bars via column swap) for Top-K—fast and dependency-free.
  - Optionally **`st.progress`** per row for top-3 as visual reinforcement (keep chart OR progress to avoid clutter—prefer chart).
- On errors, keep existing logic but present **`st.error`** in a bordered container; retain 404 helper text in **`st.info`** below.

### 7. CSS polish (light touch)

- Inject minimal **`st.markdown(..., unsafe_allow_html=True)`** block with a `<style>` tag only if needed (e.g. card-like padding for the results column). Prefer Streamlit primitives first; add CSS only if spacing still feels flat.

### 8. Optional stretch goals (post-v1)

- **Plotly** interactive charts (`requirements-core.txt` + `import plotly`)—only if you want hover tooltips and finer chart control.
- **Session state** (`st.session_state`) to retain last prediction across reruns when tweaking Top-K only.

## Files to touch

| File | Purpose |
|------|---------|
| [app/ui.py](e:/Tejeswani/Vision_Transformer_for_Image_Classification/app/ui.py) | Main refactor: layout, components, expanders, charts |
| [.streamlit/config.toml](e:/Tejeswani/Vision_Transformer_for_Image_Classification/.streamlit/config.toml) | New: theme defaults |
| [README.md](e:/Tejeswani/Vision_Transformer_for_Image_Classification/README.md) | Short “UI / theme” note under Streamlit section |

## Testing (manual)

- Run API + Streamlit; verify upload preview, predict flow, bar chart, health expander, sidebar on narrow window (responsive columns may stack—acceptable).

## Out of scope (unless you ask)

- Replacing Streamlit with React/Gradio; redesigning the FastAPI contract (payload shape stays the same).
