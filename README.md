# AARU India — Universal AI Market Intelligence Platform

Dual-product repository connecting the AARU Corporate Platform and the interactive AARU Simulation Studio.

## Repository Structure
- **`/` (Root — Vercel Static Deployment):** Corporate landing page & 23-sector Universal Product Taxonomy Matrix (`index.html`, `styles.css`, `script.js`, `vercel.json`). Deployed at `https://aaru-india.vercel.app`.
- **`/studio/` (Separate Simulator Product):** Streamlit + PyTorch Two-Tower Neural Network + DuckDB Persona Engine (`studio/app.py`, `studio/aaru/`, `studio/models/`, representative Parquet shards).

## Connected Bidirectional Workflow
- Clicking **Get Started** or any Sub-Sector's **Status Dot** on the main site redirects to Studio with query parameters (`?nav=simulator&industry=...&category=...&src=taxonomy&return_url=...`).
- `studio/app.py` reads those parameters to open directly in **Universal Market Predictor**, auto-select the chosen Industry & Category, and route **Corporate Site ↗** cleanly back to the origin platform.

## Hosting Studio (`/studio/app.py`)
- **Streamlit Community Cloud:** Create a new app pointing to `raaylucifer1-netizen/AARU-India` (branch `main`, main file path `studio/app.py`, URL `https://aaru-india-studio.streamlit.app`).
- **Docker Hosting:** Build directly from `studio/Dockerfile` (`streamlit run app.py --server.port=8501`).
