# comic2story

Streamlit app that turns a scanned comic (images) into a coherent literary story.

## What it does
1) Detect speech bubbles with YOLO (Ultralytics)
2) Crop bubbles in reading order
3) OCR each bubble (Tesseract)
4) Convert per-page dialogue into factual bullets (Groq)
5) Convert bullets into scene notes (Groq)
6) Convert scene notes into a continuous literary story (Groq, batched)

## Quickstart
```bash
python -m venv .venv
# activate venv
pip install -r requirements.txt

# set Groq key
export GROQ_API_KEY="..."
# Windows PowerShell:  $env:GROQ_API_KEY="..."

# download YOLO weights (one-time)
python -m comic2story.pipelines.download_models

# run UI
streamlit run streamlit_app.py
```

## Data layout
The app writes everything to `data/_debug` (compatible with your previous scripts):
- `data/_debug/pages/<page_folder>/...` : crops, OCR, facts
- `data/_debug/compiled/` : scene notes + final story

Raw uploads are stored under `data/comic_raw/<session_id>/`.
