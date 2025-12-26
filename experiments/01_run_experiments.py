"""
Воссозданные прошлые версии для сравнения
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any
import re
import json
import time
import inspect

import cv2
import numpy as np
import pandas as pd
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"D:\Program Files\Tesseract-OCR\tesseract.exe"

"""
Baseline experiments for Comic2Story.

This script compares naive approaches (baselines)
against the structured multi-stage pipeline.

Since the task is creative and has no ground-truth text,
we use proxy metrics such as OCR noise and story structure.
"""


# =========================
# Robust project root
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "comic_raw"
REPORTS_ROOT = PROJECT_ROOT / "reports" / "experiments"
OUT_DIR = REPORTS_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# CONFIG (adjust if needed)
# =========================
SESSION_NAME = None       # e.g. "overwatch1" or None to auto-pick last
MAX_PAGES = 8             # keep small for experiments
RANDOM_SAMPLE = False

TESS_LANG = "eng"         # change if needed: "eng+rus"

# Groq models used in baselines
GROQ_MODEL_FAST = "llama-3.1-8b-instant"
GROQ_MODEL_BETTER = GROQ_MODEL_FAST

MAX_OCR_LINES_FOR_LLM = 80
MAX_TOKENS_STORY_BASELINE = 900
TEMPERATURE_FREE = 0.7


# =========================
# Groq client from your project
# =========================
from comic2story.core.groq_client import groq_generate


# =========================
# Optional: YOLO bubble detector (for extra comparison)
# If your project has a different function name/path, we’ll ignore safely.
# =========================
try:
    from comic2story.core.bubble_detector import detect_bubbles_yolo  # expected helper
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False


# =========================
# UTIL: session + pages
# =========================
def pick_session_folder() -> Path:
    if not RAW_ROOT.exists():
        raise RuntimeError(f"Missing folder: {RAW_ROOT}")

    sessions = sorted([p for p in RAW_ROOT.iterdir() if p.is_dir()])
    if not sessions:
        raise RuntimeError("No sessions found in data/comic_raw/<session>")

    if SESSION_NAME:
        cand = RAW_ROOT / SESSION_NAME
        if not cand.exists():
            raise RuntimeError(f"SESSION_NAME='{SESSION_NAME}' not found in {RAW_ROOT}")
        return cand

    return sessions[-1]


def load_page_paths(session: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    pages = [p for p in sorted(session.iterdir()) if p.suffix.lower() in exts]
    if not pages:
        raise RuntimeError(f"No image pages found in session: {session}")

    if RANDOM_SAMPLE:
        import random
        return random.sample(pages, min(MAX_PAGES, len(pages)))

    return pages[: min(MAX_PAGES, len(pages))]


# =========================
# EXP A: heuristic bubbles (baseline CV)
# =========================
Box = Tuple[int, int, int, int]  # x1,y1,x2,y2

def heuristic_bubble_boxes(img_bgr: np.ndarray) -> List[Box]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th2 = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img_bgr.shape[:2]
    boxes: List[Box] = []

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        # crude filters (baseline on purpose)
        if area < 2500:
            continue
        if area > 0.35 * w * h:
            continue
        if cw < 40 or ch < 25:
            continue
        boxes.append((x, y, x + cw, y + ch))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


# =========================
# OCR helpers
# =========================
def ocr_crop(img_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    return pytesseract.image_to_string(gray, lang=TESS_LANG)


def normalize_ocr_lines(text: str) -> List[str]:
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        s = re.sub(r"\s+", " ", s)
        lines.append(s)
    return lines


def ocr_whole_page(img_bgr: np.ndarray) -> List[str]:
    return normalize_ocr_lines(ocr_crop(img_bgr))


def ocr_from_boxes(img_bgr: np.ndarray, boxes: List[Box]) -> List[str]:
    out: List[str] = []
    h, w = img_bgr.shape[:2]
    for (x1, y1, x2, y2) in boxes:
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)
        crop = img_bgr[y1:y2, x1:x2]
        out.extend(normalize_ocr_lines(ocr_crop(crop)))
    return out


# =========================
# Metrics
# =========================
def ocr_quality_metrics(lines: List[str]) -> Dict[str, Any]:
    if not lines:
        return dict(lines=0, avg_len=0.0, short_ratio=1.0, garbage_ratio=1.0)

    lens = [len(x) for x in lines]
    short_ratio = sum(1 for L in lens if L < 4) / len(lens)

    def is_garbage(s: str) -> bool:
        letters = sum(ch.isalpha() for ch in s)
        return letters < max(2, int(0.35 * len(s)))

    garbage_ratio = sum(1 for s in lines if is_garbage(s)) / len(lines)

    return dict(
        lines=len(lines),
        avg_len=float(sum(lens) / len(lens)),
        short_ratio=float(short_ratio),
        garbage_ratio=float(garbage_ratio),
    )


def story_metrics(text: str) -> Dict[str, Any]:
    t = text.strip()
    if not t:
        return dict(chars=0, paragraphs=0, ends_cleanly=False)

    paras = [p for p in t.split("\n\n") if p.strip()]
    ends_cleanly = t[-1] in ".?!…\"”’"
    return dict(chars=len(t), paragraphs=len(paras), ends_cleanly=ends_cleanly)


# =========================
# Baseline NLP: RAW OCR -> story (free prompt)
# =========================
def llm_story_from_raw_ocr(ocr_lines: List[str], model: str) -> str:
    snippet = "\n".join(ocr_lines[:MAX_OCR_LINES_FOR_LLM])
    prompt = f"""
Write a coherent story based on these text fragments from a comic.
You may infer missing transitions.

Fragments:
{snippet}
""".strip()

    return groq_generate(
        prompt,
        max_tokens=MAX_TOKENS_STORY_BASELINE,
        temperature=TEMPERATURE_FREE,
        model=model
    )


# =========================
# Baseline NLP: OCR -> scene notes -> story one-shot (still baseline)
# =========================
def llm_scene_notes_from_ocr(ocr_lines: List[str], model: str) -> str:
    snippet = "\n".join(ocr_lines[:MAX_OCR_LINES_FOR_LLM])
    prompt = f"""
Convert the fragments into scene notes. Use this format:

SCENE:
- Time: unknown
- Location: unknown
- Characters: unknown
- Tone: (1 short phrase)
- What happens:
  - ...
- Outcome:
  - ...

Fragments:
{snippet}
""".strip()

    return groq_generate(prompt, max_tokens=900, temperature=0.25, model=model)


def llm_story_from_scene_notes_one_shot(scene_notes: str, model: str) -> str:
    prompt = f"""
Write a cohesive story based on the scene notes below.
Keep the tone indicated in each scene.
You may connect scenes smoothly.

SCENE NOTES:
{scene_notes}
""".strip()
    return groq_generate(prompt, max_tokens=1400, temperature=0.45, model=model)


# =========================
# IMPROVED: run your real pipeline (black-box) with correct signature
# run_pipeline(comic_images_dir, page_start, page_end, models, params)
# =========================
def build_models_and_params() -> tuple[Any, Any]:
    """
    Tries to construct 'models' and 'params' using typical project patterns.
    If your project uses different names, this function will tell you exactly what it tried.
    """
    tried = []

    # Pattern A: config factory functions
    try:
        from comic2story.config.defaults import build_models, build_params  # type: ignore
        return build_models(), build_params()
    except Exception as e:
        tried.append(("comic2story.config.defaults.build_models/build_params", str(e)))

    # Pattern B: dataclasses + defaults
    try:
        from comic2story.config.models import Models  # type: ignore
        from comic2story.config.params import Params  # type: ignore
        return Models(), Params()
    except Exception as e:
        tried.append(("comic2story.config.models.Models + comic2story.config.params.Params", str(e)))

    # Pattern C: a single settings module
    try:
        from comic2story.config.settings import MODELS, PARAMS  # type: ignore
        return MODELS, PARAMS
    except Exception as e:
        tried.append(("comic2story.config.settings.MODELS/PARAMS", str(e)))

    # Pattern D: utils load functions
    try:
        from comic2story.config.loaders import load_models, load_params  # type: ignore
        return load_models(), load_params()
    except Exception as e:
        tried.append(("comic2story.config.loaders.load_models/load_params", str(e)))

    msg = "Could not build models/params automatically.\nTried:\n"
    for name, err in tried:
        msg += f"- {name}: {err}\n"

    msg += (
        "\n✅ Fix: open comic2story/pipelines/process_comic.py and look at how Streamlit calls run_pipeline.\n"
        "Then copy that same models/params creation into this experiments file inside build_models_and_params().\n"
    )
    raise RuntimeError(msg)


def run_improved_pipeline(session_dir: Path, page_start: int, page_end: int) -> Dict[str, Any]:
    from comic2story.pipelines.process_comic import run_pipeline  # your real pipeline

    models, params = build_models_and_params()

    t0 = time.time()
    out = run_pipeline(session_dir, page_start, page_end, models, params)
    elapsed = round(time.time() - t0, 2)

    # out can be tuple(scene_path, story_path) or dict
    scene_path = None
    story_path = None

    if isinstance(out, tuple) and len(out) >= 2:
        scene_path, story_path = out[0], out[1]
    elif isinstance(out, dict):
        # try common keys
        scene_path = out.get("scene_path") or out.get("scene_notes_path") or out.get("scenes_path")
        story_path = out.get("story_path") or out.get("final_story_path")
    else:
        raise RuntimeError(f"Unexpected run_pipeline return type: {type(out)} -> {out}")

    if not scene_path or not story_path:
        raise RuntimeError(f"Could not infer scene/story paths from run_pipeline return: {out}")

    scene_text = Path(scene_path).read_text(encoding="utf-8")
    story_text = Path(story_path).read_text(encoding="utf-8")

    scenes = re.findall(r"(?im)^\s*SCENE(?:\s+\d+)?\s*:", scene_text)
    sm = story_metrics(story_text)

    return {
        "pages": page_end - page_start + 1,
        "scenes": len(scenes),
        "story_chars": sm["chars"],
        "story_paragraphs": sm["paragraphs"],
        "ends_cleanly": sm["ends_cleanly"],
        "elapsed_sec": elapsed,
        "scene_path": str(scene_path),
        "story_path": str(story_path),
        "run_pipeline_sig": str(inspect.signature(run_pipeline)),
    }


# =========================
# Results structure
# =========================
@dataclass
class PageResult:
    page_name: str
    variant: str
    bubbles: float
    ocr_lines: float
    avg_len: float
    short_ratio: float
    garbage_ratio: float
    story_chars: float
    story_paragraphs: float
    ends_cleanly: float
    output_path: str


def save_text(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


# =========================
# MAIN
# =========================
def run() -> None:
    session = pick_session_folder()
    page_paths = load_page_paths(session)

    print("Session:", session)
    print("Pages:", len(page_paths))
    print("YOLO available:", YOLO_AVAILABLE)
    print("Batched story available: True")  # not used here directly

    results: List[PageResult] = []

    # -----------------------
    # Baselines (per page)
    # -----------------------
    for i, page_path in enumerate(page_paths, start=1):
        img_bgr = cv2.imread(str(page_path))
        if img_bgr is None:
            print("Skip unreadable:", page_path)
            continue

        # Variant 1: Whole-page OCR -> raw story
        ocr_wp = ocr_whole_page(img_bgr)
        m_wp = ocr_quality_metrics(ocr_wp)
        story_wp = llm_story_from_raw_ocr(ocr_wp, model=GROQ_MODEL_FAST)
        sm_wp = story_metrics(story_wp)

        out_wp = OUT_DIR / f"{page_path.stem}__wholepage_raw_story.txt"
        results.append(PageResult(
            page_name=page_path.name,
            variant="baseline_wholepageOCR_rawStory",
            bubbles=0,
            ocr_lines=m_wp["lines"],
            avg_len=m_wp["avg_len"],
            short_ratio=m_wp["short_ratio"],
            garbage_ratio=m_wp["garbage_ratio"],
            story_chars=sm_wp["chars"],
            story_paragraphs=sm_wp["paragraphs"],
            ends_cleanly=float(sm_wp["ends_cleanly"]),
            output_path=save_text(out_wp, story_wp),
        ))

        # Variant 2: Heuristic bubbles -> raw story
        boxes_h = heuristic_bubble_boxes(img_bgr)
        ocr_h = ocr_from_boxes(img_bgr, boxes_h)
        m_h = ocr_quality_metrics(ocr_h)
        story_h = llm_story_from_raw_ocr(ocr_h, model=GROQ_MODEL_FAST)
        sm_h = story_metrics(story_h)

        out_h = OUT_DIR / f"{page_path.stem}__heuristic_raw_story.txt"
        results.append(PageResult(
            page_name=page_path.name,
            variant="baseline_heuristicBubbles_rawStory",
            bubbles=len(boxes_h),
            ocr_lines=m_h["lines"],
            avg_len=m_h["avg_len"],
            short_ratio=m_h["short_ratio"],
            garbage_ratio=m_h["garbage_ratio"],
            story_chars=sm_h["chars"],
            story_paragraphs=sm_h["paragraphs"],
            ends_cleanly=float(sm_h["ends_cleanly"]),
            output_path=save_text(out_h, story_h),
        ))

        # Variant 3: OCR -> scene notes -> story (one-shot)
        sn = llm_scene_notes_from_ocr(ocr_wp, model=GROQ_MODEL_FAST)
        out_sn = OUT_DIR / f"{page_path.stem}__baseline_scene_notes.txt"
        save_text(out_sn, sn)

        story_s = llm_story_from_scene_notes_one_shot(sn, model=GROQ_MODEL_FAST)
        sm_s = story_metrics(story_s)
        out_s = OUT_DIR / f"{page_path.stem}__baseline_scenes_oneshot_story.txt"

        results.append(PageResult(
            page_name=page_path.name,
            variant="baseline_sceneNotes_fromOCR__oneshotStory",
            bubbles=0,
            ocr_lines=m_wp["lines"],
            avg_len=m_wp["avg_len"],
            short_ratio=m_wp["short_ratio"],
            garbage_ratio=m_wp["garbage_ratio"],
            story_chars=sm_s["chars"],
            story_paragraphs=sm_s["paragraphs"],
            ends_cleanly=float(sm_s["ends_cleanly"]),
            output_path=save_text(out_s, story_s),
        ))

        print(f"[{i}/{len(page_paths)}] done:", page_path.name)

    # -----------------------
    # IMPROVED (ONCE per whole range)
    # -----------------------
    print("\nRunning IMPROVED pipeline experiment (once for full range)...")
    try:
        improved = run_improved_pipeline(
            session_dir=session,
            page_start=1,
            page_end=len(page_paths),
        )
        print("IMPROVED completed:", improved)

        # Save debug
        (REPORTS_ROOT / "improved_debug.json").write_text(
            json.dumps(improved, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # Add as a single row (ALL)
        results.append(PageResult(
            page_name="ALL",
            variant="IMPROVED_full_pipeline",
            bubbles=-1,
            ocr_lines=-1,
            avg_len=-1,
            short_ratio=-1,
            garbage_ratio=-1,
            story_chars=improved["story_chars"],
            story_paragraphs=improved["story_paragraphs"],
            ends_cleanly=float(improved["ends_cleanly"]),
            output_path=improved["story_path"],
        ))

    except Exception as e:
        print("IMPROVED pipeline failed:", e)
        # still save error to debug file
        (REPORTS_ROOT / "improved_debug.json").write_text(
            json.dumps({"error": str(e)}, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    # -----------------------
    # Save tables
    # -----------------------
    df = pd.DataFrame([r.__dict__ for r in results])

    csv_pages = REPORTS_ROOT / "metrics_pages.csv"
    df.to_csv(csv_pages, index=False, encoding="utf-8")
    print("\nSaved:", csv_pages)

    agg = df.groupby("variant").agg({
        "bubbles": "mean",
        "ocr_lines": "mean",
        "avg_len": "mean",
        "short_ratio": "mean",
        "garbage_ratio": "mean",
        "story_chars": "mean",
        "story_paragraphs": "mean",
        "ends_cleanly": "mean",
    }).reset_index()

    csv_summary = REPORTS_ROOT / "metrics_variants_summary.csv"
    agg.to_csv(csv_summary, index=False, encoding="utf-8")
    print("Saved:", csv_summary)

    print("\n--- VARIANT SUMMARY (mean) ---")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    run()
