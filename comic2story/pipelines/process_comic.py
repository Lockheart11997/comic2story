from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import re
import cv2

from comic2story.config.settings import get_paths
from comic2story.utils.io import ensure_dir, list_images
from comic2story.core.bubble_detector import BubbleDetector
from comic2story.core.ocr import ocr_image_bgr
from comic2story.core.facts import generate_facts_from_bubbles
from comic2story.core.groq_client import groq_generate

"""
End-to-end pipeline orchestration.

This module connects CV, OCR and NLP stages into
a single reproducible workflow.
"""

@dataclass
class GroqModels:
    facts_model: str = "llama-3.1-8b-instant"
    scene_notes_model: str = "llama-3.1-8b-instant"
    story_model: str = "llama-3.3-70b-versatile"

@dataclass
class Params:
    yolo_conf: float = 0.55
    bubbles_pad_panel: int = 70
    bubbles_pad_crop: int = 18
    scenes_per_batch: int = 10
    sleep_between_calls_sec: int = 12

def _page_folder(pages_root: Path, page_idx: int, page_name: str) -> Path:
    return pages_root / f"{page_idx:03d}_{page_name}"

# This function acts as a black-box pipeline:
# inputs: comic pages
# outputs: scene notes and final story

def run_pipeline(
    comic_images_dir: Path,
    page_start: int | None,
    page_end: int | None,
    models: GroqModels,
    params: Params,
) -> tuple[Path, Path]:
    paths = get_paths()
    ensure_dir(paths.pages_root)
    ensure_dir(paths.compiled_root)

    weights = paths.models_root / "bubble_detector.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Missing YOLO weights: {weights}. Run: python -m comic2story.pipelines.download_models")

    images = list_images(comic_images_dir)
    if not images:
        raise RuntimeError(f"No images found in {comic_images_dir}")

    # Determine range
    start = 1 if page_start is None else page_start
    end = len(images) if page_end is None else page_end
    start = max(1, start)
    end = min(len(images), end)
    if start > end:
        raise ValueError("Invalid range: start > end")

    detector = BubbleDetector(weights)

    selected = [(i, images[i-1]) for i in range(start, end + 1)]

    # 1) per-page: detect -> crop -> ocr -> facts_llm.txt
    for page_idx, img_path in selected:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        page_dir = ensure_dir(_page_folder(paths.pages_root, page_idx, img_path.stem))
        crops_dir = ensure_dir(page_dir / "bubble_crops")

        boxes = detector.detect(img, conf=params.yolo_conf)
        ordered = detector.order_boxes_reading(boxes, pad=params.bubbles_pad_panel)
        crops = detector.crop_boxes(img, ordered, pad=params.bubbles_pad_crop)

        # save crops + OCR
        all_lines: list[str] = []
        for bi, crop in enumerate(crops, start=1):
            crop_path = crops_dir / f"bubble_{bi:02d}.jpg"
            cv2.imwrite(str(crop_path), crop)

            lines = ocr_image_bgr(crop)
            (crops_dir / f"bubble_{bi:02d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            all_lines.extend(lines)

        # facts via Groq
        facts = generate_facts_from_bubbles(all_lines, model=models.facts_model)
        (page_dir / "facts_llm.txt").write_text(facts + "\n", encoding="utf-8")

        # 2) scene notes — chunked (stable)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        scene_notes_all = paths.compiled_root / f"scene_notes_{stamp}_all.txt"

        def parse_facts(text: str) -> tuple[str | None, list[str]]:
            time_line = None
            facts = []
            for raw in text.splitlines():
                line = raw.strip()
                if not line:
                    continue
                if line.upper().startswith("TIME:"):
                    time_line = line[5:].strip()
                    continue
                if line.startswith("-"):
                    f = re.sub(r"\s+", " ", line[1:].strip())
                    if f:
                        facts.append(f)
            return time_line, facts

        def build_outline_for_pages(selected_pages: list[tuple[int, Path]]) -> str:
            lines = []
            used = 0
            for page_idx, img_path in selected_pages:
                page_dir = _page_folder(paths.pages_root, page_idx, img_path.stem)
                facts_path = page_dir / "facts_llm.txt"
                if not facts_path.exists():
                    continue

                time_hint, facts = parse_facts(facts_path.read_text(encoding="utf-8"))
                facts = facts[:6]
                if not facts:
                    continue

                used += 1
                if time_hint and time_hint.lower() not in {"unknown", "n/a", "none"}:
                    lines.append(f"SCENE_FROM_PAGES: {page_idx} (TIME_HINT: {time_hint})")
                else:
                    lines.append(f"SCENE_FROM_PAGES: {page_idx}")

                for f in facts:
                    lines.append(f"- {f}")
                lines.append("")
            # print for debugging
            print("Outline pages used:", used, "of", len(selected_pages))
            return "\n".join(lines).strip()

        def chunk_list(items, n):
            return [items[i:i + n] for i in range(0, len(items), n)]

        CHUNK_SIZE = 10
        chunks = chunk_list(selected, CHUNK_SIZE)

        all_scene_notes = []
        for ci, chunk in enumerate(chunks, start=1):
            outline = build_outline_for_pages(chunk)
            if not outline:
                continue

            prompt = f"""
    You are a screenplay analyst. Convert factual bullet points into SCENE NOTES.

    Hard rules:
    - DO NOT write a story.
    - DO NOT write prose paragraphs.
    - DO NOT add new plot events.
    - Keep names ONLY if clearly present in the facts.
    - Remove obvious OCR garbage.
    - If a bullet is unclear, ignore it.
    - IMPORTANT: write header exactly as "SCENE:".

    Output format (repeat as needed):
    SCENE:
    - Time: (use TIME_HINT if present, else "unknown")
    - Location: (unknown if not stated)
    - Characters: (comma-separated names if present, else "unknown")
    - Tone: (1 short phrase)
    - What happens:
      - ...
      - ...
    - Outcome:
      - ...

    FACTS INPUT:
    {outline}
    """.strip()

            notes = groq_generate(prompt, max_tokens=1200, temperature=0.12, model=models.scene_notes_model)

            # basic validation + one retry
            if "SCENE" not in notes:
                notes = groq_generate(prompt + "\n\nREMINDER: output MUST contain SCENE blocks.", max_tokens=1200,
                                      temperature=0.05, model=models.scene_notes_model)

            chunk_path = paths.compiled_root / f"scene_notes_{stamp}_chunk_{ci:02d}.txt"
            chunk_path.write_text(notes + "\n", encoding="utf-8")
            all_scene_notes.append(notes.strip())

        scene_notes_all.write_text("\n\n---\n\n".join(all_scene_notes).strip() + "\n", encoding="utf-8")

    # 3) story batched
    from comic2story.pipelines.story_batched import generate_story_batched
    story_path = generate_story_batched(
        scene_notes_path=scene_notes_all,
        out_dir=paths.compiled_root,
        model=models.story_model,
        temperature=0.25,
        max_tokens=2500,
        scenes_per_batch=params.scenes_per_batch,
        sleep_between_calls_sec=params.sleep_between_calls_sec,
    )

    return scene_notes_all, story_path
