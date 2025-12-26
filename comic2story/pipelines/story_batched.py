from __future__ import annotations
from pathlib import Path
from datetime import datetime
import re, json, time

from comic2story.core.groq_client import groq_generate

def _normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{4,}", "\n\n\n", s)
    return s.strip()

def _split_scenes(scene_notes_text: str) -> list[str]:
    """
    Accepts:
      - SCENE:
      - SCENE 1:
      - SCENE 12:
      - Scene 3:
    Normalizes them into split points and returns full scene blocks.
    """
    t = scene_notes_text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize common variants like "Scene 1:" -> "SCENE 1:"
    t = re.sub(r"(?im)^\s*scene\s+", "SCENE ", t)   # case-insensitive

    # Split before any "SCENE" line (with optional number), keeping delimiter in the chunk
    parts = re.split(r"(?im)(?=^\s*SCENE(?:\s+\d+)?\s*:)", t)

    scenes = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Must start with SCENE
        if re.match(r"(?im)^SCENE(?:\s+\d+)?\s*:", p):
            scenes.append(p)

    return scenes


def _chunk_list(items: list[str], n: int) -> list[list[str]]:
    return [items[i:i+n] for i in range(0, len(items), n)]

def _safe_json_load(s: str) -> dict:
    s = s.strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON object found in model output.")
    return json.loads(m.group(0))

def _build_batch_prompt(batch_scenes: list[str], state: dict | None, batch_i: int, total_batches: int) -> str:
    state_block = json.dumps(state, ensure_ascii=False, indent=2) if state else "null"
    scenes_block = "\n\n".join(batch_scenes)
    return f"""
You are adapting a comic screenplay into a cohesive literary story.

You will receive:
1) Prior STATE (memory) from what has already been written
2) The next SCENE NOTES batch to adapt

Your job:
- Write continuous PROSE that continues the story naturally.
- Preserve the comic tone scene-by-scene using each scene's "Tone".
- Do NOT invent new plot events, new characters, or new outcomes.
- If details are unknown, keep them vague (do not guess specifics).
- Do NOT summarize earlier parts. Continue forward.

Continuity rules:
- Names must stay consistent.
- Cause-and-effect must stay consistent.
- If the scene notes are unclear, write minimally for that scene.

Output must be valid JSON with exactly these keys:
- "story_text": string (prose continuation ONLY)
- "state": object with compact continuity memory for the next batch:
    {{
      "known_characters": [..],
      "current_location": "... or unknown",
      "time_context": "... or unknown",
      "open_threads": [..short..],
      "last_scene_outcome": "...short.."
    }}

Batch {batch_i}/{total_batches}

PRIOR_STATE:
{state_block}

NEXT_SCENE_NOTES:
{scenes_block}
""".strip()

def generate_story_batched(
    scene_notes_path: Path,
    out_dir: Path,
    model: str,
    temperature: float,
    max_tokens: int,
    scenes_per_batch: int,
    sleep_between_calls_sec: int,
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scene_notes = _normalize_text(scene_notes_path.read_text(encoding="utf-8"))
    scenes = _split_scenes(scene_notes)
    if not scenes:
        raise RuntimeError("No SCENE blocks found in scene notes.")

    batches = _chunk_list(scenes, scenes_per_batch)

    out_story = out_dir / f"story_{stamp}_batched_from_{scene_notes_path.stem}.txt"
    out_state = out_dir / f"story_{stamp}_state_from_{scene_notes_path.stem}.json"

    state = None
    story_parts: list[str] = []

    for i, batch in enumerate(batches, start=1):
        prompt = _build_batch_prompt(batch, state, i, len(batches))
        raw = groq_generate(prompt, max_tokens=max_tokens, temperature=temperature, model=model)
        data = _safe_json_load(raw)
        part = (data.get("story_text") or "").strip()
        state = data.get("state") or state
        if part:
            story_parts.append(part)
        if not part:
            # Retry with stronger instruction to produce prose
            raw = groq_generate(
                prompt + "\n\nIMPORTANT: story_text MUST be non-empty prose continuation.",
                max_tokens=max_tokens,
                temperature=max(0.15, temperature),
                model=model
            )
            data = _safe_json_load(raw)
            part = (data.get("story_text") or "").strip()
        if sleep_between_calls_sec > 0 and i != len(batches):
            time.sleep(sleep_between_calls_sec)

    final_story = "\n\n".join(story_parts).strip()
    out_story.write_text(final_story + "\n", encoding="utf-8")
    out_state.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_story
