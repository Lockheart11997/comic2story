from __future__ import annotations
from comic2story.core.groq_client import groq_generate

"""
NLP module.
Converts raw OCR text into structured factual statements.

This layer reduces hallucinations in downstream text generation
by forcing the model to operate on extracted facts.
"""


def generate_facts_from_bubbles(bubble_lines: list[str], model: str) -> str:
    if not bubble_lines:
        return ("TIME: unknown"
                "FACTS:"
                "- No readable dialogue on this page (silent or purely visual scene)."
                "- Continue the story using visual continuity from adjacent scenes.")


    scene_text = "\n".join(f"- {t}" for t in bubble_lines if t.strip())

    prompt = f"""
Task: produce a STRICT factual summary of the scene using ONLY the bubbles below.

Rules:
- Do NOT invent any people, roles, or setting details.
- Use ONLY what is explicitly stated.
- Skip garbled or unclear lines.
- Output format EXACTLY:
  TIME: ...
  FACTS:
  - ...
  - ...
(3–8 bullet points)

BUBBLES:
{scene_text}
""".strip()

    return groq_generate(prompt, max_tokens=220, temperature=0.1, model=model)

# Facts are intentionally kept short and explicit.
# This helps preserve information without introducing new events.
