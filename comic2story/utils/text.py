from __future__ import annotations
import re

def normalize_spaces(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[\t ]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def clean_ocr_line(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    # remove obvious garbage like single random chars repeats
    if len(s) < 2:
        return ""
    if re.fullmatch(r"[\W_]+", s):
        return ""
    return s
