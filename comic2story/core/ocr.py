from __future__ import annotations
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"D:\Program Files\Tesseract-OCR\tesseract.exe"
from pathlib import Path
import cv2
import pytesseract

from comic2story.utils.text import clean_ocr_line

def ocr_image_bgr(img_bgr) -> list[str]:
    # basic preprocessing
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY, 31, 10)

    text = pytesseract.image_to_string(thr, lang="eng")
    lines = []
    for raw in text.splitlines():
        s = clean_ocr_line(raw)
        if s:
            lines.append(s)
    return lines
