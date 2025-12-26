from __future__ import annotations
import tempfile
from pathlib import Path
import streamlit as st

from comic2story.config.settings import get_paths
from comic2story.utils.io import ensure_dir, safe_slug
from comic2story.pipelines.process_comic import run_pipeline, GroqModels, Params

st.set_page_config(page_title="comic2story", layout="wide")

st.title("comic2story — комикс → художественный рассказ")
st.caption("Загрузи страницы комикса (изображения), выбери диапазон и получи цельный рассказ через Groq.")

paths = get_paths()
ensure_dir(paths.raw_root)
ensure_dir(paths.pages_root)
ensure_dir(paths.compiled_root)

with st.sidebar:
    st.header("Настройки")
    session_name = st.text_input("Название сессии", value="comic_session")
    facts_model = st.text_input("Groq model (facts)", value="llama-3.1-8b-instant")
    scene_model = st.text_input("Groq model (scene notes)", value="llama-3.1-8b-instant")
    story_model = st.text_input("Groq model (story)", value="llama-3.3-70b-versatile")

    yolo_conf = st.slider("YOLO confidence", 0.10, 0.95, 0.55, 0.05)
    scenes_per_batch = st.slider("SCENES per batch (story)", 3, 20, 10, 1)
    sleep_sec = st.slider("Sleep between Groq calls (sec)", 0, 30, 12, 1)

st.subheader("1) Загрузка страниц")
uploaded = st.file_uploader(
    "Выбери изображения страниц (jpg/png/webp). Можно выделить сразу много файлов.",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if uploaded:
    st.success(f"Загружено файлов: {len(uploaded)}")
else:
    st.info("Загрузи изображения, чтобы продолжить.")

colA, colB = st.columns(2)

page_start = None
page_end = None
with colA:
    mode = st.radio("Режим обработки", ["Весь комикс", "Одна страница", "Диапазон"], horizontal=False)
with colB:
    if mode == "Одна страница":
        page_start = st.number_input("Страница (1-based)", min_value=1, value=1, step=1)
        page_end = page_start
    elif mode == "Диапазон":
        page_start = st.number_input("Старт (1-based)", min_value=1, value=1, step=1)
        page_end = st.number_input("Конец (1-based)", min_value=1, value=5, step=1)

run_btn = st.button("🚀 Сгенерировать рассказ", type="primary", disabled=not uploaded)

if run_btn and uploaded:
    # save uploads to a session folder
    slug = safe_slug(session_name)
    session_id = slug
    raw_dir = ensure_dir(paths.raw_root / session_id)

    # clear previous raw files in this session
    for p in raw_dir.glob("*"):
        p.unlink()

    # write uploaded images
    for uf in uploaded:
        (raw_dir / uf.name).write_bytes(uf.getbuffer())

    st.write("Raw images saved to:", str(raw_dir))

    models = GroqModels(
        facts_model=facts_model,
        scene_notes_model=scene_model,
        story_model=story_model,
    )
    params = Params(
        yolo_conf=yolo_conf,
        scenes_per_batch=scenes_per_batch,
        sleep_between_calls_sec=sleep_sec,
    )

    with st.status("Пайплайн выполняется…", expanded=True) as status:
        try:
            scene_path, story_path = run_pipeline(
                comic_images_dir=raw_dir,
                page_start=page_start if mode != "Весь комикс" else None,
                page_end=page_end if mode != "Весь комикс" else None,
                models=models,
                params=params,
            )
            status.update(label="Готово ✅", state="complete")
        except Exception as e:
            status.update(label="Ошибка ❌", state="error")
            st.exception(e)
            st.stop()

    st.subheader("2) Результат")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Scene notes")
        txt = Path(scene_path).read_text(encoding="utf-8")
        st.text_area("scene notes", txt, height=350)
        st.download_button("⬇️ Скачать scene notes", txt.encode("utf-8"), file_name=Path(scene_path).name)

    with c2:
        st.markdown("### Финальный рассказ")
        story = Path(story_path).read_text(encoding="utf-8")
        st.text_area("story", story, height=350)
        st.download_button("⬇️ Скачать story", story.encode("utf-8"), file_name=Path(story_path).name)

    st.caption("Все промежуточные файлы сохраняются в data/_debug/pages и data/_debug/compiled.")
