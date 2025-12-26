import os
from groq import Groq

DEFAULT_MODEL = "llama-3.1-8b-instant"

def groq_generate(prompt: str, max_tokens: int = 400, temperature: float = 0.15, model: str = DEFAULT_MODEL) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Set it in your environment variables and restart your terminal/IDE."
        )

    client = Groq(api_key=api_key)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful assistant that follows formatting rules strictly."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return resp.choices[0].message.content.strip()
