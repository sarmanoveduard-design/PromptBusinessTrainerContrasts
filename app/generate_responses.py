"""Генерация ответов модели для разных вариантов промпта."""

from pathlib import Path
import os

from dotenv import load_dotenv
from openai import OpenAI

from app.prompts import (
    BASE_PROMPT,
    STYLE_CONTRAST_PROMPT,
    FORMAT_CONTRAST_PROMPT,
    ROLE_CONTRAST_PROMPT,
)


def get_client() -> OpenAI:
    """Создать клиента OpenAI, загрузив ключ из .env."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        msg = "Переменная OPENAI_API_KEY не найдена в .env."
        raise RuntimeError(msg)
    return OpenAI(api_key=api_key)


def call_model(client: OpenAI, prompt: str) -> str:
    """Отправить промпт в модель и вернуть текст ответа."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content or ""


def save_text(text: str, filename: str) -> None:
    """Сохранить текст в файл в папку outputs."""
    project_root = Path(__file__).resolve().parent.parent
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    file_path = outputs_dir / filename
    file_path.write_text(text, encoding="utf-8")
    print(f"Saved: {file_path}")


def main() -> None:
    """Сгенерировать ответы для базового и контрастных промптов."""
    client = get_client()

    prompts = {
        "base_prompt_response.txt": BASE_PROMPT,
        "style_contrast_response.txt": STYLE_CONTRAST_PROMPT,
        "format_contrast_response.txt": FORMAT_CONTRAST_PROMPT,
        "role_contrast_response.txt": ROLE_CONTRAST_PROMPT,
    }

    for filename, prompt in prompts.items():
        print(f"Generating: {filename} ...")
        answer = call_model(client, prompt)
        save_text(answer, filename)

    print("Done.")


if __name__ == "__main__":
    main()
