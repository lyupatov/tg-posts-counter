from telethon import TelegramClient
from sentence_transformers import SentenceTransformer
import numpy as np
from openai import OpenAI  # NOTE: Рекомендую использовать AsyncOpenAI для дальнейшей реализации async/await парадигмы

from constants import (
    API_ID,
    API_HASH,
    OPENAI_KEY,
    CHANNEL,
    MODEL_NAME,
    OPENAI_MODEL,
    OPENAI_ROLE,
    MESSAGES_LIMIT,
)
from helpers import get_prompt

tg = TelegramClient("session", API_ID, API_HASH)
ai = OpenAI(api_key=OPENAI_KEY)
model = SentenceTransformer(MODEL_NAME)


async def main():
    await tg.start()

    print("Подключились")

    texts = []

    async for msg in tg.iter_messages(CHANNEL, limit=MESSAGES_LIMIT):
        if msg.text:  # NOTE: Не строгая фильтрация, если есть "мусорные" посты - слишком короткие, если таковые имеются
            texts.append(msg.text)

    print("Постов:", len(texts))

    vectors = model.encode(texts)  # NOTE: Можно использовать arg: batch_size=32, чтобы не хранить все в RAM
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    question = input("Вопрос: ")

    q_vec = model.encode([question])[0]
    q_vec = q_vec / np.linalg.norm(q_vec)

    scores = np.dot(vectors, q_vec)
    best_id = np.argmax(scores)

    best_text = texts[best_id]

    print("\nНашли текст:")
    print(best_text[:200])

    try:
        response = await ai.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": OPENAI_ROLE,
                    "content": get_prompt(question, best_text)
                }
            ]
        )

        print("\nОтвет:")
        print(response.choices[0].message.content)

    except Exception as e:
        print(f"Ошибка при запросе к модели OpenAI: {str(e)[:200]}")


with tg:
    tg.loop.run_until_complete(main())
