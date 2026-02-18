
from groq import Groq

from papers_rag.config import CHAT_MODEL, GROQ_API_KEY


def generate_answer(
    prompt: str,
    model: str = CHAT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    """
    Generate answer using Groq's chat completion API.
    """

    client = Groq(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un assistant expert en analyse de rapports publics "
                    "et financiers. Réponds de manière précise, structurée "
                    "et cite les éléments pertinents du contexte."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content.strip()

