from pathlib import Path

from langchain_core.documents import Document

from papers_rag.generation.generator import generate_answer


def build_prompt(query: str,
                 retrieved_items: list[Document],
                 chat_history: list = None) -> str:
    context = ""

    for i, item in enumerate(retrieved_items):
        source = item.metadata.get("source")
        doc_name = (
            Path(source).name if source else f"Document {i+1}"
        )
        context += (
            f"[Source {i+1}] "
            f"{doc_name} - page {item.metadata['page']}\n"
            f"{item.page_content}\n\n"
        )

    history_text = ""
    if chat_history:
        history_text = "\n".join(
            [f"User: {h['user']}\nAssistant: {h['assistant']}"
             for h in chat_history]
        )
    return f"""
Tu es un assistant de recherche qui aide à répondre à des questions en utilisant les \
extraits de documents fournis. Utilise uniquement les informations contenues dans les \
extraits suivants pour répondre à la question. Si tu ne sais pas, dis "Je ne sais pas".\
Ne fais aucune supposition ou inférence au-delà de ce qui est explicitement mentionné \
dans les extraits.

Historique de conversation :
{history_text}

Cite les sources en utilisant [Source X].

Context:
{context}

Question:
{query}

Answer:
"""

def rewrite_query(query: str, chat_history: list) -> str:
    if not chat_history:
        return query

    history_text = "\n".join(
        [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in chat_history[-3:]]
    )

    rewrite_prompt = f"""
Given the conversation history below, rewrite the user's latest query
so that it is fully standalone and explicit.
Etant donné l'historique de conversation ci-dessous, réécris la dernière question de \
l'utilisateur de manière à ce qu'elle soit totalement autonome et explicite.

Conversation:
{history_text}

Latest query:
{query}

Rewritten standalone query:
"""

    return generate_answer(rewrite_prompt)