"""
rag/generator.py

Sends the retrieved chunks + user question to GPT-4o
and returns a grounded answer.

The system prompt forces the LLM to answer ONLY from context.
This is what prevents hallucination.
"""

from openai import OpenAI


def generate_answer(query: str, chunks: list[str], api_key: str) -> str:
    """
    Generate an answer using GPT-4o grounded in the retrieved chunks.

    Args:
        query  : the user's question
        chunks : retrieved text chunks from the PDF
        api_key: OpenAI API key

    Returns:
        The LLM's answer as a string
    """
    client = OpenAI(api_key=api_key)

    context = "\n\n---\n\n".join(chunks)

    system_prompt = (
        """You are a precise question-answering assistant.
        Answer using ONLY the provided context.
        CRITICAL: Your answer must contain the same key nouns as the question.
        - Question contains "company" → answer must say "The company is X" or "X is the company"
        - Question contains "skills" → answer must say "The skills are X, Y, Z"  
        - Question contains "role" → answer must say "The role is X"
        Never drop the questioned noun from your answer. 1 sentence maximum."""
    )

    user_prompt = f"""Document excerpts:
{context}

Question: {query}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    return response.choices[0].message.content
