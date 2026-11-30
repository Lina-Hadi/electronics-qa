import json
import os
from app.rag import client, MODEL
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

judge_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url = "https://api.groq.com/openai/v1",
)

JUDGE_MODEL = "openai/gpt-oss-120b"

JUDGE_PROMPT = """You are a strict evaluator of a question-answering system about electronics.
You receive a QUESTION, the CONTEXT passages retrieved from the documents, and the ANSWER produced by the system.
Judge the ANSWER using ONLY the CONTEXT. Do not use your own knowledge to decide what is true.

Score each criterion from 1 to 5:
- relevance: does the answer address the question? (1 = off-topic, 5 = fully on-topic)
- faithfulness: is every claim supported by the context? (1 = mostly invented, 5 = every claim supported)
- completeness: does the answer cover what the context allows? (1 = misses almost everything, 5 = nothing important missing)

Special case: if the context does not contain the information and the answer clearly says so,
this is the CORRECT behaviour: give faithfulness 5.

List every claim of the answer that is NOT supported by the context in "unsupported_claims".

Return ONLY a JSON object, with no text before or after:
{{"relevance": int, "faithfulness": int, "completeness": int, "unsupported_claims": [str], "explanation": str}}

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
"""

def format_context(chunks):
    return "\n\n".join(f"[{i}] ({c['source']})\n{c['text']}" for i, c in enumerate(chunks, start=1))

def parse_json(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    return json.loads(raw)

def judge(question, chunks, answer_text):
    prompt = JUDGE_PROMPT.format(
        question=question,
        context=format_context(chunks),
        answer=answer_text
    )
    response = judge_client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = response.choices[0].message.content

    try:
        return parse_json(raw)
    except json.JSONDecodeError:
        return {"error": "invalid JSON from judge", "raw": raw}

if __name__ == "__main__":
    from app.rag import answer

    q = "What input voltage range does the Raspberry Pi Pico accept on its VSYS pin?"
    text, chunks, usage = answer(q)
    print("REAL ANSWER:", text)
    print(json.dumps(judge(q, chunks, text), indent=2))

    fake = "VSYS accepts 12 V to 24 V, and the Pico has built-in WiFi."
    print("FAKE ANSWER:", fake)
    print(json.dumps(judge(q, chunks, fake), indent=2))