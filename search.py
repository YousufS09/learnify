import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

load_dotenv()

llm = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=60,
    max_retries=2,
)
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
MODEL = "openai/gpt-oss-120b"

WEIGHTS = {"relevance": 0.3, "quality": 0.3, "trust": 0.2, "level": 0.2}

def ask_json(prompt):
    response = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    text = response.choices[0].message.content.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    for attempt in range(3):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            print("Reply was not valid JSON, retrying...")
            response = llm.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            text = response.choices[0].message.content.strip()
            text = text.replace("```json", "").replace("```", "").strip()
    raise ValueError("Gemini did not return valid JSON after 3 tries")


def make_queries(topic, level):
    prompt = f"""A {level} learner wants to learn "{topic}".
Write 3 web search queries to find learning resources:
1. a beginner tutorial or article
2. a video explanation
3. official documentation or a course

Return ONLY JSON in this exact format, with no other text:
{{"queries": ["query 1", "query 2", "query 3"]}}"""
    return ask_json(prompt)["queries"]


def judge_results(topic, level, results):
    listing = "\n\n".join(
        f"[{i}] Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}"
        for i, r in enumerate(results)
    )
    prompt = f"""A {level} learner is studying "{topic}".
Score each search result below as a learning resource, from 1 to 10:
- relevance: does it directly teach "{topic}"?
- quality: is it clear, accurate and in-depth?
- trust: is the source reputable (universities, official docs, known educators score high)?
- level: is it suitable for a {level} learner?

{listing}

Return ONLY JSON in this exact format, one entry per result:
{{"scores": [{{"id": 0, "relevance": 8, "quality": 7, "trust": 9, "level": 8}}]}}"""
    return ask_json(prompt)["scores"]


def rank(results, scores):
    by_id = {s["id"]: s for s in scores}
    ranked = []
    for i, r in enumerate(results):
        s = by_id.get(i)
        if s is None:
            continue
        total = sum(WEIGHTS[k] * s[k] for k in WEIGHTS)
        ranked.append({**r, "score": round(total, 2)})
    return sorted(ranked, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    topic, level = "recursion", "beginner"
    queries = make_queries(topic, level)
    print("Queries:", queries)

    results = []
    for q in queries:
        found = tavily.search(query=q, max_results=2)["results"]
        results.extend(found)

    scores = judge_results(topic, level, results)
    for r in rank(results, scores):
        print(f"{r['score']:5}  {r['title']}  |  {r['url']}")