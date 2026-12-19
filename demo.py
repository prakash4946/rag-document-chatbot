"""Evaluate the extractive RAG chatbot on the synthetic corpus.

Writes results.json with retrieval hit@1/@3, MRR, answer keyword
support, citation/grounding checks, and example Q&A with citations.
Also compares the TF-IDF store against the hashing-embedding store.
"""
import json
from pathlib import Path

from src.data import load_corpus, load_questions
from src.rag import HashingVectorStore, RagChatbot, TfidfVectorStore


def evaluate(chatbot: RagChatbot, questions, k: int = 3) -> dict:
    hit1, hitk, reciprocal, supported, grounded = [], [], [], [], []
    for item in questions:
        result = chatbot.answer(item.question, k=k)
        doc_ids = [hit["doc_id"] for hit in result["retrieved"]]
        hit1.append(float(bool(doc_ids) and doc_ids[0] == item.expected_doc))
        hitk.append(float(item.expected_doc in doc_ids))
        rank = doc_ids.index(item.expected_doc) + 1 if item.expected_doc in doc_ids else None
        reciprocal.append(1.0 / rank if rank else 0.0)
        supported.append(float(item.expected_keyword.lower()
                               in result["answer"].lower()))
        grounded.append(float(result["grounded"] and bool(result["citations"])))
    mean = lambda v: round(sum(v) / len(v), 4)  # noqa: E731
    return {"hit_at_1": mean(hit1), f"hit_at_{k}": mean(hitk),
            "mrr": mean(reciprocal), "answer_keyword_support": mean(supported),
            "grounded_with_citation": mean(grounded)}


def main() -> None:
    corpus, questions = load_corpus(), load_questions()
    tfidf_bot = RagChatbot(corpus, store_cls=TfidfVectorStore)
    hash_bot = RagChatbot(corpus, store_cls=HashingVectorStore)

    examples = []
    for item in questions[:3]:
        result = tfidf_bot.answer(item.question, k=3)
        examples.append({"question": item.question, "answer": result["answer"],
                         "citations": result["citations"]})
    refusal = tfidf_bot.answer("What is the capital of France?", k=3)

    results = {
        "data": "synthetic fictional policy documents; extractive answers, no LLM called",
        "n_documents": len(corpus),
        "n_chunks": len(tfidf_bot.chunks),
        "n_questions": len(questions),
        "tfidf_store": evaluate(tfidf_bot, questions),
        "hashing_store": evaluate(hash_bot, questions),
        "examples": examples,
        "out_of_scope_example": refusal["answer"],
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("TF-IDF store :", results["tfidf_store"])
    print("Hashing store:", results["hashing_store"])
    for ex in examples:
        print(f"Q: {ex['question']}\nA: {ex['answer']}")
    print("Out-of-scope:", refusal["answer"])
    print("Wrote results.json")


if __name__ == "__main__":
    main()
