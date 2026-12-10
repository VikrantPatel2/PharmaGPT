
import re
import asyncio

from openai import AsyncOpenAI
from langchain_ollama import OllamaEmbeddings

from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import Faithfulness, AnswerRelevancy


# ==========================================
# 1. BASIC TEXT EVALUATION
# ==========================================

def tokenize(text):
    """Convert text into lowercase words."""
    return set(re.findall(r"\b[a-zA-Z]{3,}\b", text.lower()))


def evaluate_basic_metrics(question, answer, documents):

    question_words = tokenize(question)
    answer_words = tokenize(answer)

    if not documents:
        return {
            "context_relevance": 0,
            "answer_coverage": 0
        }

    context_text = " ".join(
        doc.page_content for doc in documents
    )

    context_words = tokenize(context_text)

    relevance = (
        len(question_words & context_words)
        / max(len(question_words), 1)
    ) * 100

    coverage = (
        len(answer_words & context_words)
        / max(len(answer_words), 1)
    ) * 100

    return {
        "context_relevance": round(relevance, 2),
        "answer_coverage": round(coverage, 2)
    }


# ==========================================
# 2. OLLAMA EMBEDDING ADAPTER
# ==========================================

class OllamaRagasEmbeddings(BaseRagasEmbedding):

    def __init__(self):
        super().__init__()

        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text"
        )

    def embed_text(self, text, **kwargs):
        return self.embeddings.embed_query(text)

    async def aembed_text(self, text, **kwargs):
        return await asyncio.to_thread(
            self.embed_text,
            text
        )


# ==========================================
# 3. RAGAS EVALUATION
# ==========================================

async def evaluate_with_ragas(question, answer, documents):

    client = AsyncOpenAI(
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        timeout=180.0
    )

    try:

        evaluator_llm = llm_factory(
            model="qwen2.5:3b",
            provider="openai",
            client=client
        )

        evaluator_embeddings = OllamaRagasEmbeddings()

        contexts = [
            doc.page_content
            for doc in documents
            if doc.page_content.strip()
        ]

        if not contexts:
            return {
                "ragas_faithfulness": None,
                "answer_relevancy": None
            }

        # FAITHFULNESS

        print("\nRunning RAGAS Faithfulness...")

        faithfulness_metric = Faithfulness(
            llm=evaluator_llm
        )

        faithfulness_result = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        faithfulness_score = round(
            float(faithfulness_result.value) * 100, 2
        )

        print("Faithfulness:", faithfulness_score)

        # ANSWER RELEVANCY

        print("\nRunning RAGAS Answer Relevancy...")

        relevancy_metric = AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=3
        )

        relevancy_result = await relevancy_metric.ascore(
            user_input=question,
            response=answer
        )

        relevancy_score = round(
            float(relevancy_result.value) * 100, 2
        )

        print("Answer Relevancy:", relevancy_score)

        return {
            "ragas_faithfulness": faithfulness_score,
            "answer_relevancy": relevancy_score
        }

    finally:
        await client.close()


# ==========================================
# 4. MAIN EVALUATION FUNCTION
# ==========================================

def evaluate_rag(question, answer, documents):

    results = evaluate_basic_metrics(
        question,
        answer,
        documents
    )

    results["ragas_faithfulness"] = None
    results["answer_relevancy"] = None
    results["ragas_error"] = None

    if not documents or not answer.strip():
        return results

    try:

        ragas_results = asyncio.run(
            evaluate_with_ragas(
                question,
                answer,
                documents
            )
        )

        results.update(ragas_results)

    except Exception as error:

        results["ragas_error"] = (
            f"{type(error).__name__}: {str(error)}"
        )

        print("\nRAGAS evaluation failed:")
        print(results["ragas_error"])

    return results
