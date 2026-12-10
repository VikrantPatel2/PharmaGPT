
import asyncio

from openai import AsyncOpenAI
from langchain_ollama import OllamaEmbeddings

from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import Faithfulness, AnswerRelevancy


# ==========================================
# 1. CONNECT TO LOCAL QWEN MODEL
# ==========================================

ollama_client = AsyncOpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1",
    timeout=180.0,
)

evaluator_llm = llm_factory(
    model="qwen2.5:3b",
    provider="openai",
    client=ollama_client,
)


# ==========================================
# 2. RAGAS EMBEDDING ADAPTER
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


evaluator_embeddings = OllamaRagasEmbeddings()


# ==========================================
# 3. EVALUATE FAITHFULNESS
# ==========================================

async def evaluate_faithfulness(question, answer, contexts):

    metric = Faithfulness(
        llm=evaluator_llm
    )

    result = await metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts
    )

    return result.value


# ==========================================
# 4. EVALUATE ANSWER RELEVANCY
# ==========================================

async def evaluate_answer_relevancy(question, answer):

    metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        strictness=3
    )

    result = await metric.ascore(
        user_input=question,
        response=answer
    )

    return result.value


# ==========================================
# 5. RUN BOTH EVALUATIONS
# ==========================================

async def main():

    test_question = (
        "What is pharmaceutical process validation?"
    )

    test_answer = (
        "Process validation is the collection and evaluation "
        "of data, from the process design stage through commercial "
        "production, which establishes scientific evidence that "
        "a process is capable of consistently delivering quality products."
    )

    test_contexts = [
        """
        Process validation is the collection and evaluation of data,
        from the process design stage through commercial production,
        which establishes scientific evidence that a process is
        capable of consistently delivering quality products.
        """
    ]

    try:

        print("\n========== PHARMAGPT RAGAS EVALUATION ==========")

        print("\nRunning Faithfulness evaluation...")

        faithfulness_score = await evaluate_faithfulness(
            test_question,
            test_answer,
            test_contexts
        )

        print(
            "Faithfulness:",
            round(float(faithfulness_score), 3)
        )

        print("\nRunning Answer Relevancy evaluation...")

        relevancy_score = await evaluate_answer_relevancy(
            test_question,
            test_answer
        )

        print(
            "Answer Relevancy:",
            round(float(relevancy_score), 3)
        )

        print("\n========== FINAL RESULTS ==========")

        print(
            f"Faithfulness: {float(faithfulness_score):.3f}"
        )

        print(
            f"Answer Relevancy: {float(relevancy_score):.3f}"
        )

    except Exception as error:

        print("\n========== EVALUATION ERROR ==========")
        print(type(error).__name__)
        print(str(error))

    finally:

        await ollama_client.close()


if __name__ == "__main__":
    asyncio.run(main())
