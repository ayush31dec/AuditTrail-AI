"""LLM-as-judge: Gemini grades each generated answer on three questions.

    faithfulness      Are the answer's claims supported by the retrieved context?  (hallucination check)
                      = supported claims / all claims. An answer that only says "I don't know" has
                      no claims and scores 1.0 (it invented nothing).
    answer_relevance  Does the answer address the question that was asked?        (1-5, scaled to 0-1)
    correctness       Does it agree with the reference answer in the golden set?   (1-5, scaled to 0-1)

Why a custom judge instead of RAGAS: one structured-output call per question (cheaper and easier
to explain), it reuses the project's Gemini setup, and the prompt below is fully visible.
Known limit: the judge is the same model family as the generator, so it can be lenient.
Set EVAL_JUDGE_MODEL to grade with a different (ideally stronger) Gemini model.
"""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict evaluator of a retrieval-augmented question-answering system for a finance and "
     "procurement team. Grade only what you are given. Do not use outside knowledge."),
    ("human",
     "QUESTION:\n{question}\n\n"
     "RETRIEVED CONTEXT (the only information the system was allowed to use):\n{context}\n\n"
     "SYSTEM ANSWER:\n{answer}\n\n"
     "REFERENCE ANSWER (written by a human expert):\n{reference}\n\n"
     "Tasks:\n"
     "1. Split the SYSTEM ANSWER into atomic factual claims. For each claim decide if the RETRIEVED CONTEXT "
     "supports it. Statements like 'I don't know' or 'the documents do not say' are not claims.\n"
     "2. answer_relevance (1-5): 5 = directly and fully answers the question, 1 = off-topic.\n"
     "3. correctness (1-5): compare with the REFERENCE ANSWER. 5 = same key facts and numbers, "
     "3 = partly right or missing a key fact, 1 = wrong or contradicts it. If the reference says the "
     "documents do not contain the information, a refusal scores 5 and any invented answer scores 1.\n"
     "4. One short sentence of reasoning."),
])


class Claim(BaseModel):
    claim: str
    supported: bool = Field(description="True if the retrieved context supports this claim")


class JudgeVerdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    answer_relevance: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    reasoning: str = ""


@lru_cache(maxsize=1)
def _judge_chain():
    # Imported lazily: these need backend/ on sys.path and an API key
    from config.settings import settings
    from langchain_google_genai import ChatGoogleGenerativeAI
    from rag.llm import get_llm

    judge_model = os.getenv("EVAL_JUDGE_MODEL")
    llm = (
        ChatGoogleGenerativeAI(model=judge_model, google_api_key=settings.GOOGLE_API_KEY, temperature=0)
        if judge_model else get_llm()
    )
    return JUDGE_PROMPT | llm.with_structured_output(JudgeVerdict)


def judge_answer(question: str, context: str, answer: str, reference: str) -> dict:
    """Return {faithfulness, answer_relevance, correctness, reasoning, claims} with scores in 0-1."""
    verdict: JudgeVerdict = _judge_chain().invoke(
        {"question": question, "context": context or "(nothing retrieved)", "answer": answer, "reference": reference}
    )
    supported = sum(c.supported for c in verdict.claims)
    return {
        "faithfulness": round(supported / len(verdict.claims), 4) if verdict.claims else 1.0,
        "answer_relevance": round((verdict.answer_relevance - 1) / 4, 4),
        "correctness": round((verdict.correctness - 1) / 4, 4),
        "reasoning": verdict.reasoning,
        "claims": [c.model_dump() for c in verdict.claims],
    }
