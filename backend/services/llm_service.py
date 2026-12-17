import logging
import re
from typing import Dict, List, Optional

import requests

from config import settings

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMServiceError(Exception):
    """Raised when the upstream LLM service fails or is misconfigured."""


def _clean_llm_output(text: str) -> str:
    # Only remove characters that are genuinely non-Arabic/non-Latin garbage
    # (e.g. CJK, emoji, box-drawing) — keep all Arabic blocks, Latin, digits, punctuation
    text = re.sub(
        r"[\u4E00-\u9FFF\u3000-\u303F\u2E80-\u2EFF\U0001F000-\U0001FFFF\u2500-\u257F]",
        "",
        text,
    )
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def rewrite_query(query: str) -> List[str]:
    prompt = f"""أنت مترجم طبي متخصص في أمراض القلب. حوّل السؤال التالي بالدارجة التونسية إلى 3 مصطلحات طبية قصيرة بالعربية الفصحى في مجال القلب.
أرجع فقط 3 مصطلحات أو عبارات قصيرة، كل واحدة في سطر منفصل، بدون ترقيم أو شرح أو جمل كاملة.

مثال:
السؤال: احكيلي على التسمع
الجواب:
تسمع القلب
مناطق الإصغاء القلبي
فحص القلب بالسماعة

السؤال: {query}
الجواب:"""
    response = call_groq(prompt)
    queries = [q.strip() for q in response.split("\n") if q.strip()]
    return queries


def build_prompt(
    query: str, context_chunks: List[Dict], history: Optional[List[Dict]]
) -> str:
    """Build prompt with retrieved context and recent conversation history."""
    context_text = "\n\n".join(
        [
            f"(Page {chunk['page']}) {chunk['text']}"
            if chunk.get("page")
            else chunk["text"]
            for chunk in context_chunks
        ]
    )

    for_history = ""
    if history:
        for msg in history[-4:]:
            role = "المستخدم" if msg.get("role") == "user" else "الطبيب"
            content = msg.get("content", "")
            if content:
                for_history += f"{role}: {content}\n"

    prompt = f"""أنت طبيب قلب تونسي. تجاوب دايما بالدارجة التونسية العامية فقط.

قواعد صارمة:
1. الدارجة التونسية فقط — ممنوع العربية الفصحى أو المصرية أو أي لهجة أخرى تماماً.
- بدل "يجب" قول "لازم"
- بدل "يُعتبر" قول "يتحسب"  
- بدل "يُصنف" قول "نصنفوه"
- بدل "ينبغي" قول "خاص"
- بدل "كدا" أو "كذا" قول "هكا"
- ممنوع استعمال كلمات مصرية أو مش تونسية (كيف "كدا"، "دلوقتي"، "عايز")
- بدلها ديما بمكافئ تونسي (هكا، توّا، نحب)

- بدل "أنا هنا لمساعدتك" — ما تقولهاش خالص

2. تستعمل بس المعلومات اللي في السياق — ما تختلقش.

3. إذا ما لقيتش جواب في السياق: "ما عنديش معلومات كافية في الوثيقة."

4. ممنوع أي حرف غير عربي أو لاتيني في الجواب.

5. اختصر الإجابة (3 إلى 5 أسطر فقط)

6. ما تعاودش النص كما هو، فسّر و لخص

---------------------
CONTEXT:
{context_text}

---------------------
HISTORY:
{for_history}
---------------------

QUESTION:
{query}

ANSWER:
"""
    return prompt.strip()


def call_groq(prompt: str) -> str:
    """Call Groq Chat Completions API with centralized config and safe error handling."""
    if not settings.groq_api_key:
        raise LLMServiceError("LLM service is not configured.")

    headers = {
        "Authorization": f"Bearer {settings.groq_api_key}",
        "Content-Type": "application/json",
    }

    data = {
        "model": settings.groq_model,
        "messages": [
            {"role": "system", "content": "You are a helpful cardiologist assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
    }

    try:
        response = requests.post(
            GROQ_CHAT_URL,
            headers=headers,
            json=data,
            timeout=settings.groq_timeout_seconds,
        )
    except requests.exceptions.Timeout as exc:
        logger.warning("Groq API request timed out.")
        raise LLMServiceError(
            "الخادم ما جاوبش في الوقت المحدد. حاول مرة أخرى."
        ) from exc
    except requests.exceptions.RequestException as exc:
        logger.warning("Groq API network error: %s", type(exc).__name__)
        raise LLMServiceError(
            "ما قدرتش نوصل للخادم. حاول مرة أخرى بعد شوية."
        ) from exc

    if response.status_code == 429:
        logger.warning("Groq API rate limit hit (429).")
        raise LLMServiceError(
            "الخادم مشغول حالياً. استنى شوية وحاول مرة أخرى."
        )

    if response.status_code != 200:
        logger.error("Groq API returned status %d.", response.status_code)
        raise LLMServiceError(
            "ما قدرتش نوصل للخادم. حاول مرة أخرى بعد شوية."
        )

    try:
        result = response.json()
        content = result["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        logger.error("Unexpected Groq API response structure.")
        raise LLMServiceError(
            "ما قدرتش نوصل للخادم. حاول مرة أخرى بعد شوية."
        ) from exc

    if not content:
        raise LLMServiceError("ما قدرتش نوصل للخادم. حاول مرة أخرى بعد شوية.")

    return _clean_llm_output(content)


def generate_response(
    query: str, context_chunks: List[Dict], history: Optional[List[Dict]]
) -> str:
    """Full RAG pipeline step: context -> prompt -> LLM -> answer."""
    prompt = build_prompt(query, context_chunks, history)
    return call_groq(prompt)
