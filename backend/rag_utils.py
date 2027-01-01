
import os
import re
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

CITY_ALIASES = {
    "atlanta": "ASH-ATL",
    "midtown": "ASH-ATL",
    "boston": "ASH-BOS",
    "harbor": "ASH-BOS",
    "chicago": "ASH-CHI",
    "loop": "ASH-CHI",
    "denver": "ASH-DEN",
    "union": "ASH-DEN",
    "miami": "ASH-MIA",
    "brickell": "ASH-MIA",
    "seattle": "ASH-SEA",
    "pike": "ASH-SEA",
}


def is_substantive_chunk(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    content_lines = []
    for ln in lines:
        if ln.startswith("#") or re.fullmatch(r"[\|\-\s:]+", ln):
            continue
        if "|" in ln:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if len(cells) >= 3 and all(len(c) <= 22 and not re.search(r"\d", c) for c in cells):
                continue
        content_lines.append(ln)
    return len(" ".join(content_lines)) >= 40


def retrieve(query: str, vectorstore: FAISS, k: int = 4) -> list[str]:
    if vectorstore is None:
        raise ValueError("Pass an initialized FAISS vectorstore.")

    query_lower = query.lower()

    # 1. Exact property-code + city/neighborhood alias boost
    codes = set(re.findall(r"\bASH-[A-Z]{3}\b", query.upper()))
    for alias, code in CITY_ALIASES.items():
        if alias in query_lower:
            codes.add(code)

    property_boosted = []
    if codes:
        for doc in vectorstore.docstore._dict.values():
            if any(code in doc.page_content.upper() for code in codes) and is_substantive_chunk(doc.page_content):
                property_boosted.append(doc)

    # 1b. Domain keyword boost for conduct/noise, cancellation, OTA, and Advance Purchase
    keyword_terms = []
    if any(w in query_lower for w in ("loud", "noise", "quiet", "midnight", "neighbor")):
        keyword_terms.append("quiet hours")
    if any(w in query_lower for w in ("late cancel", "no-show", "one-night", "one night")):
        keyword_terms.append("one night")
    if any(w in query_lower for w in ("online travel agency", "ota", "third party", "agency")):
        keyword_terms.append("online travel agency")
    if any(w in query_lower for w in ("advance purchase", "move my", "date change", "non-changeable")):
        keyword_terms.append("advance purchase")

    keyword_boosted = []
    if keyword_terms:
        for doc in vectorstore.docstore._dict.values():
            text_l = doc.page_content.lower()
            if any(term in text_l for term in keyword_terms) and is_substantive_chunk(doc.page_content):
                keyword_boosted.append(doc)

    # 2. Diverse semantic retrieval via MMR
    effective_k = max(k, 6) if len(codes) >= 2 else k
    mmr_docs = vectorstore.max_marginal_relevance_search(
        query, k=max(effective_k * 3, 12), fetch_k=25, lambda_mult=0.7
    )

    seen = set()
    final_docs = []
    for doc in property_boosted + keyword_boosted + mmr_docs:
        key = doc.page_content.strip()
        if key in seen or not is_substantive_chunk(key):
            continue
        seen.add(key)
        final_docs.append(doc)
        if len(final_docs) >= effective_k:
            break

    return [
        f"Content:\n{d.page_content}\n\nMetadata:\n{d.metadata}"
        for d in final_docs
    ]


def generate(query: str, retrieved_chunks: list[str], model: ChatOpenAI) -> str:
    prompt = f"""
    You are an AI assistant answering questions about AuroraStay hotel booking and policy rules.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant details needed to answer the query completely, including conditions, fees, caps, and exceptions.
    4. Do not omit property codes, rate-plan caveats, or escalation requirements.
    5. Focus only on information directly relevant to the user's query; omit unrelated policy sections.
    6. Answer the user's specific question directly and concisely.
    7. If the retrieved information conflicts, clearly mention the conflict.
    8. If the information is insufficient, say:
       "The available policy documents do not contain enough information to answer this question."

    Answer:
    """
    response = model.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore: FAISS | None = None,
):
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE") or None,
    )

    retrieved_chunks = retrieve(query=query, vectorstore=vectorstore, k=k)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)
    return answer, retrieved_chunks
