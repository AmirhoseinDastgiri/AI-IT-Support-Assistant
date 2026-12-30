"""Answer questions in the user's language (German or English) from the top 3
retrieved chunks only. Excerpts in either language are used.

Retrieval is unchanged: the existing LangChain rewrite produces the search
query, and the same Chroma index, embedding model and top 3 are used. The
original question (not the rewrite) and the full text of the top 3 chunks go
to the chat model. Cited sources are taken from the retrieved metadata.
"""

import re
import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from main.search_chunks import (
    EMBEDDING_MODEL,
    OPENROUTER_BASE_URL,
    TOP_K,
    build_index,
    build_rewriter,
    embed,
    load_chunks,
    read_setting,
    rewrite,
)
from prompts import load_prompt

QUESTIONS = [
    "Ich wechsle intern das Team.\nWer stellt den Antrag für meine neuen Zugänge?",
    "Wie lautet die Telefonnummer der neuen Führungskraft beim Teamwechsel?",
]
NO_ANSWER = "Die gefundenen Dokumente enthalten dazu keine Angabe."
NO_ANSWER_EN = "The retrieved documents do not contain this information."
NUMBER_PATTERN = re.compile(r"\+?\d(?:[\d\s/().-]*\d)?")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
SOURCES_PATTERN = re.compile(r"QUELLEN:\s*(.*?)\s*$", re.IGNORECASE | re.DOTALL)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", load_prompt("rag_answer_system.txt", NO_ANSWER=NO_ANSWER, NO_ANSWER_EN=NO_ANSWER_EN)),
    ("human", "{question}"),
])

# Text chat only (Assistant.run_rag without a separate answer question): the same prompt
# plus a relevance rule, so an excerpt about another device, app or problem never
# produces an answer. ANSWER_PROMPT itself stays unchanged (its hash is logged by the
# evaluations; the screenshot and voice searches put their own rule into the question).
SAME_PROBLEM_RULE = load_prompt("rag_same_problem_rule.txt")
_NO_ANSWER_LINE = "- Wenn die Auszüge die Frage nicht beantworten"
_answer_system = ANSWER_PROMPT.messages[0].prompt.template
assert _answer_system.count(_NO_ANSWER_LINE) == 1
CHAT_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _answer_system.replace(_NO_ANSWER_LINE, SAME_PROBLEM_RULE + _NO_ANSWER_LINE)),
    ("human", "{question}"),
])


def retrieve(collection, query, api_key):
    result = collection.query(
        query_embeddings=embed([query], api_key),
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]


def source_label(meta):
    if "page" in meta:
        location = f", page {meta['page']}"
    elif "sheet" in meta:
        location = f", sheet {meta['sheet']}"
    else:
        location = ""
    return f"{meta['source']}{location} — {meta['heading']}"


def format_context(hits):
    return "\n\n".join(
        f"[{number}] {source_label(hit['metadata'])}\n{hit['text']}" for number, hit in enumerate(hits, start=1)
    )


def split_sources(text, hit_count):
    match = SOURCES_PATTERN.search(text)
    if not match:
        return text.strip(), []
    cited = []
    for number in re.findall(r"\d+", match.group(1)):
        index = int(number)
        if 1 <= index <= hit_count and index not in cited:
            cited.append(index)
    return text[: match.start()].strip(), cited


def is_phone_like(value):
    digits = re.sub(r"\D", "", value)
    return len(digits) >= 6 and not DATE_PATTERN.fullmatch(value)


def report_numbers(hits):
    print("Numbers in retrieved chunks:")
    phone_found = False
    for rank, hit in enumerate(hits, start=1):
        values = [m.strip() for m in NUMBER_PATTERN.findall(hit["text"])]
        phones = [v for v in values if is_phone_like(v)]
        phone_found = phone_found or bool(phones)
        print(f"  #{rank}: {', '.join(values) if values else 'none'}"
              + (f"  -> phone-like: {', '.join(phones)}" if phones else ""))
    print(f"Phone number in retrieved chunks: {'yes' if phone_found else 'no'}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")

    collection = build_index(load_chunks(), api_key)
    print(f"Chunks indexed in Chroma: {collection.count()} (embeddings: {EMBEDDING_MODEL})")
    print(f"Chat model: {chat_model}")

    rewriter = build_rewriter(api_key, chat_model)
    llm = ChatOpenAI(model=chat_model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    for number, question in enumerate(QUESTIONS, start=1):
        search_query = rewrite(rewriter, question)
        hits = retrieve(collection, search_query, api_key)

        print(f"\n{'=' * 70}\nQuestion {number}: {' '.join(question.split())}")
        print(f"Search query (rewritten): {search_query}")
        print("Retrieved:")
        for rank, hit in enumerate(hits, start=1):
            print(f"  #{rank}  {source_label(hit['metadata'])}  (distance {hit['distance']:.4f})")

        report_numbers(hits)

        raw_answer = answer_chain.invoke({"question": question, "context": format_context(hits)})
        answer, cited = split_sources(raw_answer, len(hits))
        print(f"\nAnswer:\n{answer}")
        print("\nSources:")
        if cited:
            for index in cited:
                print(f"  - {source_label(hits[index - 1]['metadata'])}")
        else:
            print("  (none cited)")


if __name__ == "__main__":
    main()
