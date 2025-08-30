import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain import hub
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from duckduckgo_search import DDGS

# --- Embeddings + Vector Store ---
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb = Chroma(
    collection_name="smart_research",
    persist_directory="./chroma_db",
    embedding_function=embedding
)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# --- LLM Wrapper ---
print("⏳ Loading Flan-T5...")
tok = AutoTokenizer.from_pretrained("google/flan-t5-large")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")
hf_pipeline = pipeline("text2text-generation", model=model, tokenizer=tok)

llm = HuggingFacePipeline(pipeline=hf_pipeline)

# --- Prompt Template ---
prompt = PromptTemplate(
    template="Answer ONLY using the context. "
             "If unknown, say 'I don't know'.\n\n"
             "Context:\n{context}\n\nQ: {question}\nA:",
    input_variables=["context", "question"],
)

# --- Retrieval QA Chain ---
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

# --- Hybrid ask function ---
def ask(q: str) -> str:
    # 1) Try local RAG
    result = qa_chain.invoke({"query": q})
    answer = result["result"].strip()

    # 2) If answer not found → fallback to DuckDuckGo
    if "i don't know" in answer.lower() or not result["source_documents"]:
        with DDGS() as ddgs:
            hits = [r["body"] for r in ddgs.text(q, max_results=3)]
        web_context = "\n".join(hits)
        web_prompt = prompt.format(context=web_context, question=q)
        answer = llm.invoke(web_prompt).strip()

    return answer


# --- Interactive Loop ---
print("✅ Hybrid QA ready. Type 'exit' to quit, 'summary' to view chat history.")
history = []

while True:
    q = input("Ask: ")
    if q.lower() in ["exit", "quit"]:
        break
    elif q.lower() == "summary":
        if not history:
            print("\n(No questions yet)\n")
        else:
            print("\n📝 Chat Summary:")
            for i, (qq, aa) in enumerate(history, 1):
                print(f"{i}. Q: {qq}\n   A: {aa}\n")
        continue

    ans = ask(q)
    history.append((q, ans))
    print("\nAnswer:", ans, "\n")
