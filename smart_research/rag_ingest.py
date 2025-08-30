from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Step 1: Load documents ---
docs = []
docs.extend(PyPDFLoader("data/jack_and_the_beanstalk.pdf").load())
# docs.extend(TextLoader("data/notes.txt").load())

print(f"Loaded {len(docs)} documents")

# --- Step 2: Split into chunks ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,     # ✅ smaller chunks for Flan-T5
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

# --- Step 3: Embeddings ---
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- Step 4: Create / Update Chroma DB ---
vectordb = Chroma(
    collection_name="smart_research",   # ✅ consistent name
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)

vectordb.add_documents(chunks)
vectordb.persist()   # ✅ flush to disk

print(f"✅ Ingested {len(chunks)} chunks into Chroma (persisted).")
