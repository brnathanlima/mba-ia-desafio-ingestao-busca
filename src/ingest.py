import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
DATABASE_URL = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL")

def ingest_pdf():
    loader = PyPDFLoader(PDF_PATH)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    document = loader.load()
    chunks = text_splitter.split_documents(document)

    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)

    pgvector = PGVector(connection=DATABASE_URL, collection_name=PG_VECTOR_COLLECTION_NAME, embeddings=embeddings)
    ids = [f"{PG_VECTOR_COLLECTION_NAME}-{i}" for i in range(len(chunks))]
    pgvector.add_documents(chunks, ids=ids)


if __name__ == "__main__":
    ingest_pdf()