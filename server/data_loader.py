import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data/sample_diabetes.txt"
DB_FAISS_PATH = "faiss_db"
DB_INDEX = "faiss_index"

loader = TextLoader(DATA_PATH)
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_documents = splitter.split_documents(documents)
embedding = OllamaEmbeddings(model="llama3")
db = FAISS.from_documents(split_documents, embedding).save_local(DB_FAISS_PATH, DB_INDEX)

print("FAISS database created and saved.")

