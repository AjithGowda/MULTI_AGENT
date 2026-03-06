import os
from dotenv import load_dotenv
load_dotenv()

# Enable LangSmith tracing
os.environ["LANGSMITH_TRACING"] = "true"

from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

DB_FAISS_PATH = "faiss_db"
DB_INDEX = "faiss_index"
embedding = OllamaEmbeddings(model="llama3")
db = FAISS.load_local(DB_FAISS_PATH, index_name=DB_INDEX, embeddings=embedding, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.5)


llm_prompt = ChatPromptTemplate.from_template("""You are a helpful medical assistant that answers questions.
Context: {context}
Question: {question}
Answer:""")

parser = StrOutputParser()

def symptom_agent(question):
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])
    output = parser.invoke(llm.invoke(llm_prompt.invoke({"context": context, "question": question})))
    return output

def research_agent(question, arxiv_tool):
    research_data = arxiv_tool.run(question)
    research_output = llm.invoke(f"Summarise the research for the patient: \n {research_data}")
    return research_output

def safety_agent(question):
    safety_data =  llm.invoke(f"Check the safety of the following treatment for the patient: \n {question}")
    return safety_data


