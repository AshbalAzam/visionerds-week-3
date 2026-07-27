from openai import OpenAI
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from summarizing import *

load_dotenv()

raw_chat = []

loader = PyPDFLoader(file_path="./test.pdf")
document = loader.load()

text_split = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_split.split_documents(documents=document)

SYSTEM_PROMPT = """you are a helpful assisstant you have to give the very concise answer to
the provided context. if user input has spelling mistake and some how similarity with chunks you have to give me answer"""

# print(chunks)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector = Chroma(
    collection_name="testing",
    embedding_function=embedding_model
)

embedding = vector.add_documents(chunks)
# print(embedding)

while True:
    user_input = input("enter your query: ")

    if user_input == "404":
        break

    raw_chat.append({"role": "user", "content": user_input})

    result = vector.similarity_search(user_input, k=5)

    context = "\n".join([doc.page_content for doc in result])

    system_prompt = """Give a concise answer to the question based on the following context: {context}
Conversation so far:
"""

    temp_chat = raw_chat.copy()
    temp_chat.append({"role": "system", "content": system_prompt})

    print(temp_chat)

    chat_summary = summary(temp_chat)

    print(chat_summary, "\n\n\n")

    # update_question = rewriter(chat_summary, user_input)
    # print(update_question, "\n\n\n")

    # raw_chat[:] = raw_chat[-4:]

    # result = open_router(raw_chat, update_question)
    result = open_router(chat_summary, user_input)

    print(result, "\n\n\n")

    raw_chat.append({"role": "assistant", "content": result})