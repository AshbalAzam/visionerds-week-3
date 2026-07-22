from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_classic.chains import ConversationChain
from langchain_openai import ChatOpenAI
from openai import OpenAI
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
load_dotenv()

loader = PyPDFLoader(file_path="./day13/test.pdf")
documents = loader.load()

text_split = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

chunks = text_split.split_documents(documents)
texts = [doc.page_content for doc in chunks]

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma(
    collection_name="RAG_v1",
    embedding_function=embedding_model,
    persist_directory="./chroma_database"
)

vector_store.add_documents(chunks)

open_router_api_key = os.getenv("OPENROUTER_API_KEY")
openrouter_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

client = OpenAI(api_key=open_router_api_key, base_url=openrouter_url)

memory = ConversationBufferWindowMemory(k=5)

llm = ChatOpenAI(
    model=model,
    temperature=0.5,
    openai_api_key=open_router_api_key,
    openai_api_base=openrouter_url,
)

conversation = ConversationChain(
    llm=llm,
    memory=memory,
)


while True:
    user_input = input("enter your query: ")
    if user_input==404:
        break
    result = vector_store.similarity_search(user_input, k=4)

    # print([doc.page_content for doc in result])

    context = "\n\n".join([doc.page_content for doc in result])
    system_prompt = "Give concise answer of the question based on the following context:\n{context}, the user input is {user_input}"

    chat = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        temperature=0.5,
    )

    reply = chat.choices[0].message.content
    print(reply)

    memory.save_context({"input": user_input}, {"output": reply})
    print("\n\n\n" ,memory)
