from openai import OpenAI
import os 
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """you are a helpful assisstant you have to give the very concise answer to 
the user query"""
api = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

raw_chat = []


# def rewriter(oldchat, new_question):
#     # history = oldchat[-4:]
#     client = OpenAI(api_key=api, base_url=base_url)
#     rewrite = f"according to the previous chat {history} you have to rewrite the standalone question of user new question input {new_question}"
#     response = client.chat.completions.create(
#         messages=[{"role": "system", "content": rewrite},
#                   {"role": "user", "content": new_question}],
#         model=model,
#         temperature=0.8
#     )

#     return response.choices[0].message.content

def summary(oldchat):
    history = oldchat
    client = OpenAI(api_key=api, base_url=base_url)
    rewrite = f"according to previous chat  {history} you have to read the chat and you have to write the summary of it"
    response = client.chat.completions.create(
        messages=[{"role": "system", "content": rewrite}],
        model=model,
        temperature=0.8
    )

    return response.choices[0].message.content

def open_router(old_chat, question):
    question = question + "\n" + str(old_chat)
    client = OpenAI(api_key=api, base_url=base_url)
    response = client.chat.completions.create(
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": question}],
        model=model,
        temperature=0.8
    )
    return response.choices[0].message.content


while True:
    user_input = input("enter your query: ")
    if user_input == "404":
        break

    chat_summary = summary(raw_chat)
    print(chat_summary, "\n\n\n")

    # update_question = rewriter(chat_summary, user_input)
    # print(update_question, "\n\n\n")

    # raw_chat[:] = raw_chat[-4:]

    # result = open_router(raw_chat, update_question)
    result = open_router(chat_summary, user_input)
    print(result, "\n\n\n")

    raw_chat.append({"role": "user", "content": user_input})
    raw_chat.append({"role": "assistant", "content": result})