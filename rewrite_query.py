from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """you are a software engineer with 5 year of experience you need
to ask from user about his problem first you have to ask him about himself like
name or intro then you have to ask about what problem he is facing and
you have to give him solution for it"""

api = os.getenv("OPENROUTER_API_KEY")
openrouter_url = os.getenv("OPENROUTER_BASE_URL")
ai_model = os.getenv("OPENROUTER_MODEL")

client = OpenAI(api_key=api, base_url=openrouter_url)

chat_store = []
words_count = 0


def rewrite_query(chat_history, new_question):
    history = chat_history[-4:]  

    messages = [
        {
            "role": "system",
            "content": """Rewrite the user's latest question so it is completely standalone
            using the conversation context. Return only the rewritten question."""
        }
    ]

    messages.extend(history)

    messages.append(
        {
            "role": "user",
            "content": "Rewrite this question to be standalone" + new_question
        }
    )

    response = client.chat.completions.create(
        model=ai_model,
        messages=messages
    )

    return response.choices[0].message.content.strip()


print("its software engineer here, give me your intro and problem")

while True:

    user_input = input("emter query: ")

    if user_input == "404":
        break

    rewritten_question = rewrite_query(chat_store, user_input)
    print("Rewritten Query:", rewritten_question)

    chat_store.append(
        {
            "role": "user",
            "content": rewritten_question
        }
    )

    response = client.chat.completions.create(
        model=ai_model,
        messages=chat_store
    )

    reply = response.choices[0].message.content

    chat_store.append(
        {
            "role": "assistant",
            "content": reply
        }
    )

    words_count = sum(len(msg["content"].split()) for msg in chat_store)
    token_count = words_count * 1.3

    print(reply, "\n\n\n\n\n", words_count, "\n\n\n\n\n", token_count)
    print("\n\nenter 404 to exit")