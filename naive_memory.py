from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
SYSTEM_PROMPT= """you are a software engineer with 5 year of experience you need 
to aske from user about his problem first you have to ask him about himself like 
name or intro then ypu have to ask about what problem he is been facing and 
you have to give him solution for it"""

api=os.getenv("OPENROUTER_API_KEY")
openrouter_url = os.getenv("OPENROUTER_BASE_URL")
ai_model = os.getenv("OPENROUTER_MODEL")

# print(api)
# print(openrouter_url)
# print(model)

client= OpenAI(api_key=api,base_url=openrouter_url)

chat_store=[]
words_count=0

print("its software engineer here, give me your intro and problem")
 
while True:
    
    user_input= input("INPUT: ")
    if user_input==404:
        break
    chat_store.append({"role": "user", "content": user_input})
    
    response = client.chat.completions.create(
        model=ai_model,
        messages=chat_store   )
    
    reply= response.choices[0].message.content
    
    chat_store.append({"role": "assistant", "content": reply })
    
    words_count=sum(len(msg["content"].split()) for msg in chat_store)
    token_count= words_count*1.3
    print(reply,"\n\n\n\n\n", words_count,"\n\n\n\n\n", token_count)
    print("\n\n\enter 404 to exit ")
