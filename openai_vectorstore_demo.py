import os
from openai import OpenAI
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
load_dotenv()
with open("store_id.txt", "r") as f:
    storeid = f.read().strip()

# print("Imported store ID:", storeid)

# Load API key from environment
api_key = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
client = OpenAI(api_key=api_key)
client1=InferenceClient(token=HF_TOKEN)


# -------------------------------
# STEP 3 — Query the vector store
# -------------------------------

# 3. Search in the vector store
query = input("please enter the query : ")
search_res = client.vector_stores.search(
    vector_store_id=storeid,
    query=query,
    max_num_results=3
)

#print("Search results:", search_res.data)   # list of matching chunks

# 4. Use results as context and ask the model
if search_res.data:
    # Combine content from top result(s)
    # Use attribute access
    context = "\n".join([item.content[0].text for item in search_res.data])


    resp = client1.chat.completions.create(
        model="qwen/Qwen2.5-7B-Instruct",
        messages=[
            {"role": "system", "content": "please answer the question accurate and precise and not expalination just to the point. and like json as you get in content. and give complete json not change any value same as its store in content like copy and complete data.it includea all data after path of api and not include responses part or farther and need every single element in json without change. Use the following context to answer:"},
            {"role": "system", "content": context},
            {"role": "user", "content": query}
        ]
    )
    print("Answer:", resp.choices[0].message.content)
else:
    print("No relevant context found.")
