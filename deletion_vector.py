import os
from openai import OpenAI
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
load_dotenv()
# Load API key from environment
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

stores = client.vector_stores.list()
if stores.data==[]:
    print("No vector stores found.")
else:
    for s in stores.data:
        
        print("Vector Store Name:", s.name)
        print("Vector Store ID:", s.id)
        print("Created At:", s.created_at)
        print("-" * 50)
        # client.vector_stores.delete(s.id)
        # print(f"Deleted Vector Store with ID: {s.id}")
