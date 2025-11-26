import os
from openai import OpenAI
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
load_dotenv()
# Load API key from environment
api_key = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
client = OpenAI(api_key=api_key)
client1=InferenceClient(token=HF_TOKEN)
STORE_ID_FILE = "store_id.txt"
def main():
    # -------------------------------
    # STEP 1 — Create a vector store
    # -------------------------------
    global storeid
    store_name = "my_api_headers_store"
    store = client.vector_stores.create(name=store_name)
    print(f"Vector store created with ID: {store.id}")
    storeid=store.id
    # -------------------------------
    # STEP 2 — Upload JSON data
    # -------------------------------
    # Make sure you have a JSON file, e.g., headers.json
    file_streams = [open("./docs.json", "rb")]
    file_batch = client.vector_stores.file_batches.upload_and_poll(
        vector_store_id=store.id,
        files=file_streams
    )
    print("Upload status:", file_batch.status)
    with open(STORE_ID_FILE, "w") as f:
        f.write(store.id)
    return store.id

if __name__ == "__main__":
    # Only runs when file is executed directly
    main()