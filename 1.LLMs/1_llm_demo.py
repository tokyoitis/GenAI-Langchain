from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()


llm = HuggingFaceEndpoint()

result = llm.invoke("What is the capital of India?")

print(result)