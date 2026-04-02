from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()
token= os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
#we are building llm
#repo_id is the model name
llm = HuggingFaceEndpoint(
    repo_id="MiniMaxAI/MiniMax-M2.5",
    task="text-generation",
    huggingfacehub_api_token=token
)
model=ChatHuggingFace(llm=llm)

result=model.invoke("What is the capital of India")

print(result.content)
