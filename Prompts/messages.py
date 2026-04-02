from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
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

messages=[
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="Tell me about langchain")
]
result=model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)