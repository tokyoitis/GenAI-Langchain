from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
import streamlit as slt

load_dotenv()
token= os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
llm = HuggingFaceEndpoint(
    repo_id="MiniMaxAI/MiniMax-M2.5",
    task="text-generation",
    huggingfacehub_api_token=token
)
model=ChatHuggingFace(llm=llm)

#static Prompt
slt.header('Research Tool')
user_prompt=slt.text_input('Enter your prompt')
if slt.button('Summarize'):
    result=model.invoke(user_prompt)
    slt.write(result.content)


