from langchain_huggingface import ChatHuggingFace , HuggingFacePipeline

#this will download the model locally and all its file
llm=HuggingFacePipeline.from_model_id(model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                                      task="text-generation")
model=ChatHuggingFace(llm=llm)
result=model.invoke("What is the Capital of Delhi?")
print(result.content)