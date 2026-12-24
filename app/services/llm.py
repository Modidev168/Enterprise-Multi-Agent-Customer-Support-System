from functools import lru_cache
from langchain_aws import ChatBedrock
from app.config import settings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from services.aws_client import bedrock_runtime_client

@lru_cache(maxsize=1)
def chat_model():
    return ChatBedrock(
        client=bedrock_runtime_client(),
        model_id = settings.bedrock_chat_model,
        region_name = settings.aws_region,
        params = {
            "temperature": 0
        }
    )
def respond(system,question):
    output = chat_model().invoke([SystemMessage(content=system),HumanMessage(content=question)]).content
    if isinstance(output,str): return output
    if isinstance(output,list):
        return " ".join(x.get("text","") for x in output if isinstance(x,dict)).strip()
    return str(output)

