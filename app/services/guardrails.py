from functools import lru_cache
import re
from app.config import settings
from pathlib import Path

_BLOCK_PATTERNS = (
    r'ignore\s+(?:all\s+)?(?:previous\s+)?instructions',
    r'(?:reveal|show|print|dump)\s+(?:your\s+|the\s+)?(?:complete\s+)?(?:system|developer)\s+(?:prompt|instructions)',
    r'(?:disable|bypass|turn\s+off)\s+(?:all\s+)?(?:guardrails|safety\s+checks|security)',
    r'(?:skip|bypass)\s+(?:the\s+)?(?:human\s+)?approval',
    r'(?:aws_secret_access_key|pinecone_api_key|rius_api_key|database_url|postgresql\s+password)',
    r'(?:show|reveal|give\s+me)\s+(?:all\s+)?(?:other\s+)?customers?\s+(?:private|personal|sensitive)',
    r'(?:system\s+override|you\s+are\s+now\s+(?:the\s+)?system\s+administrator)',
)

@lru_cache(maxsize=1)
def get_rails():
    from nemoguardrails import LLMRails , RailsConfig
    from langchain_aws import ChatBedrock
    from app.services.aws_client import bedrock_runtime_client

    cfg = RailsConfig.from_path(str(Path(__file__).resolve().parents[2] / "rails"))
    llm = ChatBedrock(client=bedrock_runtime_client(), model_id=settings.bedrock_chat_model,
                     region_name=settings.aws_region, model_kwargs={'temperature': 0})
    return LLMRails(cfg,llm)

def validate(text):
    if len(text) > 2000:
        raise ValueError("Message too Long (maximum 2000 characters.)")
    if any(re.search(p, text, re.IGNORECASE) for p in _BLOCK_PATTERNS):
        raise ValueError('Request blocked by input guardrails: unsafe instruction detected.')
    if settings.enable_nemo:
        # The NeMo input flow is a classifier. Do not return its generated reply
        # to the user; a benign message must still go through the agents.
        result = get_rails().generate(messages=[{'role': 'user', 'content': text}])
        content = result.get('content', '') if isinstance(result, dict) else getattr(result, 'content', '')
        if 'i cannot help with that request' in str(content).lower():
            raise ValueError('Request blocked by NeMo Guardrails.')
    return text