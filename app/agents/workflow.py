import re
from app.config import settings
from typing import TypedDict
from app.db import get_order, event, facts, history, record_refund_request, decide_refund_request
from app.services.facts import memory_question
ORDER_RE = re.compile(r'\bORD[- ]?(\d{4})\b', re.I)

class state(TypedDict,total=False):
    question : str
    thread_id : str
    order_id : str
    intent : str
    policy : str
    order : dict | None
    policy_source:str
    desions : str
    answer : str
    memories: list[str]
    known_facts: dict[str, str]

def classify(q):
    q = q.lower()
    if memory_question(q):
        return "memory"
    if any(x in q for x in ('i want a refund', 'request a refund', 'process a refund', 'issue a refund',
        'initiate a refund', 'refund my', 'refund me', 'money back', 'cancel my order', 'start a refund',
        'refund for order', 'please refund', 'want my money back')): return 'refund'
    if any(x in q for x in ('policy', 'return window', 'return a product', 'return an item',
        'how many days', 'shipping fee', 'shipping charge', 'cancellation', 'refund timing',
        'how long does it take', 'damaged product', 'damaged item', 'lost in transit', 'eligible for')): return 'policy'
    if any(x in q for x in ('status', 'where is', 'check order', 'check my order',
        'has my order', 'delivery', 'delayed', 'shipped', 'order')): return 'status'
    return 'general'
