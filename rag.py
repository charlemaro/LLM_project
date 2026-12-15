"""Step 3 - RAG with LangChain.
Retrieve relevant chunks -> put them in a prompt -> ask Claude.
Run: python rag.py "How many leave days do employees get?"
"""
import sys

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

from common import load_config
from search import search

cfg = load_config()

llm = ChatAnthropic(
    model=cfg["model"],
    api_key=cfg["anthropic_api_key"],
    max_tokens=cfg["max_tokens"],
)

prompt = ChatPromptTemplate.from_template(
    "Answer using only the context. If the answer is not there, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

chain = prompt | llm  # LangChain pipeline: prompt -> LLM

question = sys.argv[1]
context = "\n".join(text for _, text in search(question, cfg))
print(chain.invoke({"context": context, "question": question}).content)
