"""Step 4 - Agent workflow with LangGraph.
Graph:  retrieve -> (found anything?) -> answer -> end
                         |no
                         +-> no_answer -> end   (skips the LLM call, saves tokens)
Run: python agent.py "How many leave days do employees get?"
"""
import sys
from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph

from common import load_config
from search import search

cfg = load_config()
llm = ChatAnthropic(
    model=cfg["model"],
    api_key=cfg["anthropic_api_key"],
    max_tokens=cfg["max_tokens"],
)


class State(TypedDict):  # data passed between steps
    question: str
    context: str
    answer: str


def retrieve(state: State):
    chunks = search(state["question"], cfg)
    return {"context": "\n".join(text for _, text in chunks)}


def answer(state: State):
    msg = f"Answer using only this context:\n{state['context']}\n\nQuestion: {state['question']}"
    return {"answer": llm.invoke(msg).content}


def no_answer(state: State):
    return {"answer": "I could not find this in the documents."}


def route(state: State):  # decide the next step
    return "answer" if state["context"] else "no_answer"


graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("answer", answer)
graph.add_node("no_answer", no_answer)
graph.set_entry_point("retrieve")
graph.add_conditional_edges("retrieve", route)
graph.add_edge("answer", END)
graph.add_edge("no_answer", END)
app = graph.compile()

print(app.invoke({"question": sys.argv[1]})["answer"])
