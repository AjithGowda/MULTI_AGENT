from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, END
from agents import symptom_agent, safety_agent, research_agent
from tools import arxiv_tool

class MedicalRAGState(TypedDict):
    query: str
    response: NotRequired[str]

def router(state: MedicalRAGState):
    question = state["query"].lower()
    if "research" in question or "study" in question:
        return "research"
    return "symptom"

def run_symptom(state: MedicalRAGState):
    response = symptom_agent(state["query"])
    return {"response": response}

def run_research(state: MedicalRAGState):
    response = research_agent(state["query"], arxiv_tool)
    return {"response": response}

def run_safety(state: MedicalRAGState):
    response = safety_agent(state["query"])
    return {"response": response}


workflow = StateGraph(MedicalRAGState)
workflow.add_node("symptom", run_symptom)
workflow.add_node("research", run_research)
workflow.add_node("safety", run_safety)

workflow.set_entry_point("symptom")
workflow.add_conditional_edges("symptom", router, {
    "research": "research",
    "safety": "safety",
    "symptom": END
})
workflow.add_edge("research", END)
workflow.add_edge("safety", END)    

my_chat_graph = workflow.compile()