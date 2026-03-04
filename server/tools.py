from langchain_community.utilities import ArxivAPIWrapper
from langchain.tools import BaseTool

class ArxivTool(BaseTool):
    name = "arxiv_research"
    description = "Search Medical research papers from arxiv"
    
    def _run(self, query: str):
        arxiv = ArxivAPIWrapper(top_k_results=3)
        return arxiv.run(query)
    
    async def _arun(self, query: str):
        raise NotImplementedError("No research is found")


arxiv_tool = ArxivTool()
response = arxiv_tool.run("What are the latest advancements in AI for healthcare?")