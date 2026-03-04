from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI
from langserve import add_routes
from lang_graph import my_chat_graph

app = FastAPI(description="Multi Agent chat Bot",  version="1.0")

add_routes(app, my_chat_graph, path="/medical")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
