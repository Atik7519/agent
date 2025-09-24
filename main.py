import os
from dotenv import load_dotenv

# --- LangChain imports ---------------------------------------------------
from langchain_google_genai import ChatGoogleGenerativeAI          # Gemini
from langchain_tavily import TavilySearch                          # Search tool
from langchain.memory import ConversationBufferMemory
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- FastAPI imports -----------------------------------------------------
from fastapi import FastAPI
from pydantic import BaseModel

# 0️⃣ Load keys -----------------------------------------------------------
load_dotenv()                     # GOOGLE_API_KEY & TAVILY_API_KEY

# 1️⃣ Gemini model (tool-use ready) ---------------------------------------
MODEL_ID = "gemini-2.5-pro"      # or "gemini-1.5-flash-latest"
llm = ChatGoogleGenerativeAI(
    model=MODEL_ID,
    temperature=0.7,
    convert_system_message_to_instructions=True  # Gemini best-practice
)

# 2️⃣ Define Tavily tool --------------------------------------------------
search_tool = TavilySearch(max_results=5)   # schema: {"query": str}
tools = [search_tool]

# 3️⃣ Bind tool schema to the model --------------------------------------
llm = llm.bind_tools(tools)                 # <-- absolutely required

# 4️⃣ Short-term memory ---------------------------------------------------
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
)

# 5️⃣ Prompt --------------------------------------------------------------
SYSTEM = (
    "You are SportMate, a helpful football assistant.\n"
    "Whenever the user asks for live, recent or latest scores or news , "
    "call the `tavily_search` tool with **one** argument: `query`.\n"
    "After the JSON returns, summarise the result in a sentence.\n"
    "For all other questions, answer normally and remember preferences."
)

prompt = ChatPromptTemplate.from_messages([ 
    ("system", SYSTEM),
    MessagesPlaceholder("chat_history", optional=True),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

# 6️⃣ Build the agent -----------------------------------------------------
core_agent = create_openai_tools_agent(llm, tools, prompt)   # generic helper
agent = AgentExecutor(agent=core_agent, tools=tools,
                      memory=memory, verbose=True)

# 7️⃣ FastAPI Integration -------------------------------------------------
app = FastAPI()

class UserMessage(BaseModel):
    message: str

@app.post("/chat")
async def chat_with_bot(user_message: UserMessage):
    msg = user_message.message
    response = agent.invoke({"input": msg})
    return {"response": response["output"]}

# 8️⃣ Run FastAPI with Uvicorn -------------------------------------------
# To run this FastAPI app, use the following command in terminal:
# uvicorn main:app --reload
# Make sure to replace 'main' with the name of your Python file (without the extension)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
