from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

# Define the conversation state
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Define tools
@tool(description="Returns the current price of the given stock symbol.")
def get_stock_price(symbol: str) -> float:
    return {"MSFT": 200.3, "AAPL": 100.4, "AMZN": 150.0, "RIL": 87.6}.get(symbol, 0.0)

@tool(description="Buy stocks of a given symbol with specified quantity and total price")
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    decision = interrupt(f"Approve buying {quantity} {symbol} stocks for ${total_price:.2f}?")
    if decision == "yes":
        return f"You bought {quantity} shares of {symbol} for ${total_price:.2f}"
    else:
        return "Buying declined."

# Bind tools to model
tools = [get_stock_price, buy_stocks]
llm = init_chat_model("google_genai:gemini-2.0-flash")
llm_with_tools = llm.bind_tools(tools)

# Create chatbot node
def chatbot_node(state: State):
    msg = llm_with_tools.invoke(state["messages"])
    return {"messages": [msg]}

# Build graph
memory = MemorySaver()
builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "chat_session_1"}}
state = None
print("Welcome to LeoBot! (Type 'stop' or 'exit' to quit.)")

# 🌀 Main loop
while True:
    in_message = input("\nYou: ")
    if in_message.lower() in {"stop", "exit"}:
        print("LeoBot: Goodbye! 👋")
        break

    if state is None:
        state = {"messages": [{"role": "user", "content": in_message}]}
    else:
        state["messages"].append({"role": "user", "content": in_message})

    # Invoke LangGraph
    state = graph.invoke(state, config=config)

    # 🛑 Check for interrupt (buy/sell approval)
    if "__interrupt__" in state:
        print(f"\nLeoBot wants your approval:\n{state['__interrupt__']}")
        decision = input("Approve (yes/no): ")
        state = graph.invoke(Command(resume=decision), config=config)

    # ✅ Final bot response
    print("LeoBot:", state["messages"][-1].content)
