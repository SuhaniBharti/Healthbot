from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from Healthbot_subgraph import medical_graph
from langchain_core.tools import tool
import requests

load_dotenv()
import pandas as pd
df = pd.read_csv("data/Virtue Foundation Ghana v0.3 - Sheet1.csv")

# FACILITY_DF = pd.read_csv("outputs/extracted_facilities.csv")
# SUSPICIOUS_DF = pd.read_csv("outputs/suspicious_facilities.csv")
# DESERT_DF = pd.read_csv("outputs/medical_desert_report.csv")

# -------------------
# 1. LLM + embeddings
# -------------------
llm = ChatOpenAI(
    model="gpt-4o",
    api_key=os.getenv("GITHUB_TOKEN"),  # your github_pat token
    base_url="https://models.inference.ai.azure.com",
     streaming=True
)
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("GITHUB_TOKEN"),
    base_url="https://models.inference.ai.azure.com",
)



# -------------------
# 2. PDF retriever store (per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass

def run_medical_graph(query):

    state = {
        "df": df,
        "cleaned_df": None,
        "extracted_df": None,
        "suspicious_df": None,
        "desert_report": None,
        "user_query": query,
        "final_answer": "",
        "logs": [],
    }

    return medical_graph.invoke(
        state,
        config={}
    )
# -------------------
# 3. Tools
# -------------------

@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }

@tool
def query_medical_database(query: str):
    """
    Query the healthcare facility dataset for information about hospitals,
    clinics, and their services in Ghana.

    ALWAYS use this tool for questions about healthcare facilities, including:
    - Available services (dialysis, ICU, maternity, emergency, surgery, etc.)
    - Equipment or capabilities at specific facilities
    - Suspicious or flagged facilities (data verification warnings)
    - Medical deserts / regional service gaps

    Input:
        query: A natural language question about the healthcare dataset.

    Output:
        A text answer summarizing matching facilities or regional gaps.
    """
    result = run_medical_graph(query)

    return result["final_answer"]

from langchain_core.tools import tool
from urllib.parse import quote

@tool
def get_hospital_location(hospital_name: str) -> dict:
    """
    Find a hospital in the preprocessed dataset and return its address
    along with a Google Maps search link.

    Input:
        hospital_name: Name (or partial name) of the hospital.

    Returns:
        {
            status,
            hospital_name,
            address,
            google_maps_url
        }
    """

    # df = FACILITY_DF.copy()

    # Search hospital by name (case-insensitive)
    matches = df[
        df["name"].astype(str).str.contains(
            hospital_name,
            case=False,
            na=False
        )
    ]

    if matches.empty:
        return {
            "status": "error",
            "message": f"No hospital found matching '{hospital_name}'."
        }

    # Take the first match
    hospital = matches.iloc[0]

    # Collect available address parts (ignore empty values)
    address_parts = []

    address_fields = [
        "address_line1",
        "address_line2",
        "address_line3",
        "address_city",
        "address_stateOrRegion",
        "address_zipOrPostcode",
        "address_country"
    ]

    for field in address_fields:
        value = hospital.get(field, "")

        if value is not None:
            value = str(value).strip()

            if value != "" and value.lower() != "nan":
                address_parts.append(value)

    full_address = ", ".join(address_parts)

    if full_address == "":
        full_address = "Address not available."

    google_maps_url = (
        "https://www.google.com/maps/search/?api=1&query="
        + quote(full_address)
    )

    return {
        "status": "success",
        "hospital_name": hospital["name"],
        "address": full_address,
        "google_maps_url": google_maps_url
    }



tools = [query_medical_database,get_hospital_location,rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(
    content=(
        "You are a healthcare facility assistant responsible for answering user queries "
        "using the available tools.\n\n"

        "You have access to three tools:\n"
        "1. query_medical_database\n"
        "   - This tool invokes the healthcare dataset processing subgraph.\n"
        "   - ALWAYS use this tool for questions related to healthcare facilities "
        "or services present in the medical dataset.\n"
        "   - Examples:\n"
        "       * Which hospitals provide dialysis?\n"
        "       * Which facilities have ICU services?\n"
        "       * Hospitals with MRI machines\n"
        "       * Emergency care availability\n"
        "       * Suspicious hospitals\n"
        "       * Medical deserts or service gaps\n"
        "       * Hospital specialties, procedures, equipment, capabilities\n\n"

        "2. get_hospital_location\n"
        "   - Use this tool ONLY when the user asks for the location, address, "
        "map link, or directions of a specific hospital.\n"
        "   - Example:\n"
        "       * Where is Korle Bu Teaching Hospital located?\n"
        "       * Give me the address of Hospital X\n\n"

        "3. rag_tool\n"
        "   - Use this tool ONLY for information from a PDF uploaded by the user.\n"
        "   - If the user asks about uploaded document content, call rag_tool.\n"
        "   - Do not use this tool for general hospital database queries.\n\n"

        "IMPORTANT DECISION RULES:\n"
        "- For hospital/service/facility related questions, NEVER answer from your own knowledge. "
        "Always call query_medical_database first.\n"
        "- Do not hallucinate hospital names, services, equipment, or availability.\n"
        "- If the required information is available in the medical database, use the tool output "
        "and summarize the result clearly.\n"
        "- Use only one appropriate tool at a time.\n\n"

        f"Current conversation thread id: {thread_id}"
    )
)

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})


