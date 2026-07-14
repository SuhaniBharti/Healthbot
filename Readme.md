🏥 HealthBot: An Agentic AI Healthcare Facility Assistant using LangGraph
📌 Overview

HealthBot is an Agentic AI-powered healthcare assistant built using LangGraph,OpenAI GPT-4o. It helps patients discover suitable healthcare facilities in Ghana based on their medical needs while also providing intelligent document-based question answering through Retrieval-Augmented Generation (RAG).

Unlike traditional chatbots, HealthBot follows a multi-agent workflow where different nodes are responsible for specific tasks such as dataset processing, feature extraction, verification, routing, facility recommendation, and tool execution.


🛠 Technologies Used
Python
LangGraph
OpenAI GPT-4o
GitHub Models API
FAISS Vector Store
Streamlit
SQLite Checkpointer
RAG

⚙️Available Tools
Healthcare Facility Database Tool
Hospital Location Tool
PDF Retrieval Tool


▶️ Installation
git clone <repository_url>

cd HealthBot

pip install -r requirements.txt

Create a .env (or config.env) file:

GITHUB_TOKEN=your_github_models_token
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT='https://api.smith.langchain.com'
LANGSMITH_API_KEY='langsmith_api
LANGSMITH_PROJECT=project_name

Run the application:

streamlit run Healthbot_frontend.py