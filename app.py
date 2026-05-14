from flask import Flask, render_template, jsonify, request, Response
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import system_prompt
import os


app = Flask(__name__)

load_dotenv()

# Load required API keys
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')

if not PINECONE_API_KEY or not GOOGLE_API_KEY:
    raise RuntimeError("Missing API keys in .env")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

print("Starting app...")
embeddings = download_hugging_face_embeddings()
print("Embeddings loaded.")
index_name = "medical-chatbot" 
print(f"Connecting to Pinecone index: {index_name}")
docsearch = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embeddings)
print("Connected to Pinecone.")
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k":3})
print("Retriever set up.")
chatModel = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3)
print("Chat Model set up.")
prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# --- Mock Data for Store ---
products = [
    {"id": 1, "name": "Vitamin C Zita", "price": "$12.00", "img": "https://images.unsplash.com/photo-1550573105-ffcc0ef6e36d?auto=format&fit=crop&q=80&w=400", "cat": "Wellness"},
    {"id": 2, "name": "Immune Boost", "price": "$15.50", "img": "https://images.unsplash.com/photo-1584308666744-24d5c474f2ae?auto=format&fit=crop&q=80&w=400", "cat": "Immunity"},
    {"id": 3, "name": "Sleep Well Tea", "price": "$8.99", "img": "https://images.unsplash.com/photo-1544787210-282aa56238b1?auto=format&fit=crop&q=80&w=400", "cat": "Sleep"},
    {"id": 4, "name": "Pain Relief Gel", "price": "$10.00", "img": "https://images.unsplash.com/photo-1626285861696-9f0bf5a49c6d?auto=format&fit=crop&q=80&w=400", "cat": "Relief"},
]

categories = ["Wellness", "Immunity", "Sleep", "Relief", "First Aid"]

# --- Routes ---

@app.route("/")
def index():
    return render_template('index.html', categories=categories, trending=products[:2])

@app.route("/store")
def store():
    return render_template('store.html', products=products, categories=categories)

@app.route("/chat")
def chat_page():
    return render_template('chat.html')

@app.route("/login")
def login():
    return render_template('login.html')

@app.route("/get", methods=["GET", "POST"])
def get_bot_response():
    try:
        msg = request.values.get("msg")
        if not msg:
            return "Please provide a valid message."
        
        print(f"User Message: {msg}")

        # Return a streaming response
        def generate():
            for chunk in rag_chain.stream({"input": msg}):
                if "answer" in chunk:
                    yield chunk["answer"]
        
        return Response(generate(), mimetype='text/plain')
    except Exception as e:
        print(f"Error in chatbot: {e}")
        return f"An error occurred: {str(e)}"

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)
