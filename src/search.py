import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

# This loads environment variables from the .env file.
load_dotenv()

# This class handles the RAG search part:
# it retrieves relevant chunks and then asks the LLM to summarize them.
class RAGSearch:
    # This runs when the class object is created.
    # It loads the vector store and initializes the Groq LLM.
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "gemma2-9b-it"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        # Check whether the FAISS index already exists.
        # If not, build it from the documents.
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        # Groq API key for the LLM.
        # Replace this with os.getenv("GROQ_API_KEY") if you want to load it from .env.
        groq_api_key = ""

        # Create the Groq chat model.
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    # This function takes a user query,
    # finds the most relevant documents, and summarizes them using the LLM.
    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)

        # Extract the text from the retrieved results.
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)

        # If nothing relevant was found, return a simple message.
        if not context:
            return "No relevant documents found."

        # Build the prompt for the LLM.
        prompt = f"""Summarize the following context for the query: '{query}'

Context:
{context}

Summary:"""

        # Send the prompt to Groq LLM and get the response.
        response = self.llm.invoke([prompt])
        return response.content


# This block runs only when the file is executed directly.
# It creates the RAGSearch object, runs a sample query, and prints the summary.
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is attention mechanism?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)