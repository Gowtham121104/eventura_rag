import os
from dotenv import load_dotenv

# -------------------------------------------------
# Load Environment Variables
# -------------------------------------------------
# This loads variables from .env file into the app
load_dotenv()

# -------------------------------------------------
# Base Project Paths
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTORSTORE_DIR, exist_ok=True)

# -------------------------------------------------
# API Keys (Optional / Future Use)
# -------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# -------------------------------------------------
# Embedding & Model Configuration
# -------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "all-MiniLM-L6-v2"
)

# -------------------------------------------------
# Vector Store Configuration
# -------------------------------------------------
FAISS_INDEX_PATH = os.path.join(VECTORSTORE_DIR, "eventura.index")
FAISS_METADATA_PATH = os.path.join(VECTORSTORE_DIR, "metadata.pkl")

# -------------------------------------------------
# Database Configuration (MySQL - Future Sync)
# -------------------------------------------------
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_DB = os.getenv("MYSQL_DB", "eventura")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")

# -------------------------------------------------
# App-Level Settings
# -------------------------------------------------
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# -------------------------------------------------
# Debug Print (Safe)
# -------------------------------------------------
if __name__ == "__main__":
    print("Configuration loaded successfully")
    print(f"Base Dir: {BASE_DIR}")
    print(f"Data Dir: {DATA_DIR}")
    print(f"Vectorstore Dir: {VECTORSTORE_DIR}")
