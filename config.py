import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

ML_CONFIDENCE_THRESHOLD = 0.75

CLASSES = ["Security Alert", "Resource Usage", "Workflow Error"]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

ML_MODEL_PATH = os.path.join(MODEL_DIR, "lr_model.joblib")
