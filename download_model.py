# Create download_model.py
from sentence_transformers import SentenceTransformer

print("Downloading embedding model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("✅ Model downloaded and cached!")