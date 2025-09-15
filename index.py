import os
import json
import chromadb
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
PROCESSED_DOCS_PATH = "processed_documents"
LOCAL_DB_PATH = "local_vector_db"
LOCAL_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
COLLECTION_NAME = "litigation_rag"
BATCH_SIZE = 100

def get_or_create_chroma_collection(client):
    """Gets or creates the ChromaDB collection."""
    try:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"} # Specifies the distance metric
        )
        print(f"Successfully connected to local ChromaDB collection '{COLLECTION_NAME}'.")
        return collection
    except Exception as e:
        print(f"Error connecting to ChromaDB: {e}")
        return None

def embed_and_index_documents(embedding_model, chroma_collection):
    """Reads processed JSON files and indexes them into ChromaDB."""
    if not os.path.exists(PROCESSED_DOCS_PATH):
        print(f"Error: The directory '{PROCESSED_DOCS_PATH}' was not found.")
        print("Please run the 'ingest_and_save_locally.py' script first.")
        return

    json_files = [f for f in os.listdir(PROCESSED_DOCS_PATH) if f.endswith('.json')]
    if not json_files:
        print(f"No processed .json files found in '{PROCESSED_DOCS_PATH}'.")
        return

    print(f"Found {len(json_files)} processed documents to index.")

    for file_name in json_files:
        print(f"\n--- Processing: {file_name} ---")
        file_path = os.path.join(PROCESSED_DOCS_PATH, file_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"  - Error reading or parsing {file_name}: {e}")
            continue
        
        if not chunks:
            print(f"  - No content to index in {file_name}.")
            continue

        # Process in batches
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            print(f"  - Creating embeddings for batch {i//BATCH_SIZE + 1}...")

            ids = [chunk['chunk_id'] for chunk in batch]
            texts_to_embed = [chunk['proposition'] for chunk in batch]
            metadatas = [
                {
                    "document_name": chunk['document_name'],
                    "page_number": chunk.get('page_number', 'N/A'),
                    "original_element_type": chunk.get('original_element_type', 'N/A')
                } for chunk in batch
            ]

            try:
                embeddings = embedding_model.encode(texts_to_embed, show_progress_bar=False).tolist()
                
                # THE FIX IS HERE: We now explicitly pass the text to the 'documents' parameter.
                chroma_collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts_to_embed,
                    metadatas=metadatas
                )
                print(f"    - Successfully added {len(ids)} vectors to ChromaDB.")
            except Exception as e:
                print(f"    - Error embedding or adding batch to ChromaDB: {e}")

def main():
    """Main function to run the indexing process."""
    print("Starting local vector indexing process...")
    
    # 1. Load local embedding model
    print(f"Loading local embedding model: {LOCAL_EMBEDDING_MODEL}...")
    try:
        model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
        print("Successfully loaded model.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Connect to ChromaDB
    client = chromadb.PersistentClient(path=LOCAL_DB_PATH)
    collection = get_or_create_chroma_collection(client)
    
    if collection is None:
        return
        
    initial_count = collection.count()
    print(f"Initial collection count: {initial_count}")

    # 3. Embed and index
    embed_and_index_documents(model, collection)

    print("\n--- Indexing Complete ---")
    final_count = collection.count()
    print(f"Final collection count: {final_count}")
    print(f"Vector database is ready in the '{LOCAL_DB_PATH}' directory.")

if __name__ == "__main__":
    main()
