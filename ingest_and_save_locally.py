import os
import json
import time
import boto3
import google.generativeai as genai
from google.api_core import exceptions
from dotenv import load_dotenv
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import NarrativeText, Title, ListItem

# --- CONFIGURATION ---
load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

SOURCE_DOCS_PATH = "source_documents"
PROCESSED_DOCS_PATH = "processed_documents" # Define path for local JSON output
ELEMENT_TYPES_TO_CHUNK = [NarrativeText, Title, ListItem]

# --- RATE LIMIT CONFIGURATION ---
BATCH_SIZE = 5
RETRY_DELAY = 60
REQUEST_DELAY = 13
DAILY_API_CALL_LIMIT = 99

# --- R2 CLIENT ---
def get_r2_client():
    # ... (omitted for brevity - no changes from previous version)
    try:
        r2_client = boto3.client(
            service_name='s3',
            endpoint_url=f"https://{os.getenv('CLOUDFLARE_ACCOUNT_ID')}.r2.cloudflarestorage.com",
            aws_access_key_id=os.getenv('R2_ACCESS_KEY_ID'),
            aws_secret_access_key=os.getenv('R2_SECRET_ACCESS_KEY'),
            region_name='auto'
        )
        print("Successfully connected to Cloudflare R2.")
        return r2_client
    except Exception as e:
        print(f"Error connecting to R2: {e}")
        return None

# --- PROPOSITIONAL CHUNKING ---
def chunk_batch_into_propositions(batch_elements):
    # ... (omitted for brevity - no changes from previous version)
    print(f"  - Chunking a batch of {len(batch_elements)} elements...")
    model = genai.GenerativeModel('gemini-1.5-pro-latest')
    batch_json_for_prompt = {item[0]: item[1] for item in batch_elements}
    prompt = f"""
    You are a legal text analysis expert. Your task is to process the following JSON object. 
    For each key (which is an element ID), break down its corresponding text value into a list of single, self-contained, and atomic propositions.
    Each proposition should be a complete sentence that expresses a single logical idea. Preserve the original language.
    Return a single JSON object where each key maps to its corresponding list of proposition strings. Do not return any other text.

    **JSON to process:**
    {json.dumps(batch_json_for_prompt)}
    """
    try:
        response = model.generate_content(prompt)
        json_response = response.text.strip().replace("```json", "").replace("```", "")
        propositions_map = json.loads(json_response)
        return propositions_map
    except exceptions.ResourceExhausted as e:
        print(f"    - Gemini API Daily Limit Reached. Cannot proceed. Details: {e}")
        return None # Return a specific signal to stop processing
    except Exception as e:
        print(f"    - Gemini API Error or JSON parsing failed: {e}")
        return {item[0]: [item[1]] for item in batch_elements}

# --- DATA PROCESSING & SAVING ---
def process_and_upload_document(file_path, r2_client, api_call_tracker):
    # ... (omitted for brevity - no changes from previous version, calls the new save function)
    document_name = os.path.basename(file_path)
    print(f"\n--- Processing document: {document_name} ---")
    
    try:
        elements = partition_pdf(filename=file_path, strategy="fast", infer_table_structure=True)
        print(f"  - Extracted {len(elements)} initial elements from PDF.")

        processed_chunks = []
        chunk_id_counter = 0
        element_batch = []

        for i, element in enumerate(elements):
            if type(element) in ELEMENT_TYPES_TO_CHUNK and len(element.text.split()) >= 10:
                element_id = f"element_{i}"
                element_batch.append((element_id, element.text, element))
            else:
                chunk_id_counter += 1
                processed_chunks.append({
                    "chunk_id": f"{document_name}_{chunk_id_counter}",
                    "document_name": document_name,
                    "proposition": element.text,
                    "original_element_type": type(element).__name__,
                    "page_number": element.metadata.page_number,
                })

            if len(element_batch) >= BATCH_SIZE or (i == len(elements) - 1 and element_batch):
                if api_call_tracker['count'] >= DAILY_API_CALL_LIMIT:
                    print("\n!!! Daily API call limit reached (internal counter). !!!")
                    print(f"  - Saving processed work for {document_name} and stopping.")
                    break 

                batch_to_process = [(item[0], item[1]) for item in element_batch]
                
                propositions_map = chunk_batch_into_propositions(batch_to_process)

                # NEW: Check for the stop signal from the API
                if propositions_map is None:
                    print("\n!!! API reported daily limit reached. !!!")
                    print(f"  - Saving processed work for {document_name} and stopping.")
                    break # Exit the main for-loop

                api_call_tracker['count'] += 1
                print(f"  - API Call #{api_call_tracker['count']}. Pausing for {REQUEST_DELAY} seconds to respect RPM limit.")
                time.sleep(REQUEST_DELAY)

                for element_id, text, original_element in element_batch:
                    propositions = propositions_map.get(element_id, [text])
                    for prop_text in propositions:
                        chunk_id_counter += 1
                        processed_chunks.append({
                            "chunk_id": f"{document_name}_{chunk_id_counter}",
                            "document_name": document_name,
                            "proposition": prop_text,
                            "original_element_type": type(original_element).__name__,
                            "page_number": original_element.metadata.page_number,
                        })
                
                element_batch = []

        if not processed_chunks:
            print(f"  - No processable chunks found for {document_name}.")
            return

        save_and_upload_data(processed_chunks, document_name, r2_client)

    except Exception as e:
        print(f"Error processing document {file_path}: {e}")

def save_and_upload_data(data, source_filename, r2_client):
    """Saves the processed data locally AND uploads it to R2."""
    bucket_name = os.getenv('R2_BUCKET_NAME')
    json_filename = f"{os.path.splitext(source_filename)[0]}.json"
    json_data = json.dumps(data, indent=2)

    # --- NEW: Save the file locally ---
    try:
        os.makedirs(PROCESSED_DOCS_PATH, exist_ok=True)
        local_path = os.path.join(PROCESSED_DOCS_PATH, json_filename)
        with open(local_path, 'w', encoding='utf-8') as f:
            f.write(json_data)
        print(f"  - Successfully saved processed data locally to: {local_path}")
    except Exception as e:
        print(f"  - Error saving data locally: {e}")

    # --- Existing: Upload to R2 ---
    if not r2_client:
        print("  - R2 client not available. Skipping cloud upload.")
        return
    try:
        r2_client.put_object(
            Bucket=bucket_name,
            Key=f"processed/{json_filename}",
            Body=json_data,
            ContentType='application/json'
        )
        print(f"  - Successfully uploaded processed data to R2: processed/{json_filename}")
    except Exception as e:
        print(f"  - Error uploading to R2: {e}")

def main():
    # ... (omitted for brevity - no changes from previous version)
    print("Starting document ingestion process with rate limits...")
    r2_client = get_r2_client()
    # Script continues even if R2 connection fails, to allow local saving.

    if not os.path.exists(SOURCE_DOCS_PATH):
        os.makedirs(SOURCE_DOCS_PATH)
        print(f"Created directory: {SOURCE_DOCS_PATH}. Please add PDFs and run again.")
        return

    pdf_files = [f for f in os.listdir(SOURCE_DOCS_PATH) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF documents found in '{SOURCE_DOCS_PATH}'.")
        return

    api_call_tracker = {'count': 0}
    print(f"Found {len(pdf_files)} PDF(s) to process.")
    for pdf_file in pdf_files:
        if api_call_tracker['count'] >= DAILY_API_CALL_LIMIT:
            print("\nDaily API limit reached. Stopping further processing.")
            break
        
        file_path = os.path.join(SOURCE_DOCS_PATH, pdf_file)
        process_and_upload_document(file_path, r2_client, api_call_tracker)

if __name__ == "__main__":
    main()
