import fitz
import re
from typing import Generator, List, Optional 
from docling.document_converter import DocumentConverter
import requests 
from tenacity import retry, stop_after_attempt, wait_fixed
from pathlib import Path
import os
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.llms import ChatMessage
from llama_index.core.settings import Settings
from llama_index.core import ChatPromptTemplate
from llama_index.core.schema import TextNode
import json
import re
import unicodedata

load_dotenv()
HF_ACCESS_TOKEN = os.getenv("HF_ACCESS_TOKEN")

def parse_pdf(file) -> str:
    """Extracts text from an uploaded PDF file."""
    all_pages = []
    doc = fitz.open(file)
    for page in doc:
        text = page.get_text()
        if text:
            all_pages.append(text)
    return "\n".join(all_pages)

def clean_pdf_text(text: str) -> str:
    # Remove multiple line breaks and fix broken sentences
    text = re.sub(r"\n{2,}", "\n\n", text)     # collapse >2 newlines
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # convert single newlines to space
    return text.strip()

def sanitize_text(text: str, max_chars: int = 5000) -> str:
    text = text.replace("\x00", "")             # remove null bytes
    text = re.sub(r"\s+", " ", text).strip()    # normalize whitespace
    return text[:max_chars]   
def normalize_text(text: str) -> str:
    """
    Normalize input text for semantic processing and embedding.
    
    Steps:
    - Lowercase
    - Unicode normalization (NFKC)
    - Remove accents/diacritics
    - Remove non-alphanumeric characters (except periods)
    - Collapse whitespace
    """
    # Normalize unicode characters (e.g., curly quotes → straight quotes)
    text = unicodedata.normalize("NFKC", text)

    # Remove diacritics (e.g., é → e)
    text = ''.join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != 'Mn'
    )

    # Lowercase
    #text = text.lower()

    # Replace all non-alphanumeric chars (except .) with space
    text = re.sub(r"[^a-z0-9.]+", " ", text)

    # Remove multiple spaces and strip
    text = re.sub(r"\s+", " ", text).strip()

    return text

def chunk_text_by_paragraph(text: str, max_chars: int = 5000) -> List[str]:
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If adding this paragraph would exceed the limit, save current chunk
        if len(current) + len(para) + 2 > max_chars:
            chunks.append(current.strip())
            current = para
        else:
            current += "\n\n" + para

    if current.strip():
        chunks.append(current.strip())

    return chunks

def clean_chunk_pipeline(pdf_path):
    parsed_text = parse_pdf(pdf_path)
    cleaned_text = clean_pdf_text(parsed_text)
    text_chunks = chunk_text_by_paragraph(cleaned_text)
    return text_chunks

def docling_doc_converter():
    return DocumentConverter()

@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def call_docling_api(pdf_path: str) -> str:
    url = "https://mnbhatt920-docling-documentconverter.hf.space/tag"
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF path does not exist: {pdf_path}")

    with open(str(pdf_path), "rb") as f:
        files = {"file": (pdf_path.name, f, "application/pdf")}
        headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {HF_ACCESS_TOKEN}"
            }

        response = requests.post(url, headers=headers, files=files, timeout=180)

        print(f"→ URL: {url}")
        print(f"→ Sent filename: {pdf_path.name}")
        print(f"→ Response Status Code: {response.status_code}")
        print(f"→ Response Text (first 300): {response.text[:300]}")

    if response.status_code != 200:
        raise ValueError(f"Docling API error: {response.status_code} - {response.text}")

    return response.content.decode("utf-8")

def safe_extract_chunks(response_text: str) -> List[dict]:
    """
    Extracts a list of dicts from an LLM response that may be partially formed JSON.
    Handles markdown, incomplete arrays, and partial string truncation.
    """
    # Remove markdown code blocks
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response_text.strip(), flags=re.IGNORECASE)

    # Try to truncate at the last closing brace
    last_valid_brace = cleaned.rfind("}")
    if last_valid_brace == -1:
        raise ValueError("No valid JSON object end found.")

    # Truncate and wrap if needed
    truncated = cleaned[:last_valid_brace + 1]
    if not truncated.strip().startswith("["):
        truncated = "[" + truncated
    if not truncated.strip().endswith("]"):
        truncated += "]"

    # Attempt to parse JSON
    try:
        parsed = json.loads(truncated)
        if isinstance(parsed, dict):
            return [parsed]
        if not isinstance(parsed, list):
            raise ValueError("Parsed response is not a list.")
        return parsed
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON: {e}\n--- Raw ---\n{response_text[:1000]}...")

def split_document(text: str, max_words: int = 1000, overlap: int = 100) -> Generator[str, None, None]:
    """
    Splits a document into overlapping word chunks suitable for LLM input.
    """
    words = text.split()
    i = 0
    while i < len(words):
        chunk = words[i:i + max_words]
        yield ' '.join(chunk)
        i += max_words - overlap

def extract_json_array(response_text: str) -> List[dict]:
    """
    Safely extract the first valid JSON array from a response string.
    """
     # Remove ```json or ``` wrapping if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response_text.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            raise ValueError("Expected a top-level JSON array.")
        return parsed
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to extract and parse JSON: {e}\nRaw: {response_text}")
    
def chunk_with_llm(text : str, prompt_template: str, modelName: str, max_words: int=1000, overlap: int=100) -> List[dict]:
    """
    Uses an LLM to chunk text based on a semantic prompt.
    """
    all_results = []
    chunk_count = 0
    failed_chunks = 0
    
    client = OpenAI(model=modelName, max_tokens=4096, temperature=0.3)#"gpt-4o-mini"
    Settings.llm = client

    
    for split in split_document(text, max_words=max_words, overlap=overlap):
        messages = [
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content=prompt_template.format(text=split))
        ]
        try:
            response = client.chat(
               
                messages=messages
            )
            content = response.message.content
            parsed = safe_extract_chunks(content)
            all_results.extend(parsed)
            chunk_count += 1
        except Exception as e:
            print(f"[Warning] Failed to process chunk #{chunk_count + 1}: {e}")
            failed_chunks += 1
            continue

    print(f"[Info] Processed {chunk_count} chunks successfully. {failed_chunks} failed.")
    return all_results
    
    
    response = client.chat(messages=messages) 
    response_text = response.message.content.strip()       

    try:
        json_match = extract_json_array(response_text)
        return json_match
    except Exception as e:
        raise ValueError(f"Failed to extract and parse JSON: {e}\nRaw: {response_text}")
    
def flatten_chunks_to_nodes(extracted_type : str, extracted_list, default_metadata) -> List[dict]:
    chunk_nodes = []
    for entry in extracted_list:
        text_node = TextNode(
            text=entry.get(f"{extracted_type.capitalize}_Caption", ""),
            metadata={
                "file_name": default_metadata.get("file_name", "Unknown File"),
                "title": default_metadata.get("title", "Unknown Title"),
                "journal": default_metadata.get("journal", "Unknown Journal"),
                "doi": default_metadata.get("doi", "Unknown DOI"),
                "first_author": default_metadata.get("first_author", "Unknown Author"),
                "year_published": default_metadata.get("year_published", "Unknown Year"),
                "type": extracted_type.capitalize(),
                "index": entry.get(f"{extracted_type.capitalize}_Index"),
                "id": entry.get(f"{extracted_type.capitalize}_ID"),
                "label": entry.get(f"{extracted_type.capitalize}_Label"),
                "metrics": entry.get(f"{extracted_type.capitalize}_Metrics", {}),
            })
        chunk_nodes.append(text_node)
            
    return chunk_nodes


