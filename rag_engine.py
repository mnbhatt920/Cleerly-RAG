import os
import sys
from click import Tuple
import streamlit as st 
import time
from typing import List, Optional 
from dotenv import load_dotenv
from llama_index.core import (VectorStoreIndex, 
 StorageContext, 
Document)
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.text_splitter import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.settings import Settings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.downloader import download_full_corpus
from utils.pdf_processing import  call_docling_api, chunk_with_llm, flatten_chunks_to_nodes, normalize_text
import logging
from transformers import AutoTokenizer
import glob
from pathlib import Path
from utils.llm_prompts import returnSemanticChunkingPrompt, getQuestionAnsweringPrompt
import redis
from utils.redis_client import cache_set_embedding, cache_get_embedding
from utils.redis_embedding import embed_texts_with_cache, get_cached_embedding
import json
"""
# Ensure the Redis client is set up correctly
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
redis_client.set('test_key', 'test_value')
if redis_client.get('test_key') is not None:
    print(redis_client.get('test_key').decode('utf-8'))  # Should print 'test_value'
 """
    
# Configure logging once at the top of your script
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

download_full_corpus()

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_PROJECT_KEY = os.getenv("OPENAI_PROJECT_KEY")
#print(f"OPEN AI Key loaded {OPENAI_API_KEY}")
#print(f"OPEN AI KEY LENGTH:{len(OPENAI_API_KEY)}")
SMOLDOCLING_ENDPOINT=os.getenv("SMOLDOCLING_ENDPOINT")
HF_ACCESS_TOKEN = os.getenv("HF_ACCESS_TOKEN")
SEMANTIC_CHUNKING_MODEL = os.getenv("SEMANTIC_CHUNKING_MODEL")  # Default to gpt-4o-mini if not set

STORAGE_DIR = "storage"
DATA_DIR = "data/full_corpus"
TEST_DIR = "data/test"
CHROMA_DIR = "chroma_store"
SEMANTIC_CHUNKING_MODEL = os.getenv("SEMANTIC_CHUNKING_MODEL")  # Default to gpt-4o-mini if not set

headers = {
            "openai_api_key" : os.getenv("OPENAI_API_KEY")
        }




#model = AutoModelForSeq2SeqLM.from_pretrained(doclingModel)



# Step 1: Create settings for embedded local chroma store
def get_chroma_vector_store():
    #chroma_settings = chromadb.Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_DIR)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection("cleerly_research")
    return ChromaVectorStore(chroma_client=client, chroma_collection=collection)

# Step 2: Build a ServiceContext to generate summaries and manage chunking
"""
service_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model=OpenAIEmbedding(),
    node_parser=node_parser
)
"""

#splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
#Settings.node_parser = splitter
embed_model = OpenAIEmbedding(
    model="text-embedding-ada-002",
    headers=headers
)
Settings.embed_model = embed_model
node_parser = SimpleNodeParser.from_defaults(chunk_size=512, chunk_overlap=40)
Settings.node_parser = node_parser

# Load files from disk or upload with metadata tagging


def get_all_file_paths(directory: str, extensions: Optional[List[str]] = None) -> List[str]:
    """
    Recursively get all file paths from a directory and its subdirectories.
    Optionally filter by file extension.
    """
    first_dir_part = Path(directory).parts[0]  # Get the first part of the directory path
    full_dir_path = Path(directory).resolve() # Ensure the directory is absolute - get the full path
    #base_dir = Path(directory) #Get the base directory without resolving to absolute path - for each full path get the base path
    #all_files = [str(Path(first_dir_part) / path.relative_to(first_dir_part)) for path in full_dir_path.rglob("*") if path.is_file()]
    base_path = Path(directory)
    file_paths = [str(p) for p in base_path.rglob("*") if p.is_file()]
    return file_paths

document_counter = 0

# Process documents to chunks with metadata
def process_docs_to_nodes(files: Optional[str] = None, metadata_entries: Optional[List] = None):
    extended_file_paths = []
    default_metadata = {}
    all_nodes_from_doc_chunks = []
    if files: #If files are uploaded to Streamlit UI
        document_counter = 0
        extended_file_paths = get_all_file_paths(files, extensions=[".pdf"])#, ".txt", ".md", ".docx"])
        for i, file_path in enumerate(extended_file_paths):
            document_counter += 1
            ext = os.path.splitext(file_path)[1].lower()
            #file_path = str(Path(file_path).resolve())  # Ensure absolute path
            if ext == ".pdf":
                tagged_json = call_docling_api(file_path)
                
                tagged_pdf_text = json.loads(tagged_json)["Tagged_Text"]
                doc_table = json.loads(tagged_json)["Tables"]
                doc_figures = json.loads(tagged_json)["Figures"]
                print(tagged_pdf_text[:1000])
                sem_text_chunks = chunk_with_llm(tagged_pdf_text, returnSemanticChunkingPrompt(), SEMANTIC_CHUNKING_MODEL)
                default_metadata = {
                    "file_name": os.path.basename(file_path),
                    "first_author": sem_text_chunks[0].get("first_author", "unknown") if sem_text_chunks else "unknown",
                    "year_published": sem_text_chunks[0].get("year_published", "unknown") if sem_text_chunks else "unknown",
                    "doi": sem_text_chunks[0].get("doi", "unknown") if sem_text_chunks else "unknown",
                }
                sem_text_chunks = convert_chunks_to_text_nodes(sem_text_chunks)
                table_nodes = flatten_chunks_to_nodes("table",doc_table, default_metadata)
                figure_nodes = flatten_chunks_to_nodes("figure", doc_figures, default_metadata)
                all_nodes_from_doc_chunks.append((sem_text_chunks, table_nodes, figure_nodes))
                """
                #smoldocling_api_parse(file_path)#(content)#tag_document_text(content)
                #return sem_text_chunks, table_chunks, figure_chunks

            else: # Handle other file types like .txt, .md, .docx
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                    doc = Document(text=text)
                    documents.append(doc)
                    doc.metadata.update({
                  
                    "file_name": os.path.basename(file_path),
                    "first_author": "unknown",
                    "year_published": "unknown",
                    "modality": "unknown"
                })
               """ 
    else:
        # Fallback for loading from /data
        for file_path in glob.glob(os.path.join(DATA_DIR, "**", "*.pdf"), recursive=True):
            tagged_json = call_docling_api(file_path)
            
            tagged_pdf_text = json.loads(tagged_json)["Tagged_Text"]
            doc_table = json.loads(tagged_json)["Tables"]
            doc_figures = json.loads(tagged_json)["Figures"]
            print(tagged_pdf_text[:1000])
            sem_text_chunks = chunk_with_llm(tagged_pdf_text, returnSemanticChunkingPrompt())
            default_metadata = {
                "file_name": os.path.basename(file_path),
                "title": sem_text_chunks[0].get("title", "unknown") if sem_text_chunks else "unknown",
                "journal": sem_text_chunks[0].get("journal", "unknown") if sem_text_chunks else "unknown",
                "first_author": sem_text_chunks[0].get("first_author", "unknown") if sem_text_chunks else "unknown",
                "year_published": sem_text_chunks[0].get("year_published", "unknown") if sem_text_chunks else "unknown",
                "doi": sem_text_chunks[0].get("doi", "unknown") if sem_text_chunks else "unknown",
            }
            sem_text_nodes = convert_chunks_to_text_nodes(sem_text_chunks)
            table_nodes = flatten_chunks_to_nodes("table",doc_table, default_metadata)
            figure_nodes = flatten_chunks_to_nodes("figure", doc_figures, default_metadata)
            #combined_chunks_for_doc.extend(sem_text_chunks.copy()).extend(table_chunks).extend(figure_chunks)
            all_nodes_from_doc_chunks.append((sem_text_nodes, table_nodes, figure_nodes))
            

            

    return all_nodes_from_doc_chunks



# Step 4: Build or load index with optional rebuild
def extract_texts_from_nodes(nodes):
    texts = []
    for idx, node in enumerate(nodes):
        try:
            if node.text and node.text.strip():
                texts.append(node.text.strip())
            else:
                logger.warning(f"Skipped node {idx}: text is empty or whitespace.")
        except Exception as e:
            logger.error(f"Error processing node {idx}: {e}")
    return texts

def update_metadata_from_chunks(chunks):
    chunk_list =[]
    for chunk in chunks:
        chunk.metadata.update({
            "file_name": chunk.get("title", "unknown"),
            "journal": chunk.get("journal", "unknown"),
            "doi": chunk.get("doi", "unknown"),
            "chunk_number": chunk.get("chunk_number", 0),
            "total_chunks_in_doc": chunk.get("total_chunks_in_doc", 0),
            "first_author": chunk.get("first author", "unknown"),
            "section": chunk.get("section", "unknown"),
            "section_type": chunk.get("section_type", "unknown"),
            "subsection": chunk.get("subsection", "unknown"),
            "date_published": chunk.get("date", "unknown"),
            "keywords": chunk.get("keywords", []),
            "salient_points": chunk.get("salient_points", []),
            "modality": chunk.get("modality", "unknown")
        })
    return chunk_list

def build_or_load_index(file_directory: str = DATA_DIR, force_rebuild=False, metadata_entries=None):
    vector_store = get_chroma_vector_store()
    index_path = os.path.join(CHROMA_DIR, "index")
    #chroma_settings = Settings(chroma_db_impl="duckdb+parquet", persist_dir=CHROMA_DIR)
    #vector_store = ChromaVectorStore(settings=chroma_settings)
    if not force_rebuild and os.path.exists(index_path):
        return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model, llm=OpenAI(model=embed_model, max_tokens=4096), node_parser=node_parser)
    else:
        all_nodes_from_docs = process_docs_to_nodes(file_directory, metadata_entries)
        print(f"Total documents to process: {len(all_nodes_from_docs)}")
        print(f"Total tables chunked: {len([chunk[1] for chunk in all_nodes_from_docs])}")
        print(f"Total figures chunked: {len([chunk[2] for chunk in all_nodes_from_docs])}")
        #chunk and embed documents
         # --- Start timer ---
        start_time = time.time()
        print(f"Let's see the key length now:{len(OPENAI_API_KEY)}")
        st.info("✨ Building a new Chroma index from documents... Please wait.")
         # --- Create a progress bar ---
        progress_bar = st.progress(0)
                
        #chunks_within_doc = chunk_with_llm(returnSemanticChunkingPrompt(), llm).format(text=documents[0].text) if documents else None
        #print(f"Total documents to semantically chunk: {len(total_docs)}")
        
        embedded_nodes = []

    for idx, doc in enumerate(all_nodes_from_docs):
        # --- Update spinner with filename ---
        with st.spinner(f"🔄 Now embedding document {idx + 1} of {all_nodes_from_docs}: {doc[0].metadata.get('file_name', 'Unknown Document')}"):
            # Split this document into nodes
            """
            text_chunk, table_chunks, figure_chunks = doc    
            chunk_doc = Document(text=text_chunk["text"], metadata=text_chunk["metadata"])
            nodes = node_parser.get_nodes_from_documents([chunk_doc])
            total_chunks = 0
            total_chunks += len(nodes) 
            for table_chunk in table_chunks:
                for table in table_chunk.items():
                    table_idx = table["id"]
                    table_values = table["values"]
                    table_caption = table["caption"]
                    table_metadata = table["metadata"]
                    table_text = f"Table {table_idx}: {table_values} - {table_caption}"
                    table_doc = Document(text=table_text, metadata=table_metadata)
                    nodes.extend(node_parser.get_nodes_from_documents([table_doc]))
                    total_chunks += len(nodes)
                for fig in figure_chunks:
                    fig_idx = fig["id"]
                    fig_values = fig["values"]
                    fig_caption = fig["caption"]
                    fig_metadata = fig["metadata"]
                    fig_text = f"Figure {fig_idx}: {fig_values} - {fig_caption}"
                    fig_doc = Document(text=fig_text, metadata=fig_metadata)
                    nodes.extend(node_parser.get_nodes_from_documents([fig_doc]))
                    total_chunks += len(nodes)
                    
                # Create a Document for the table chunk
                    
            """   
            # --- Batch embed nodes ---
            batch_size = 5  # How many nodes to embed per API call
            embeddings_per_doc = []

            for batch_start in range(0, len(all_nodes_from_docs), batch_size):
                batch_nodes = all_nodes_from_docs[batch_start:batch_start + batch_size]
                texts_from_nodes = extract_texts_from_nodes(batch_nodes)#[node.text.strip() for node in batch_nodes if isinstance(node.text, str) and node.text and node.text.strip()]
                if not texts_from_nodes:
                    st.error("No valid documents found in the directory. Please upload or check files.")
                    raise ValueError("Input text list is empty or invalid")
                normalized_texts = normalize_text(texts_from_nodes)
              
                # Check if embeddings are already cached  
                #cache_embeddings = check_cache_key(normalized_texts)  
                returned_embeddings = embed_texts_with_cache(normalized_texts)
                if returned_embeddings:
                    embeddings_per_doc.extend(returned_embeddings) 
            
                for node, embedding in zip(batch_nodes, embeddings_per_doc):
                    node.embedding = embedding
                    embedded_nodes.append(node)

        # Update progress bar
        progress_bar.progress((idx + 1) / len(all_nodes_from_docs))
        
    index = VectorStoreIndex.from_documents(embedded_nodes,vector_store=vector_store, embed_model=embed_model, llm=embed_model, node_parser=node_parser)
    index.storage_context.persist(persist_dir=CHROMA_DIR)
        # --- End timer ---
    end_time = time.time()
    duration_seconds = end_time - start_time
    progress_bar.empty()  # Clear progress bar
    st.success("🎉 Index build complete!")
    st.success(f"🎉 Index build complete in {duration_seconds:.1f} seconds!")
    st.info(f"📚 Processed {document_counter} documents, created {len(all_nodes_from_docs)} chunks (nodes).")
    
    return index
def convert_chunks_to_text_nodes(chunk_type : str,chunk_dict : List[dict]) -> List[TextNode]:   
    """
    Convert a list of chunk dictionaries to TextNode objects.
    """
    if chunk_type == "text":
        text_nodes = []
        for chunk in chunk_dict:
            text_node = TextNode(
                text=chunk.get("text", ""),
                
                
                metadata={
                    "chunk_number": chunk.get("chunk_number", -1),
                    "total_chunks_in_doc": chunk.get("total_chunks_in_doc", 0),
                    "title": chunk.get("title", "Unknown Title"),
                    "file_name": chunk.get("file_name", "Unknown File"),
                    "journal": chunk.get("journal", "Unknown Journal"),
                    "first_author": chunk.get("first_author", "Unknown Author"),
                    "year_published": chunk.get("year_published", "Unknown Year"),
                    "doi": chunk.get("doi", "Unknown DOI"),
                    "chunk_type": chunk_type,
                    "section": chunk.get("section", "Unknown Section"),
                    "section_type": chunk.get("section_type", "Unknown Section Type"),
                    "subsection": chunk.get("subsection", "Unknown Subsection"),
                    "keywords": chunk.get("keywords", []),
                    "salient_points": chunk.get("salient_points", []),
                    
                })
            text_nodes.append(text_node)
       
    return text_nodes
# Step 5: Metadata-filtered querying

def get_response(query, index, filters=None):
    query_engine = index.as_query_engine(
        filters=filters, response_mode="compact", text_qa_template=getQuestionAnsweringPrompt()
    )
    response = query_engine.query(query)
    return {
        "answer": str(response),
        "source_nodes": response.source_nodes
    }
        
                                   
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    #documents = SimpleDirectoryReader(input_dir=DATA_DIR, recursive=True).load_data()
    
    nodes = splitter.get_nodes_from_documents(documents)
    
    #service_context = ServiceContext.from_defaults(llm=llm)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    index.storage_context.persist(persist_dir=CHROMA_DIR)
    return index

#index = build_index()
def build_index_with_cache():
    return build_or_load_index()

#index = build_or_load_index()
#chat_engine = index.as_chat_engine(chat_mode="condense_question", verbose=True)
"""
def get_response(query: str) -> str:
    response = chat_engine.chat(query)
    
    sources = []
    for node in response.source_nodes:
        meta = node.metadata
        sources.append({
            "filename": meta.get("filename", None),
            "page_number": meta.get("page_number")
        })
    return {
        "response": response.response,
        "sources": sources
            }
"""