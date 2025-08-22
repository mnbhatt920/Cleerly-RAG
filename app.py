import streamlit as st
from rag_engine import build_or_load_index, get_response, build_index_with_cache
from utils.metadata_extractor import extract_metadata
from pdf_processing import parse_pdf
import time
import os

# --- Initialize session state ---
def initialize_session_state():
    keys_defaults = {
        "chat_history": [],
        "uploaded_files": [],
        "metadata_entries": [],
        "force_rebuild": False,
        "index": None,
    }
    for key, default in keys_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default

    
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("🧠 Cleerly LLM Chatbot")
st.markdown("Streamline Research Findings to Support Cleerly AI-QCT")
#st.sidebar.button("Rebuild Index")

# --- Sidebar: Upload & Document Management ---
st.sidebar.title("📁 Document Management")

uploaded_files = st.sidebar.file_uploader(
    "Upload new research documents",
    type=["txt", "md", "pdf"],
    accept_multiple_files=True
)

# Define your DATA_DIR if not already
DATA_DIR = "./data"

# --- Main App UI ---
st.markdown("Ask a question based on your research documents.")

#user_prompt = st.chat_input("Enter a prompt to learn about CAD imaging!")


# --- Metadata Filter UI ---
st.sidebar.markdown("### 🔎 Optional Filters")
modality_filter = st.sidebar.selectbox("Filter by Modality", ["", "CCTA", "SPECT", "PET", "ICA", "Other"])

save_files = st.sidebar.checkbox("💾 Save uploaded files to local ./data folder")

force_rebuild = st.sidebar.checkbox("🔄 Force Rebuild Index with uploaded files")

commit_upload = st.sidebar.button("Commit Upload")
initialize_session_state()

metadata_entries = []
if uploaded_files:
    st.sidebar.markdown("### ✏️ Enter Metadata for Uploaded Files")
    for file in uploaded_files:
        with st.sidebar.expander(f"Metadata for {file.name}"):
            file_extension = os.path(file.name).splitext()[1].split()
            if file_extension == ".pdf":
                content = parse_pdf(file)
            else:
                content = file.read().decode("utf-8")
            preview_text = content[:1000]  # Take first 1000 characters
            
            # --- Try to auto-extract metadata using LLM and return JSON ---
            if st.button(f"✨ Auto-extract metadata ({file.name})"):
                with st.spinner("Extracting metadata..."):
                    extracted = extract_metadata(preview_text)
                    st.success("✅ Metadata extracted!")
                    st.session_state[f"extracted_{file.name}"] = eval(extracted)

             # --- Parse JSON into metadata fields ---
            llm_extracted_author = st.session_state.get(f"extracted_{file.name}", {}).get("first_author", "")
            llm_extracted_year = st.session_state.get(f"extracted_{file.name}", {}).get("year_published", "")
            llm_extracted_modality = st.session_state.get(f"extracted_{file.name}", {}).get("modality", "")

            first_author = st.text_input(f"First Author ({file.name}):", value=llm_extracted_author)
            year_published = st.text_input(f"Year Published ({file.name})", value=llm_extracted_year)
            modality = st.selectbox(
                f"Modality ({file.name})",
                ["", "CLEERLY (AI-QCT)","CCTA", "SPECT", "PET", "ICA", "Other"],
                index=["", "CLEERLY (AI-QCT)","CCTA", "SPECT", "PET", "ICA", "Other"].index(llm_extracted_modality),
                key=f"modality_{file.name},"
                
            )
            metadata_entries.append({
                "file_name": file.name,
                "first_author": first_author,
                "year_published": year_published,
                "modality": modality
            })
 # --- Save Uploaded Files ---
if uploaded_files and save_files and commit_upload:
    for file in uploaded_files:
        with open(f"./data/{file.name}", "wb") as f:
            f.write(file.getbuffer())
    st.sidebar.success("✅ Files saved to ./data")
#Display Chat History
def typewriter_effect(text, speed=0.02):
    placeholder = st.empty()
    displayed_text = ""
    for char in text:
        displayed_text += char
        placeholder.markdown(displayed_text)
        time.sleep(speed)
        
if st.session_state.chat_history:
    st.markdown("Chat History")

    for i, chat in enumerate(reversed(st.session_state.chat_history)):
        st.markdown(f"Q{i+1}: {chat['question']}")
        typewriter_effect(f"{chat['answer']}")
        # Chunk Preview
        with st.expander("🔎 Sources Used"):
            for j, node in enumerate(chat["source_nodes"]):
                metadata = node.metadata or {}
                snippet = node.text.strip()[:300] + "..." if node.text else ""

                st.markdown(f"**Chunk {j+1}:**")
                st.markdown(f"> {snippet}")
                st.markdown(f"- **Source File:** {metadata.get('file_name', 'unknown')}")
                st.markdown(f"- **First Author:** {metadata.get('first_author', 'unknown')}")
                st.markdown(f"- **Year Published:** {metadata.get('year_published', 'unknown')}")
                st.markdown("---")
        



    
 # --- Build or Load Index ---
@st.cache_data 
def get_index():
    return build_or_load_index(
            files=uploaded_files if not save_files else None,
            force_rebuild=force_rebuild or uploaded_files,
            metadata_entries=metadata_entries if uploaded_files else None
        )  
build_button = st.button("Build Your Research Index")   
if st.session_state.index == None and build_button:
    with st.spinner("🔍 Building or loading index..."):
        st.session_state.index = get_index()   
    st.success("Index is ready!")
 
query = st.text_input("Your Prompt", placeholder="Enter your research query")
filters = None
if modality_filter:
    filters = {"modality": modality_filter}
if query:
    with st.spinner("Processing Prompt..."):
        result = get_response(query, st.session_state.index, filters=filters)
        #Save full text
        st.session_state.chat_history.append({
            "question": query,
            "answer": result["answer"],
            "source_nodes": result["source_nodes"]
        })
    st.write_stream(stream=reversed(enumerate(st.session_state.chat_history))[0])


        


    

