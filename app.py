import streamlit as st
import requests
import json
import os

st.set_page_config(
    page_title="GSSTB Textbook Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Dark Mode (Streamlit handles auto, we add polish) */
    @media (prefers-color-scheme: dark) {
        .stApp {
            background-color: #0e1117;
        }
        .source-card {
            background-color: #1e1e1e !important;
            border: 1px solid #333 !important;
        }
    }

    .source-card {
        background-color: white;
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    .source-header {
        font-weight: 600;
        color: #1f77b4;
        margin-bottom: 4px;
        font-size: 0.9em;
    }
    
    .source-meta {
        font-size: 0.8em;
        color: #666;
        margin-bottom: 8px;
    }
    
    .source-snippet {
        font-size: 0.85em;
        font-family: monospace;
        color: #333;
        background: #f4f4f4;
        padding: 8px;
        border-radius: 4px;
    }
    
    /* Header Gradient */
    .header-text {
        background: -webkit-linear-gradient(45deg, #FF4B2B, #FF416C);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5em;
    }
</style>
""", unsafe_allow_html=True)

API_BASE = "http://localhost:8000"
# If running via docker, it might be rag-app:8000. Let's use env var or default.
API_BASE = os.environ.get("API_BASE_URL", API_BASE)

if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "sources" not in st.session_state:
    st.session_state.sources = {} # Map msg index to sources list

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader("Upload GSSTB PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Upload"):
        if uploaded_files:
            with st.spinner("Uploading..."):
                files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files]
                res = requests.post(f"{API_BASE}/upload", files=files)
                if res.status_code == 200:
                    st.success(f"Uploaded {len(uploaded_files)} files.")
                else:
                    st.error("Upload failed.")
        else:
            st.warning("Please select files first.")
            
    st.subheader("2. Build Knowledge Base")
    if st.button("Build Index"):
        with st.spinner("Extracting text, chunking, and indexing... (This may take a while)"):
            try:
                res = requests.post(f"{API_BASE}/index")
                if res.status_code == 200:
                    st.success(res.json().get("message", "Success"))
                else:
                    st.error(res.json().get("detail", "Failed"))
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
                
    st.subheader("3. Manage")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.session_state.sources = {}
            try:
                requests.delete(f"{API_BASE}/memory")
            except:
                pass
            st.rerun()
            
    with col2:
        if st.button("Clear Index"):
            try:
                res = requests.delete(f"{API_BASE}/index")
                if res.status_code == 200:
                    st.success("Index cleared.")
            except:
                st.error("Failed to clear index.")

# Main Chat Interface
st.markdown('<h1 class="header-text">📚 GSSTB RAG Chatbot</h1>', unsafe_allow_html=True)
st.write("Ask questions about the uploaded Gujarat State School Textbook Board (GSSTB) textbooks.")

# Render existing messages
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display sources if any
        if msg["role"] == "assistant" and i in st.session_state.sources and st.session_state.sources[i]:
            with st.expander("View Sources"):
                for src in st.session_state.sources[i]:
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-header">{src['document_name']}</div>
                        <div class="source-meta">Subject: {src['subject']} | Standard: {src['standard']} | Page: {src['page_number']} | Confidence: {src['confidence']:.2f}</div>
                        <div class="source-snippet">{src['snippet']}</div>
                    </div>
                    """, unsafe_allow_html=True)

# Handle new user input
if prompt := st.chat_input("Ask a question..."):
    # Add user msg
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Generate Assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        sources = []
        
        try:
            # We must use SSE streaming to read chunks as they arrive
            with requests.post(f"{API_BASE}/chat", json={"question": prompt}, stream=True) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        decoded_line = line.decode('utf-8')
                        if decoded_line.startswith("data: "):
                            data_str = decoded_line[6:]
                            try:
                                data = json.loads(data_str)
                                if "error" in data:
                                    full_response = f"**Error:** {data['error']}"
                                    message_placeholder.markdown(full_response)
                                    break
                                elif "chunk" in data:
                                    full_response += data["chunk"]
                                    message_placeholder.markdown(full_response + "▌")
                                elif "sources" in data:
                                    sources = data["sources"]
                            except json.JSONDecodeError:
                                pass
        except Exception as e:
            full_response = f"**Connection Error:** {str(e)}"
            
        message_placeholder.markdown(full_response)
        
        if sources:
            with st.expander("View Sources"):
                for src in sources:
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-header">{src['document_name']}</div>
                        <div class="source-meta">Subject: {src['subject']} | Standard: {src['standard']} | Page: {src['page_number']} | Confidence: {src['confidence']:.2f}</div>
                        <div class="source-snippet">{src['snippet']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
    # Save assistant message
    msg_idx = len(st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    if sources:
        st.session_state.sources[msg_idx] = sources
