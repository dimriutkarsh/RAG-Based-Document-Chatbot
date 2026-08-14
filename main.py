import os
import shutil
import tempfile
import gc

import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Resume Summarizer",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #777;
        margin-bottom: 30px;
    }

    .upload-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #ddd;
        background-color: #fafafa;
    }

    .status-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #f5f5f5;
        margin-top: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "db_path" not in st.session_state:
    st.session_state.db_path = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# --------------------------------------------------
# PROMPT
# --------------------------------------------------

template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful assistant that summarizes and gives
        important details from the uploaded document.

        Answer the user's question using the provided context.
        If the answer cannot be found in the context, clearly say
        that the information is not available in the uploaded document.
        """
    ),
    (
        "human",
        """
        context:
        {context}

        question:
        {question}
        """
    ),
])


# --------------------------------------------------
# MISTRAL MODEL
# --------------------------------------------------

model = ChatMistralAI(
    model="mistral-small-2603",
)


# --------------------------------------------------
# DELETE DATABASE
# --------------------------------------------------

def delete_database():

    if st.session_state.vectorstore is not None:
        st.session_state.vectorstore = None
        st.session_state.retriever = None

        gc.collect()

    db_path = st.session_state.db_path

    if db_path and os.path.exists(db_path):
        try:
            shutil.rmtree(db_path)
        except Exception as e:
            st.warning(
                f"Database could not be completely deleted yet: {e}"
            )

    st.session_state.db_path = None
    st.session_state.document_name = None
    st.session_state.messages = []


# --------------------------------------------------
# PROCESS DOCUMENT
# --------------------------------------------------

def process_document(uploaded_file):

    # Create temporary directory for uploaded file
    temp_dir = tempfile.mkdtemp()

    pdf_path = os.path.join(
        temp_dir,
        uploaded_file.name
    )

    # Save uploaded PDF temporarily
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Create a unique Chroma database
    db_path = os.path.join(
        temp_dir,
        "Chroma_db"
    )

    try:

        # ------------------------------------------
        # LOAD PDF
        # ------------------------------------------

        data = PyPDFLoader(pdf_path)

        docs = data.load()

        # ------------------------------------------
        # SPLIT DOCUMENT
        # ------------------------------------------

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=10
        )

        chunks = splitter.split_documents(docs)

        # ------------------------------------------
        # CREATE VECTOR DATABASE
        # ------------------------------------------

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=db_path,
        )

        # ------------------------------------------
        # CREATE RETRIEVER
        # ------------------------------------------

        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 3,
                "fetch_k": 10,
                "lambda_mult": 0.5
            },
        )

        # ------------------------------------------
        # DELETE ORIGINAL PDF
        # ------------------------------------------

        try:
            os.remove(pdf_path)
        except Exception:
            pass

        # ------------------------------------------
        # STORE IN SESSION
        # ------------------------------------------

        st.session_state.vectorstore = vectorstore
        st.session_state.retriever = retriever
        st.session_state.document_name = uploaded_file.name
        st.session_state.db_path = db_path
        st.session_state.messages = []

        return True

    except Exception as e:

        # Cleanup if processing fails
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass

        st.error(f"Error while processing document: {e}")

        return False


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📄 Resume Summarizer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a document and ask questions about it using RAG.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("📁 Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload a PDF document to analyze."
    )

    if uploaded_file is not None:

        # Only process if this is a new document
        if uploaded_file.name != st.session_state.document_name:

            if st.session_state.vectorstore is not None:
                delete_database()

            with st.spinner("Processing document..."):

                success = process_document(
                    uploaded_file
                )

            if success:

                st.success(
                    f"✅ {uploaded_file.name} processed successfully!"
                )

    # ----------------------------------------------
    # DOCUMENT STATUS
    # ----------------------------------------------

    if st.session_state.document_name:

        st.markdown("---")

        st.subheader("Current Document")

        st.info(
            f"📄 {st.session_state.document_name}"
        )

        if st.button(
            "🗑️ Remove Document",
            use_container_width=True
        ):

            delete_database()

            st.success("Document deleted.")

            st.rerun()


# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------

if st.session_state.retriever is None:

    st.info(
        "👈 Upload a PDF from the sidebar to get started."
    )

    st.markdown(
        """
        ### How it works

        1. **Upload** your PDF.
        2. The document is loaded using `PyPDFLoader`.
        3. The document is split into chunks.
        4. OpenRouter creates embeddings using
           `text-embedding-3-small`.
        5. Chroma stores the embeddings.
        6. Ask questions about your document.
        7. MMR retrieves the most relevant chunks.
        8. Mistral generates the final answer.
        """
    )

else:

    st.success(
        f"📄 Currently analyzing: **{st.session_state.document_name}**"
    )

    st.markdown("---")

    # ----------------------------------------------
    # CHAT HISTORY
    # ----------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # ----------------------------------------------
    # USER INPUT
    # ----------------------------------------------

    query = st.chat_input(
        "Ask something about your document..."
    )

    if query:

        # Show user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):
            st.markdown(query)

        # ------------------------------------------
        # RETRIEVE DOCUMENTS
        # ------------------------------------------

        with st.chat_message("assistant"):

            with st.spinner("Searching document..."):

                docs = st.session_state.retriever.invoke(
                    query
                )

                context = "\n".join(
                    [
                        doc.page_content
                        for doc in docs
                    ]
                )

                # ----------------------------------
                # CREATE PROMPT
                # ----------------------------------

                final_prompt = template.invoke(
                    {
                        "context": context,
                        "question": query,
                    }
                )

                # ----------------------------------
                # MISTRAL RESPONSE
                # ----------------------------------

                response = model.invoke(
                    final_prompt
                )

                answer = response.content

                st.markdown(answer)

        # Save assistant response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )