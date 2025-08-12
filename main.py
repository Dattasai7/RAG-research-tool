import streamlit as st
import os

from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# ✅ Set Gemini API Key
os.environ["GOOGLE_API_KEY"] = ""

st.title("📰 News Research Tool")
st.sidebar.title("🔗 News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

main_placeholder = st.empty()
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.3
)

if process_url_clicked:
    valid_urls = [url.strip() for url in urls if url.strip()]
    if not valid_urls:
        st.error("⚠️ Please enter at least one valid URL.")
    else:
        try:
            loader = UnstructuredURLLoader(urls=valid_urls)
            main_placeholder.text("🔄 Loading data from URLs...")
            data = loader.load()

            st.success("✅ Data loaded. Here's a preview:")
            st.code(data[0].page_content[:500])

            text_splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ".", ","],
                chunk_size=1000,
                chunk_overlap=200
            )
            main_placeholder.text("🔍 Splitting text...")
            docs = text_splitter.split_documents(data)

            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            main_placeholder.text("🧠 Generating embeddings...")
            vector_store = FAISS.from_documents(docs, embeddings)

            vector_store.save_local("faiss_index")
            main_placeholder.text("✅ Embedding complete and saved!")
        except Exception as e:
            st.error(f"❌ Failed to process URLs: {e}")

# Query interface
query = main_placeholder.text_input("🔎 Ask a question from the articles:")

if query:
    try:
        if os.path.exists("faiss_index"):
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            chain = RetrievalQAWithSourcesChain.from_llm(
                llm=llm,
                retriever=vectorstore.as_retriever()
            )
            result = chain.invoke({"question": query})

            st.header("🧠 Answer")
            st.subheader(result.get("answer", "No answer found."))

            # st.subheader("📚 Retrieved Sources:")
            # source_docs = result.get("source_documents", [])
            # if not source_docs:
            #     st.write("No source documents retrieved.")
            # for i, doc in enumerate(source_docs):
            #     st.markdown(f"**Source {i+1}:**")
            #     st.text(doc.page_content[:500])
        else:
            st.error("❌ No FAISS index found. Please process URLs first.")
    except Exception as e:
        st.error(f"❌ Error during question answering: {e}")
