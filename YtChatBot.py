from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import streamlit as st

load_dotenv()

st.title("YouTube RAG Chatbot")

model = ChatGroq(model="llama-3.3-70b-versatile")
parser = StrOutputParser()

def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer the question only from the given transcript context.

If the answer is not present in the context, say:
"I don't know from the video."

Context:
{context}

Question:
{question}
""",
    input_variables=["context", "question"]
)

video_url = st.text_input("Enter YouTube Video URL")

if st.button("Build Chatbot"):
    if video_url.strip() == "":
        st.warning("Please enter a YouTube video URL")
    else:
        with st.spinner("Loading transcript and creating vector store..."):
            loader = YoutubeLoader.from_youtube_url(
                video_url,
                add_video_info=False
            )

            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            embedding = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vector_store = FAISS.from_documents(chunks, embedding)

            st.session_state.vector_store = vector_store

        st.success("Chatbot created successfully!")

if "vector_store" in st.session_state:
    question = st.text_input("Ask a question from the video")

    if st.button("Get Answer"):
        if question.strip() == "":
            st.warning("Please enter a question")
        else:
            retriever = st.session_state.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )

            chain = (
                {
                    "context": retriever | RunnableLambda(format_docs),
                    "question": RunnablePassthrough()
                }
                | prompt
                | model
                | parser
            )

            with st.spinner("Thinking..."):
                result = chain.invoke(question)

            st.write(result)