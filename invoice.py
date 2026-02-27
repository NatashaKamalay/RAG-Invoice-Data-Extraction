import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def create_docs(pdf_path):
    """
    this function is used to extarct the invoice data from the given PDF files
    
    """
    print("Processing-", pdf_path)

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

    pages = text_splitter.split_documents(documents)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",google_api_key=os.getenv("GOOGLE_API_KEY"))

    vector = FAISS.from_documents(pages, embeddings)

    template = """ Extract all the following values : invoice no., Description,
            quantity, date, Unit price, Amountand address from the following invoice contet
            {context}
            The fields and values in the above content may be jumbled up as they are extracted from a PDF. Please 
            check the field and values correctly based on the field asked for in the question above.
            """
    prompt = ChatPromptTemplate.from_template(template)

    llm = ChatGoogleGenerativeAI(temperature = 0.5, model = "gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
    retriever = vector.as_retriever()
    rag_chain = ({"context": retriever, "question" : RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser())
        
    response = rag_chain.invoke("extract all invoice details")

    print("\n=======Exratcted Date:========\n")
    print(response)
    print("\n==============================\n")


if __name__ == "__main__":
    pdf_path = input("Enter full path of invoice PDF: ").strip().strip('"')
    if not os.path.exists(pdf_path):
        print("File not found. Please check the path.")
    else:
        create_docs(pdf_path)

