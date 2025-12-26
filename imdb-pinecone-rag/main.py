import pandas as pd
from langchain.document_loaders import DataFrameLoader
from pinecone import Pinecone, ServerlessSpec
import time
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQAWithSourcesChain
import os
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")

if not openai_api_key:
    raise ValueError("OPENAI_API_KEY not found.")

if not pinecone_api_key:
    raise ValueError("PINECONE_API_KEY not found.")

# Load IMDB.csv
try:
    movies_raw = pd.read_csv("IMDB.csv")
except Exception as e:
    print(f"Error: {e}")

# Clean column names
movies = movies_raw.rename(
    columns={
        "primaryTitle": "movie_title",
        "Description": "movie_description"
    }
)

# Create source link
movies["source"] = "https://www.imdb.com/title/" + movies["tconst"]

# Filter only movies
movies = movies[movies["titleType"] == "movie"]

# Select columns
movies = movies[["movie_title", "movie_description", "source", "genres"]]

# Create combined text field
movies["page_content"] = (
    "Title: " + movies["movie_title"] + "\n" +
    "Genre: " + movies["genres"] + "\n" +
    "Description: " + movies["movie_description"]
)

# Keep only content + source
movies = movies[["page_content", "source"]]

# Load documents
docs = DataFrameLoader(
    dataframe=movies,
    page_content_column="page_content"
).load()


# Pinecone setup
pc = Pinecone(pinecone_api_key)

index_name = "imdb-movies"

try:
    if index_name not in pc.list_indexes():
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
except Exception as e:
    print(f"Error: {e}")

index = pc.Index(index_name)

embeds_model = OpenAIEmbeddings(api_key=openai_api_key, model="text-embedding-3-small")

# Check if Pinecone contains vectors
n_vectors = index.describe_stats()["total_vector_count"]
print(f"There are {n_vectors} vectors in the index already.")

try:
    if n_vectors > 0:
        docsearch = PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embeds_model
        )
    else:
        docsearch = PineconeVectorStore.from_documents(
            docs,
            embedding=embeds_model,
            index_name=index_name
        )
except Exception as e:
    print(f"Error: {e}")


# Prompts
DOCUMENT_PROMPT = """{page_content}
IMDB link: {source}
========="""

QUESTION_PROMPT = """Given the following movie descriptions and a question, return an answer with the IMDB link as SOURCE.

QUESTION: {question}
=========
{summaries}
FINAL ANSWER:
"""

document_prompt = PromptTemplate.from_template(DOCUMENT_PROMPT)
question_prompt = PromptTemplate.from_template(QUESTION_PROMPT)

# LLM
llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key, temperature=0)

try:
    qa = RetrievalQAWithSourcesChain.from_chain_type(
        chain_type="stuff",
        llm=llm,
        chain_type_kwargs={
            "prompt": document_prompt,
            "question_prompt": question_prompt
        },
        retriever=docsearch.as_retriever()
    )
except Exception as e:
    print(f"Error: {e}")

# Ask question
question = "What's a good movie about an epic viking?"

response = qa.invoke({"question": question})

print(response)

