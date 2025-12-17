import pandas as pd
from langchain.document_loaders import DataFrameLoader
from pinecone import Pinecone, ServerlessSpec
import time
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQAWithSourcesChain

movies_raw = pd.read_csv("IMDB.csv")

movies = movies_raw.rename(
    columns={
        "primaryTitle": "movie_title",
        "Description": "movie_description"
    }
)

movies["source"] = "https://www.imdb.com/title/" + movies["tconst"]
movies = movies[movies["titleType"] == "movie"]
movies = movies[["movie_title", "movie_description", "source", "genres"]]

movies["page_content"] = (
    "Title: " + movies["movie_title"] + "\n" +
    "Genre: " + movies["genres"] + "\n" +
    "Description: " + movies["movie_description"]
)

movies = movies[["page_content", "source"]]

docs = DataFrameLoader(
    dataframe=movies,
    page_content_column="page_content"
).load()

pc = Pinecone(api_key="YOUR_API_KEY")
index_name = "imdb-movies"

if index_name not in pc.list_indexes():
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(2)

index = pc.Index(index_name)
embeds_model = OpenAIEmbeddings(api_key="YOUR_API_KEY")

n_vectors = index.describe_stats()["total_vector_count"]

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

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key="YOUR_API_KEY")

qa = RetrievalQAWithSourcesChain.from_chain_type(
    chain_type="stuff",
    llm=llm,
    chain_type_kwargs={
        "prompt": document_prompt,
        "question_prompt": question_prompt
    },
    retriever=docsearch.as_retriever()
)

question = "What's a good movie about an epic viking?"
response = qa.invoke({"question": question})
print(response)
