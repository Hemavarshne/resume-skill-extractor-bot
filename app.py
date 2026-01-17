from dotenv import load_dotenv
import os

load_dotenv()
api_key=os.getenv("GROQ_API_KEY")
print(api_key)

import requests
url = "https://api.groq.com/openai/v1/models"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
response = requests.get(url, headers=headers)
print(response.json())

import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Resume Skill Extractor", page_icon="🧠")
st.title("🧠 Resume Skill Extractor Bot")


llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0.2
)


uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

if uploaded_file:
    
    with open(uploaded_file.name, "wb") as f:
        f.write(uploaded_file.getbuffer())
    loader = PyPDFLoader(uploaded_file.name)
    pages = loader.load()

    resume_text = "\n".join([page.page_content for page in pages])

    if st.button("Extract Skills"):
        prompt = f"""
        From the following resume text, extract skills only.
        Categorize them into:

        1. Programming Languages
        2. Technical Skills
        3. Tools & Technologies

        Resume Text:
        {resume_text}
        """

        response = llm.invoke(prompt)

        st.subheader("✅ Extracted Skills")
        st.write(response.content)
