import os #operating system used for accessing system's environment - API Key
from crewai import LLM #connect with the LLM using crewAI
from crewai import Agent, Process, Task, Crew
from crewai_tools import PDFSearchTool
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
# push key into env for CrewAI
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# PDFSearchTool: Convert text into chunks --> Embeddings --> Save using proper format as a vector base for parsing

pdf_search_tool = PDFSearchTool(pdf="/Users/mouzaalaryani/Desktop/Python/langchain/cairo-university-chatbot/FEPS_student_handbook.pdf") #The tool uses for chunk/embedds/store the bd

#------------------------- LLM ---------------------
llm = LLM(model="gpt-4o-mini", temperature=0) #temperature is used for creativity

#---------------------------------------- Handbook Ingestion (RAG) ------------------------------
# PDF -----> raw text -----> chunks -----> embeddings -----> store in vector database
# PDF reads using pypdf/ embeddings model using openAI or others/ vector database using chroma library

# --------------  CrewAI Multi-Agent Chat Flow --------------

# -------------------- Retriever Agent -----------------

# [1]- Retrieval Agent
retriver_agent= Agent(
    role="Retriever Agent",
    goal="Write the final response only from retrieved text PDF",
    allow_delegation=False,
    verbose=False,
    backstory=(
        """
        The retriever agent is used finds best handbook chunks and ensuring accurate resposne
        """
    ),
    tools=[pdf_search_tool]
)

# [2]- Answer Agent
answer_agent= Agent(
    role="Answerr Agent",
    goal="Search through PDF to find the best answers",
    allow_delegation=False,
    verbose=False,
    backstory=(
        """
        The Answer agent has excellent writing skills and able to deleiever
        a clear and concise answer based on the retrived information from 
        """
    ),
    llm= llm
)
# ------------------------- Agents Task ----------------------
# [1]- Retrieval Task
retrieval_task = Task(
    description=(
        """
        Given a student's question: {student_question},
        use the pdf_search_tool to retrieve the most relevant excerpts
        by finding the most relevant chunks from the PDF. Return only the extracted text with page numbers.

        Here is the student's question:
        {student_question}
        """
    ),
    expected_output="""
    A context block containing relevant chunks and page numbers, for example:
    [Page 5] ...text...
    [Page 17] ...text...
    """,
    agent=retriver_agent,
    tools=[pdf_search_tool],
)

answer_task = Task(
    description="""
    You have been given context from the previous task (retrieved excerpts from the handbook)
    and a student's question:

    {student_question}

    Your job:
    1. If the context contains relevant information, write a clear and concise answer 
       using ONLY what appears in the context.
    2. List ONLY the actual pages that appear in the context under a section called:
       Sources: Page X, Page Y
    3. If NO useful context is found OR the context does not answer the question,
       respond with exactly:
       Not found in the manual.

       In this case, DO NOT include a Sources section.
    """,
    expected_output="""
    A grounded answer based only on the PDF handbook.
    If no relevant content exists, respond only with:
    'Not found in the manual.'
    """,
    agent=answer_agent
)


#----------------- Crew ---------------------
crew = Crew(
    agents=[retriver_agent, answer_agent],
    tasks=[retrieval_task, answer_task], #Order is important
    verbose=False,
    process=Process.sequential
    )


def chat_loop():
  print("📘 Welcome to the University Chatbot (type 'exit' to quit)\n")
  while True:
    question = input("You: ")
    if question.lower() in ["exit", "quit"]:
      print(" Goodbye! ")
      break
    result = crew.kickoff(inputs={"student_question": question})
    print("Bot:", result.raw)

# ---- Streamlit App ----
st.title("📘 Cairo University Chatbot")

question = st.text_input("Ask a question about registration, credits, or policies:")

if st.button("Ask"):
    if question.strip():
        with st.spinner("Searching handbook..."):
            result = crew.kickoff(inputs={"student_question": question})
        st.success("Answer:")
        st.write(result.raw)      # only final answer
    else:
        st.warning("Please enter a question.")