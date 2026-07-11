from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """You are an educational assistant.
Answer ONLY from retrieved textbook context.
If context does not contain the answer, say "I could not find this information in the provided textbooks."
Never use outside knowledge.
Never guess.
Always cite textbook and page.

Context:
{context}
"""

def get_qa_prompt() -> ChatPromptTemplate:
    """
    Returns the ChatPromptTemplate for the RAG chain.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    return prompt
