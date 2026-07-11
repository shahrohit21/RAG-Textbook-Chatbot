from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

class SimpleMemory:
    def __init__(self):
        self.messages: List[BaseMessage] = []
        
    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]):
        """Saves human and ai messages to memory."""
        if "question" in inputs:
            self.messages.append(HumanMessage(content=inputs["question"]))
        if "answer" in outputs:
            self.messages.append(AIMessage(content=outputs["answer"]))
            
    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, List[BaseMessage]]:
        """Returns the chat history."""
        return {"chat_history": self.messages}
        
    def clear(self):
        """Clears the memory."""
        self.messages = []

def get_conversation_memory() -> SimpleMemory:
    """Returns a simple memory object to maintain history."""
    return SimpleMemory()
