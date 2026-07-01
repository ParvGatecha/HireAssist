from pydantic import BaseModel, Field
from typing import List, Optional

class Message(BaseModel):
    role: str = Field(..., description="Role of the sender: user or assistant")
    content: str = Field(..., description="The content of the message")

class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="The list of messages in the conversation history")

class Recommendation(BaseModel):
    name: str = Field(..., description="Name of the recommended assessment")
    url: str = Field(..., description="Official URL of the recommended assessment")
    test_type: str = Field(..., description="Test type abbreviation (e.g. A, P, K, B, S)")

class ChatResponse(BaseModel):
    reply: str = Field(..., description="The agent's conversational response text")
    recommendations: Optional[List[Recommendation]] = Field(None, description="Shortlist of recommended assessments, or null if none presented")
    end_of_conversation: bool = Field(..., description="Flag indicating if the conversation has reached a final recommendation state")
