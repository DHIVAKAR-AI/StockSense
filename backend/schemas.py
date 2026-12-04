from pydantic import BaseModel


class AssistantQueryRequest(BaseModel):
    message: str


class AddStockRequest(BaseModel):
    symbol: str
