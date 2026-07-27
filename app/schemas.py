from pydantic import BaseModel


class SummarizeRequest(BaseModel):
       text : str
       max_length: int = 100

class SummarizeResponse (BaseModel):
       summary : str

