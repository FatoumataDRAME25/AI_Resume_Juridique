from pydantic import BaseModel


class SummarizeRequest(BaseModel):
       text : str
       max_length: int = 500

class SummarizeResponse (BaseModel):
       summary : str

