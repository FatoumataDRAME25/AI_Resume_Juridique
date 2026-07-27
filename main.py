from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return{"message": "Bonjour c'est ADJI!!!!"}


@app.post("/summarize")
def summarize(input: TextInput):
    return {"summary": "résumé ici"}
