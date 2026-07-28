import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))

