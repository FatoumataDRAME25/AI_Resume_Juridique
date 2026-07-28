from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_name: str = "MODEL_NAME"  # ta valeur par défaut ici
    
    class Config:
        env_file = ".env"  # quel fichier ?

settings = Settings()  # comment instancier la classe ?