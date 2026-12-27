from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RAG Pipeline"
    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str | None = None
    s3_bucket: str | None = None
    aws_region: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
