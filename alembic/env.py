"""
alembic/env.py

Alembic environment configuration for Econz RAG Engine.
Supports Cloud SQL Python Connector with pg8000 and SQLite fallback.
"""

import os
from logging.config import fileConfig
from pathlib import Path
from sqlalchemy import create_engine, pool
from alembic import context

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = None


def get_engine():
    """Builds a SQLAlchemy engine compatible with Cloud SQL or SQLite."""
    conn_name = os.environ.get("CLOUD_SQL_CONNECTION_NAME")
    db_user = os.environ.get("DB_USER")
    db_pass = os.environ.get("DB_PASS")
    db_name = os.environ.get("DB_NAME", "econz_rag")
    db_url = os.environ.get("DATABASE_URL", "")

    if conn_name and db_user and db_pass:
        from google.cloud.sql.connector import Connector, IPTypes
        connector = Connector()

        def getconn():
            return connector.connect(
                conn_name,
                "pg8000",
                user=db_user,
                password=db_pass,
                db=db_name,
            )

        return create_engine(
            "postgresql+pg8000://",
            creator=getconn,
            poolclass=pool.NullPool,
        )

    if db_url.startswith("sqlite"):
        return create_engine(db_url, poolclass=pool.NullPool)

    return create_engine(db_url, poolclass=pool.NullPool)


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = get_engine()

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
