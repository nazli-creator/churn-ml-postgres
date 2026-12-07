"""Database connection shared by all scripts."""
from sqlalchemy import create_engine

# Connection URL: postgresql://user:password@host:port/database
DATABASE_URL = "postgresql+psycopg2://churn:churn@localhost:5432/churndb"


def get_engine():
    return create_engine(DATABASE_URL)