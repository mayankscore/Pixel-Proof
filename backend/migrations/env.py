"""Alembic environment that runs migrations through the application's database engine."""

from alembic import context
from db import engine

# Bind Alembic to the application's configured database connection.
with engine.connect() as conn:
    context.configure(connection=conn)
    with context.begin_transaction():
        context.run_migrations()

