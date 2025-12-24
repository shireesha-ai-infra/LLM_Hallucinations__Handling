FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="/root/.local/bin:$PATH"

# Copy Project
COPY pyproject.toml poetry.lock* /app/

# Install Dependencies (No dev)
RUN poetry config virtualenvs.create false && poetry install --no-dev --no-interaction --no-ansi

# Copy Source Code
COPY src /app/src

# Create user
RUN useradd -m appuser
USER appuser

# Expose Port
EXPOSE 8000

# Run
CMD ["uvicorn", "src.api.routes:app", "--host", "0.0.0.0", "--port", "8000"]
