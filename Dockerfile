# 1. Base Image
FROM python:3.11-slim

# 2. Env Vars
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Workdir
WORKDIR /app

# 4. System Deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 5. Install Poetry
RUN pip install poetry

# 6. Copy Config Files
COPY pyproject.toml poetry.lock ./

# 7. Install Dependencies (CORRIGIDO)
# Adicionada a flag --no-root para não tentar instalar o projeto antes de copiar o código
RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-ansi --only main --no-root

# 8. Copy Source Code
COPY src/ src/
COPY api/ api/
COPY models/ models/

# 9. Expose Port
EXPOSE 8000

# 10. Start App
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
