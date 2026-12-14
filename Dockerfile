FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.cache/huggingface
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY evals ./evals
COPY tests ./tests

# Bake the re-ranker into the image so the first request doesn't download it.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 8000
# Mount documents/index at runtime:  -v $PWD/data:/app/data --env-file .env
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
