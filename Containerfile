FROM python:3.12-slim

ARG MODEL_VARIANT=base
ARG MODEL_REPO=Cactus-Compute/needle3
ARG MODEL_FILE=needle3.cact

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CACTUS_TELEMETRY=0 \
    MODEL_VARIANT=${MODEL_VARIANT} \
    MODEL_REPO=${MODEL_REPO} \
    PORT=8000

RUN groupadd --system --gid 10001 needle \
    && useradd --system --uid 10001 --gid needle --create-home --home-dir /home/needle needle

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

RUN chown -R needle:needle /app /home/needle

USER needle
ENV HOME=/home/needle

# Pre-fetch the Cactus runtime and model weights at build time so the container
# starts immediately and does not depend on Hugging Face availability at runtime.
# Future fine-tuned variants can pass MODEL_REPO + MODEL_FILE build args.
RUN python -c "\
import os; \
from cactus.agent import fetch; \
variant = os.environ.get('MODEL_VARIANT', 'base'); \
repo = os.environ.get('MODEL_REPO', 'Cactus-Compute/needle3'); \
file_name = '${MODEL_FILE}'; \
os.makedirs('/home/needle/models', exist_ok=True); \
fetch.fetch_library(dest_dir=fetch.cache_dir(3), generation=3); \
if variant == 'base' and repo == 'Cactus-Compute/needle3': \
    fetch.fetch_weights(generation=3); \
else: \
    from huggingface_hub import hf_hub_download; \
    import shutil; \
    cached = hf_hub_download(repo_id=repo, filename=file_name, repo_type='model'); \
    shutil.copyfile(cached, f'/home/needle/models/{variant}.cact'); \
"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
