FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The serve extra pulls fastapi + uvicorn; the SDK auto-downloads the
# ~400MB model on first start into /root/.cache/supertonic3 (baked into
# the image layer cache on first build).
RUN pip install --no-cache-dir 'supertonic[serve]'

ENV HF_HOME=/root/.cache/huggingface
EXPOSE 7788
CMD ["supertonic", "serve", "--host", "0.0.0.0", "--port", "7788"]
