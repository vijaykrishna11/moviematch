# Two images from one file: `api` (no Spark, no Java) and `demo` (Streamlit only).
# The serving bundle is mounted at run time and never copied into an image.
FROM python:3.12-slim AS base
RUN pip install --no-cache-dir "uv==0.11.32" && useradd --create-home app
ENV UV_NO_CACHE=1 PATH="/srv/.venv/bin:$PATH"
WORKDIR /srv
COPY pyproject.toml uv.lock ./

FROM base AS api
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN uv sync --frozen --no-default-groups --group api --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --group api
# One BLAS thread per request: requests are the unit of parallelism here.
ENV MOVIEMATCH_SERVING_DIR=/bundle OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WEB_CONCURRENCY=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "--factory", "moviematch.serving.api:create_app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS demo
RUN uv sync --frozen --only-group demo
COPY .streamlit ./.streamlit
COPY app ./app
USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health')"]
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
