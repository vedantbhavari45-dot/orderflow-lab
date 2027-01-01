# OrderFlow Lab - container image for cloud / self-hosted deployment.
# Build:  docker build -t orderflow-lab .
# Run:    docker run -p 8501:8501 orderflow-lab
# The server honours the platform's $PORT variable (Render, Railway, etc.).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
