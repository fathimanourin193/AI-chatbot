# DocuQA: one container that runs the FastAPI backend and the Streamlit page.
#   Backend  (api.py): internal only, port 8000
#   Web page (app.py): public, port 7860 (the port Hugging Face Spaces expects)

FROM python:3.11-slim

# Run as a normal user (id 1000), as Hugging Face Spaces requires
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# 1. Install packages first (this layer is cached, so code changes rebuild fast).
#    The CPU-only version of PyTorch is much smaller than the default one.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

# 2. Download the embedding model now, so the app doesn't download it on every start
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 3. Copy the project code
COPY --chown=user . .

EXPOSE 7860

# Start the API in the background (&), then the web page.
# --server.enableXsrfProtection false is needed for file uploads to work inside Hugging Face Spaces.
CMD ["sh", "-c", "uvicorn api:app --host 127.0.0.1 --port 8000 & streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-7860} --server.headless true --server.enableXsrfProtection false"]