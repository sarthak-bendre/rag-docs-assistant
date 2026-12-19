# Self-contained image of the app: downloads the 20 public manuals and builds the index at build time,
# so the container starts ready to answer. Used by the Hugging Face Space (port 7860).
#
#   docker build -t manuals-assistant .
#   docker run -p 7860:7860 -e GROQ_API_KEY=... manuals-assistant
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

# Hugging Face Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build
COPY --chown=user requirements-app.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements-app.txt

COPY --chown=user . .

# Data + models are baked into the image: download manuals, build the index, cache the reranker
RUN python scripts/download_manuals.py --min 15 \
 && python -m src.index \
 && python -c "from sentence_transformers import CrossEncoder; from src.config import settings; CrossEncoder(settings.rerank_model)"

# Runtime: public-demo mode, cloud LLM (set GROQ_API_KEY as a secret), no network calls to the HF Hub
ENV DEMO_MODE=1 \
    LLM_PROVIDER=groq \
    LLM_MODEL=openai/gpt-oss-120b \
    HF_HUB_OFFLINE=1

EXPOSE 7860
# XSRF/CORS off: required for st.file_uploader inside the Hugging Face iframe
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--server.maxUploadSize=25"]