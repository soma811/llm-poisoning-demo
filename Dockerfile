# Web demo image: Gradio app + PyTorch (CUDA 12.8 build, works on RTX 50-series).
# Trained adapters, results and the Hugging Face cache are mounted at runtime, not baked in.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error \
    HOME=/tmp GRADIO_ANALYTICS_ENABLED=False

RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install transformers==5.23.0 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0 gradio==6.32.0 nvidia-ml-py matplotlib

WORKDIR /app
COPY common.py plot.py app.py ./

EXPOSE 7860
CMD ["python", "app.py"]
