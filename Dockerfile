# Backend suy luan AI (Starlette + Whisper + CLAP + FAISS). Khong chay tren Vercel.
# Tuong thich Hugging Face Spaces (Docker): chay user khong phai root (uid 1000),
# cong lay tu bien PORT (mac dinh 8000; Spaces dat app_port trong README.md).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface PORT=8000
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
# Cai torch ban CPU truoc (nhe, khong keo thu vien CUDA); requirements.txt se thay torch da co san
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
# laion_clap import torchvision (khong co trong requirements.txt); ban CPU cung phien ban voi torch
RUN pip install torchvision --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user . .
# Thu muc tai khoan (users.db): tao san de volume auth_data thuoc user 1000 va ghi duoc
RUN mkdir -p /home/user/app/data
EXPOSE 8000
HEALTHCHECK --start-period=120s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/status'%os.environ.get('PORT','8000'))" || exit 1
CMD ["sh", "-c", "uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT}"]
