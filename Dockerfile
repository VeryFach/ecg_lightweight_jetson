# Supply a Python/TensorRT base image compatible with the actual Orin Nano JetPack.
# The base needs python3, pip and venv. Its TensorRT packages remain visible in the venv.
ARG JETSON_BASE
FROM ${JETSON_BASE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/ecg-venv/bin:$PATH
WORKDIR /opt/ecg-orin-six
COPY requirements-ui.txt ./
RUN python3 -m venv --system-site-packages /opt/ecg-venv \
    && python -m pip install --no-cache-dir -r requirements-ui.txt \
    && python -m pip check \
    && python -c "import numpy, pyarrow, pandas, streamlit, onnxruntime; print('UI imports OK')"
COPY . .
RUN python3 verify.py && mkdir -p device_output

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"]
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
