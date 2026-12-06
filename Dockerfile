FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOSTED=1 \
    PORT=10000 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    INFERENCE_RUNTIME=onnx \
    MAX_DECODE_PIXELS=12000000 \
    YOLO_CONFIG_DIR=/app/results/.ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app
COPY requirements-hosting.txt ./
RUN pip install -r requirements-hosting.txt
COPY app.py detection.py categorization.py onnx_backend.py gunicorn.conf.py ./
COPY templates ./templates
COPY static ./static
COPY weights/pretrained/yolo11n.onnx ./weights/pretrained/yolo11n.onnx
RUN useradd --create-home --uid 1000 detector && chown -R detector:detector /app
USER detector
EXPOSE 10000
CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
