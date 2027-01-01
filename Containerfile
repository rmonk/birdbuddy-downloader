# Stage 1: Export the YOLO26-L ONNX model for bird detection (see README: Bird Detection Model Selection)
FROM python:3.14-slim AS model-builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2 && \
    pip install --no-cache-dir ultralytics==8.4.255 onnx==1.24.0 && \
    python3 -c "from ultralytics import YOLO; YOLO('yolo26l.pt').export(format='onnx', imgsz=640, opset=12, end2end=False)"

# Stage 2: Final runtime container image
FROM python:3.14-slim

# Prevent Python from writing .pyc files and enable unbuffered output for real-time logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy bundled YOLO26-L ONNX model from builder stage
RUN mkdir -p /app/models
COPY --from=model-builder /build/yolo26l.onnx /app/models/yolo26l.onnx

# Copy downloader application script
COPY downloader.py auth.py ./

# Expose default download and database volumes
VOLUME ["/app/downloads", "/app/data"]

# Expose web dashboard port
EXPOSE 8080

# Default entrypoint runs downloader script
ENTRYPOINT ["python", "downloader.py"]
