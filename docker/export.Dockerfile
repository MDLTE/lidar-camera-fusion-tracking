# Throwaway image that only exports YOLO to ONNX. Kept apart so PyTorch never
# reaches the development image.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ultralytics==8.4.99 onnx onnxslim
ENV YOLO_CONFIG_DIR=/tmp
WORKDIR /models
