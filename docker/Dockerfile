# ROS 2 Jazzy + ONNX Runtime (CUDA) development image.
FROM osrf/ros:jazzy-desktop

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ffmpeg \
      libeigen3-dev \
      libgtest-dev \
      libopencv-dev \
      python3-colcon-common-extensions \
      python3-matplotlib \
      python3-numpy \
      python3-pip \
      python3-scipy \
    && rm -rf /var/lib/apt/lists/*

# ONNX Runtime C++ with the CUDA execution provider.
ARG ORT_VERSION=1.23.2
RUN mkdir -p /opt/onnxruntime \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz" \
       | tar -xz --strip-components=1 -C /opt/onnxruntime \
    && rm -f /opt/onnxruntime/lib/libonnxruntime_providers_tensorrt.so

# Only the CUDA 12 / cuDNN 9 runtime libraries that ONNX Runtime loads. The
# wheels are much smaller than the full CUDA toolkit.
RUN pip install --no-cache-dir --no-deps --target /opt/cuda \
      nvidia-cuda-runtime-cu12==12.9.79 \
      nvidia-cublas-cu12==12.9.1.4 \
      nvidia-cudnn-cu12==9.9.0.52 \
      nvidia-cufft-cu12==11.4.1.4 \
      nvidia-curand-cu12==10.3.10.19 \
    && printf '%s\n' /opt/onnxruntime/lib /opt/cuda/nvidia/*/lib > /etc/ld.so.conf.d/onnxruntime-cuda.conf \
    && ldconfig

# TrackEval computes HOTA and CLEAR MOT. Pinned to a commit for repeatability.
ARG TRACKEVAL_COMMIT=12c8791b303e0a0b50f753af204249e622d0281a
RUN git init -q /opt/TrackEval && cd /opt/TrackEval \
    && git fetch -q --depth 1 https://github.com/JonathonLuiten/TrackEval.git "${TRACKEVAL_COMMIT}" \
    && git checkout -q FETCH_HEAD

# Non-root user with the host's UID/GID, so files created in the bind mount
# belong to the host user. The base image already uses UID 1000 for "ubuntu".
ARG UID=1000
ARG GID=1000
RUN userdel -r ubuntu 2>/dev/null || true; \
    groupadd -g "${GID}" ros \
    && useradd -m -u "${UID}" -g "${GID}" -G video -s /bin/bash ros

COPY --chmod=755 docker/entrypoint.sh /entrypoint.sh
RUN echo 'source /entrypoint.sh' >> /home/ros/.bashrc

ENV ONNXRUNTIME_ROOT=/opt/onnxruntime PYTHONPATH=/opt/TrackEval
USER ros
WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
