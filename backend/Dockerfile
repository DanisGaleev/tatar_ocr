# Stage 1: Build C++20 native OCR extension (tatar_ocr_native) against Debian Trixie OpenCV 4.10 & ONNX Runtime 1.21
FROM python:3.12-slim-trixie AS native-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libopencv-dev \
    libonnxruntime-dev \
    nlohmann-json3-dev \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY native/CMakeLists.txt /src/native/CMakeLists.txt
COPY native/include /src/native/include
COPY native/src /src/native/src

RUN cmake -S /src/native -B /src/native/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DTATAR_OCR_BUILD_PYTHON=ON \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--as-needed" \
    && cmake --build /src/native/build --config Release -j"$(nproc)" \
    && ldd /src/native/build/tatar_ocr_native*.so

# Stage 2: Slim non-root FastAPI runtime with compiled C++20 native OCR core
FROM python:3.12-slim-trixie AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    NATIVE_BUILD_DIR=/app/native/build \
    MPLCONFIGDIR=/tmp/mplconfig

WORKDIR /app

# Install runtime dependencies for OpenCV 4.10 (C++20 core + headless Python), ONNX Runtime 1.21, OpenMP, and PDF fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    fontconfig \
    fonts-dejavu-core \
    libopencv-core410 \
    libopencv-imgproc410 \
    libopencv-calib3d410 \
    libopencv-objdetect410 \
    libonnxruntime1.21 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, reproducible dependency installation
RUN pip install --no-cache-dir uv

# Install only slim backend runtime dependencies (no PyTorch / ML training packages)
COPY backend/requirements.txt /app/backend/requirements.txt
RUN uv pip install --system -r /app/backend/requirements.txt

# Copy compiled C++20 pybind11 extension, fonts, SSOT pipeline spec, ONNX weights, and backend app
COPY --from=native-builder /src/native/build/tatar_ocr_native*.so /app/native/build/
COPY fonts /app/fonts
COPY pipeline_spec.json /app/pipeline_spec.json
COPY models/tatar_ocr_v4_handwritten39_int8.onnx /app/models/tatar_ocr_v4_handwritten39_int8.onnx
COPY backend/app /app/backend/app

# Run as non-root user with writable /data and /tmp/mplconfig
RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /data /tmp/mplconfig \
    && chown -R appuser:appuser /app /data /tmp/mplconfig

USER appuser

WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
