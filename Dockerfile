FROM python:3.12-slim
WORKDIR /opt/envbridge
COPY pyproject.toml README.md LICENSE ./
COPY envbridge envbridge
RUN pip install --no-cache-dir .
WORKDIR /work
ENTRYPOINT ["envbridge"]
