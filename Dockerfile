FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/dabvid/comfyui-mcp-server"
LABEL org.opencontainers.image.description="Downstream packaging of comfyui-mcp-server for the ai stack"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Keep this image thin; it is an MCP shim, not a ComfyUI runtime.
CMD ["python", "server.py"]
