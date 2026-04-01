FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core/ ./core/
COPY mcp/ ./mcp/
COPY scripts/ ./scripts/
COPY projects/ ./projects/

EXPOSE 5673

CMD ["python", "mcp/deeplore_server.py"]
