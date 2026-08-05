FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

# Cloud platforms inject PORT; default to 8000 for local runs.
ENV PORT=8000 MCP_TRANSPORT=http
EXPOSE 8000

CMD ["python", "server.py"]
