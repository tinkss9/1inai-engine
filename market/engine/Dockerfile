FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY lambda_requirements.txt .
RUN pip install --no-cache-dir -r lambda_requirements.txt

# Copy code
COPY server_replicate.py .

# Run server
CMD ["python", "server_replicate.py"]
EXPOSE 8000
