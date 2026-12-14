# Use a slim Python 3.11 image to match project specifications
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (build-essential needed for compiled Python dependencies like spaCy)
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements.txt and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the spaCy language model during the build stage
RUN python -m spacy download en_core_web_sm

# Copy the rest of the application files
COPY . .

# Default container entrypoint
CMD ["python", "src/neo4j_client.py"]
