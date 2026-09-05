# Use Python 3.11 slim as base image
FROM python:3.11-slim

# Build arg to bust cache
ARG CACHE_BUST=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY backend/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Verify source files exist
RUN ls -la backend/ && ls -la backend/model/

# Copy application code
COPY backend/app/ ./app/
COPY backend/model/ ./model/

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]