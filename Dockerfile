# Use official slim Python base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . .


# Install Python dependencies
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# Remove logs and artifacts if they exist
RUN rm -rf logs artifacts || true

ENV PYTHONPATH="/app/src"


# Expose Streamlit/Flask port (if needed)
EXPOSE 5100

# Start your app (Flask or Streamlit)
CMD ["python", "src/loan_eligibility/app.py"]
