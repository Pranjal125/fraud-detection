# Start from a lightweight Python base
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your code and model into the container
COPY src/ ./src/
COPY models/ ./models/

# The API uses port 8000
EXPOSE 8000

# Command to run when the container starts
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]