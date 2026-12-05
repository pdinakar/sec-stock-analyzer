# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set environment variables to optimize Python behavior in Docker
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# Copy dependency file first to leverage Docker caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container
COPY . .

# Expose the port Gradio normally runs on (7860 by default)
EXPOSE 7860

# Define environment variable for Gradio to listen on all interfaces
ENV GRADIO_SERVER_NAME="0.0.0.0"

# Command to run the dashboard application
CMD ["python", "dashboard/app.py"]
