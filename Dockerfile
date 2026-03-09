FROM python:3.10-slim

# Install system dependencies required by OpenCV and MediaPipe
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy the requirements file and install dependencies
COPY rppg_app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create the expected package structure
COPY rppg_app /app/rppg_app

# Expose the API and Web port
EXPOSE 8000

# Run the Uvicorn server
CMD ["python", "-m", "uvicorn", "rppg_app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
