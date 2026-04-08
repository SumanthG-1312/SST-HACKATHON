FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Set environment variables if needed
ENV PYTHONUNBUFFERED=1

# Port 7860 is standard for Hugging Face Spaces
EXPOSE 7860

# The command to run when the container starts
CMD ["streamlit", "run", "app.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
