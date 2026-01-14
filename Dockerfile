# Minimal Dockerfile to run the Streamlit app
FROM python:3.12-slim

# Create app dir
WORKDIR /app

# Install system deps for building wheels if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . /app

# Expose port and default env
ENV PORT=8502
ENV STREAMLIT_SERVER_PORT=${PORT}
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

EXPOSE ${PORT}

CMD ["streamlit", "run", "src/streamlit_app.py", "--server.port", "${PORT}", "--server.address", "0.0.0.0"]