FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Apply available updates to installed OS packages
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Install Python packaging tools and precompiled dependencies
COPY requirements.txt .

RUN python -m pip install --no-cache-dir --only-binary=:all: \
    setuptools==81.0.0 wheel==0.46.3 \
    && python -m pip install --no-cache-dir --only-binary=:all: \
    -r requirements.txt gunicorn==27.0.1 \
    && python -m pip check

# Copy application code
COPY . .

# Run migrations to initialize the SQLite database
RUN python manage.py migrate --noinput

EXPOSE 8000

CMD ["gunicorn", "HeatmapBackend.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "4", \
     "--timeout", "300", \
     "--max-requests", "1000"]
