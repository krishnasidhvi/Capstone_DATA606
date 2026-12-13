# Number plate reader: public page, JSON API and traffic desk.
#   docker build -t plate-reader .
#   docker run -p 8000:8000 -e SECRET_KEY=... -v plate-data:/app/instance plate-reader
# For HTTPS on a real domain use deploy/docker-compose.yml.
FROM python:3.12-slim

# OpenCV (pulled in by ultralytics) needs these system libraries.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image about 2 GB smaller; drop the index URL on a GPU host.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home plates
COPY --chown=plates . .
RUN mkdir -p instance && chown plates instance
USER plates
# Download the plate readers (into this user's ~/.cache) and the vehicle model
# at build time, so the container needs no internet access when it runs.
RUN python -c "import app; [app.get_plate_reader(m) for m in [app.app.config['PLATE_OCR_MODEL'], *app.app.config['PLATE_OCR_CHECK_MODELS']]]; app.get_vehicle_model()"
VOLUME /app/instance
EXPOSE 8000
# One worker keeps memory low (each loads the models) and the in-memory rate
# limit exact; threads serve requests in parallel.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "180", "app:app"]
