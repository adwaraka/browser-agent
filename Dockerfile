FROM python:3.11

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN /usr/local/bin/python -m pip install --no-cache-dir -r requirements.txt && \
    /usr/local/bin/python -m playwright install --with-deps chromium

COPY agent.py .

ENTRYPOINT ["/usr/local/bin/python", "agent.py"]
