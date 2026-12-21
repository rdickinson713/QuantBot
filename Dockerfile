FROM python:3.11-slim

WORKDIR /app

COPY trading_lab/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY trading_lab/ .

ENV PYTHONUNBUFFERED=1
ENV DATA_DIR=/data

CMD ["python", "-u", "bot.py"]
