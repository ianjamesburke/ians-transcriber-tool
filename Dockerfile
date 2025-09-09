# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Prevents Python from writing pyc files to disc (equivalent to python -B)
ENV PYTHONDONTWRITEBYTECODE 1
# Ensures Python output is sent straight to terminal (useful for logs)
ENV PYTHONUNBUFFERED 1

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory in the container
WORKDIR /app

# Copy the current directory contents into the container at /app
COPY . /app

# Install any needed packages specified in requirements.txt
RUN uv pip install --no-cache-dir --system -r requirements.txt

# Make port 6969 available to the world outside this container
EXPOSE 8080

# This CMD starts the main web application.
# For multi-process deployments (e.g., web + worker),
# refer to the `fly.toml` configuration file which defines multiple [processes].
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
