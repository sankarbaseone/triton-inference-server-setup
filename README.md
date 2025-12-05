# Triton Inference Server Setup

This project demonstrates how to set up NVIDIA Triton Inference Server with a Python backend model.

## Prerequisites

- Docker
- Docker Compose
- Python 3.8+

## Quick Start

1.  **Start the Triton Server:**

    ```bash
    docker-compose up -d
    ```

    Wait for the server to be ready. You can check the logs:

    ```bash
    docker-compose logs -f
    ```

    Look for "Started HTTPService at 0.0.0.0:8000".

2.  **Install Client Dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Inference Client:**

    ```bash
    python client.py
    ```

    You should see output indicating successful inference, e.g., `0 + 10 = 10`, `1 + 11 = 12`, etc.

## Model Repository

The `model_repository` directory contains the model configurations and scripts.
- `simple_add`: A simple Python backend model that adds two input tensors.
