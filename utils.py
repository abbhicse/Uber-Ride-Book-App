# utils.py
import os
import logging
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
import yaml

# -------------------------
# Logger Utility
# -------------------------

def setup_logger(name="uber_logger", log_file="logs/app.log", level=logging.INFO):
    """
    Sets up a logger with file rotation and console output.
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter('%(asctime)s — %(levelname)s — %(message)s')

    # File handler
    file_handler = RotatingFileHandler(log_file, maxBytes=1000000, backupCount=3)
    file_handler.setFormatter(formatter)

    # Stream (console) handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    # Avoid duplicate logs
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    return logger


# -------------------------
# Config Loader Utility
# -------------------------

def load_env(env_path=".env"):
    """
    Loads environment variables from .env file.
    """
    load_dotenv(env_path)


def load_yaml_config(file_path: str) -> dict:
    """
    Loads configuration from a YAML file.
    """
    with open(file_path, "r") as f:
        config = yaml.safe_load(f)
    return config
