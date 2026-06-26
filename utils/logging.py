"""
Système de logging structuré pour l'application.
"""
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Configure le logging avec sortie console + fichier.
    
    Args:
        level: Niveau de log (DEBUG, INFO, WARNING, ERROR)
    
    Returns:
        Logger configuré
    """
    logger = logging.getLogger("cnc_crisis")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Éviter les doublons de handlers
    if logger.handlers:
        return logger
    
    # Format: [TIMESTAMP] LEVEL [module] message
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Handler console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Handler fichier
    log_file = LOG_DIR / f"cnc_crisis_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# Logger global
logger = setup_logging()


def log_llm_call(agent_name: str, input_preview: str, duration: float) -> None:
    """Log un appel LLM."""
    logger.info(
        "LLM Call | Agent: %s | Input: %.100s... | Duration: %.2fs",
        agent_name, input_preview, duration
    )


def log_llm_response(agent_name: str, response_preview: str, cost: float) -> None:
    """Log la réponse d'un LLM."""
    logger.info(
        "LLM Response | Agent: %s | Output: %.200s... | Cost: $%.4f",
        agent_name, response_preview, cost
    )


def log_cache_hit(cache_type: str, key: str) -> None:
    """Log un cache hit."""
    logger.debug("Cache HIT | Type: %s | Key: %.50s", cache_type, key)


def log_cache_miss(cache_type: str, key: str) -> None:
    """Log un cache miss."""
    logger.debug("Cache MISS | Type: %s | Key: %.50s", cache_type, key)


def log_error(component: str, error: Exception, context: Optional[dict] = None) -> None:
    """Log une erreur avec contexte."""
    context_str = f" | Context: {context}" if context else ""
    logger.error(
        "ERROR | Component: %s | Error: %s%s",
        component, str(error), context_str
    )