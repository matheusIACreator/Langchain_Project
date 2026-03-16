"""
Language Detector — detecta o idioma real do usuário,
ignorando exemplos ou citações embutidas na mensagem.
"""

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
import re

# Seed para resultados determinísticos
DetectorFactory.seed = 42

# Mapa de código ISO -> nome legível para o prompt
LANGUAGE_NAMES = {
    "pt": "Portuguese",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "ko": "Korean",
    "ru": "Russian",
    "ar": "Arabic",
}

def _strip_quoted_examples(text: str) -> str:
    """
    Remove trechos entre aspas, backticks ou parênteses
    que provavelmente são exemplos citados pelo usuário.
    """
    # Remove conteúdo entre aspas duplas/simples
    text = re.sub(r'"[^"]{3,}"', '', text)
    text = re.sub(r"'[^']{3,}'", '', text)
    # Remove conteúdo entre backticks
    text = re.sub(r'`[^`]+`', '', text)
    # Remove conteúdo entre parênteses (ex: "like this (esempio in italiano)")
    text = re.sub(r'\([^)]{5,}\)', '', text)
    return text.strip()


def detect_user_language(text: str, fallback: str = "en") -> str:
    """
    Detecta o idioma real do usuário, removendo exemplos
    embutidos antes de detectar.

    Args:
        text: Mensagem do usuário
        fallback: Idioma padrão se detecção falhar

    Returns:
        Código ISO do idioma detectado (ex: "pt", "en", "es")
    """
    cleaned = _strip_quoted_examples(text)

    # Se ficou muito curto após limpeza, usa o texto original
    if len(cleaned.split()) < 3:
        cleaned = text

    try:
        lang_code = detect(cleaned)
        return lang_code
    except LangDetectException:
        return fallback


def get_language_name(lang_code: str) -> str:
    """Retorna o nome legível do idioma para uso no prompt."""
    return LANGUAGE_NAMES.get(lang_code, "English")