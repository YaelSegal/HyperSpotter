from transformers.models.whisper.english_normalizer import BasicTextNormalizer


def normalizer_factory(normalizer_name: str):
    """Factory function for creating text normalizers.
    Args:
        normalizer_name (str): Name of the normalizer to create.

    Returns:
        TextNormalizer: Instance of the specified text normalizer.

    Raises:
        ValueError: If an invalid normalizer_name is provided.
    """
    if normalizer_name == "base":
        return BasicTextNormalizer()
    else:
        raise ValueError('Possible normalizer_name is "base"')
