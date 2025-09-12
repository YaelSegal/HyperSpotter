from typing import Dict, List, Union


class CharTokenizer:
    """Tokenizer for character-level input.

    Args:
        tokens_path (str): Path to the file containing the vocabulary tokens.
        similar_tokens_path (str, optional): Path to the file containing similar tokens for each token in the vocabulary.

    Attributes:
        tokens_path (str): Path to the file containing the vocabulary tokens.
        vocab (Dict[str, int]): Vocabulary dictionary mapping tokens to token IDs.
        pad_token_id (int): Token ID for the padding token.
        similarity_dict (Dict[str, List[str]]): Dictionary mapping tokens to lists of similar tokens.
        ids2tokens (Dict[int, str]): Reverse vocabulary dictionary mapping token IDs to tokens.
    """

    def __init__(self, tokens_path: str, similar_tokens_path: Union[str, None] = None) -> None:
        self.tokens_path = tokens_path
        self.vocab = self.load_vocab(self.tokens_path)
        self.pad_token_id = self.vocab["[pad]"]
        self.similarity_dict = self.load_similar_tokens(similar_tokens_path)
        self.ids2tokens = {v: k for k, v in self.vocab.items()}

    def load_vocab(self, tokens_path: str) -> Dict[str, int]:
        """Load the vocabulary from a file.

        Args:
            tokens_path (str): Path to the file containing the vocabulary tokens.

        Returns:
            Dict[str, int]: Vocabulary dictionary mapping tokens to token IDs.
        """
        vocab = {}
        with open(tokens_path, "r") as f:
            lines = f.readlines()
            for idx, line in enumerate(lines):
                token = line.strip().lower()
                vocab[token] = int(idx)
        return vocab

    def load_similar_tokens(self, similar_tokens_path: Union[str, None]) -> Dict[str, List[str]]:
        """Load similar tokens from a file.

        Args:
            similar_tokens_path (str, optional): Path to the file containing similar tokens for each token in the vocabulary.

        Returns:
            Dict[str, List[str]]: Dictionary mapping tokens to lists of similar tokens.
        """

        print("Loading similar tokens")
        if similar_tokens_path is None:
            return {}
        similarity_dict = {}
        with open(similar_tokens_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                tokens = line.strip().split(" ")
                similarity_dict[tokens[0]] = tokens[1:]
        return similarity_dict

    def __call__(self, transcripts: List[str]) -> Dict[str, List[List[int]]]:
        """Tokenize transcripts into token IDs.

        Args:
            transcripts (List[str]): List of transcripts.

        Returns:
            Dict[str, List[List[int]]]: Dictionary containing the token IDs of the transcripts.
        """
        total_transcripts_ids = []
        for transcript in transcripts:
            current_transcript_ids = []
            for char in transcript:
                char = char.lower()
                if char == " ":  # Ignore spaces
                    char = "|"
                if char not in self.vocab:
                    raise ValueError(f"Char {char} not in vocab")
                current_transcript_ids.append(self.vocab[char])
            total_transcripts_ids.append(current_transcript_ids)
        return {"input_ids": total_transcripts_ids}

    def batch_decode(self, transcripts_ids: List[List[int]]) -> List[str]:
        """Decode token IDs into transcripts.

        Args:
            transcripts_ids (List[List[int]]): List of token ID sequences.

        Returns:
            List[str]: List of decoded transcripts.
        """
        transcripts = []
        for transcript_ids in transcripts_ids:
            transcript = ""
            for token_id in transcript_ids:
                if token_id == self.pad_token_id:
                    break
                token = self.ids2tokens[token_id]
                if token == "|":
                    token = " "
                transcript += token
            transcripts.append(transcript)
        return transcripts

    def get_similar_tokens(self, token: str) -> List[str]:
        """Get similar tokens for a given token.

        Args:
            token (str): Input token.

        Returns:
            List[str]: List of similar tokens.
        """
        if token in self.similarity_dict:
            return self.similarity_dict[token]
        else:
            return []


def tokenizer_factory(cfg):
    """Factory function for creating tokenizers.
    Args:
        cfg (Any): Configuration object.

    Returns:
        CharTokenizer: Instance of CharTokenizer.
    """
    if cfg.name == "char":
        similar_tokens_path = cfg.similar_tokens if hasattr(cfg, "similar_tokens") else None
        return CharTokenizer(tokens_path=cfg.tokens, similar_tokens_path=similar_tokens_path)
    else:
        raise ValueError('Possible tokenizer_name is "char"')
