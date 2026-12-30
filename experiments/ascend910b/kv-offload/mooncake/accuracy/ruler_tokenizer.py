"""Tokenizer interface used only inside the isolated RULER generator directory."""
from transformers import PreTrainedTokenizerFast


class Counter:
    def __init__(self, path):
        self.encoder = PreTrainedTokenizerFast(tokenizer_file=path)

    def text_to_tokens(self, text):
        return self.encoder.encode(text, add_special_tokens=False)


def select_tokenizer(kind, path):
    return Counter(path)
