from tokenizers import Tokenizer



class toknizer:
    def __init__(self):
        self.tokenizer = Tokenizer.from_pretrained("gpt2")

    def tokenize(self, text):
        return self.tokenizer.encode(text).ids

    def detokenize(self, token_ids):
        return self.tokenizer.decode(token_ids)