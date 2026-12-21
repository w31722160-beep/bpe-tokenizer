"""Byte-pair encoding, the idea behind many language model tokenizers."""
from collections import Counter


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self):
        self.merges = {}  # (left, right) -> new id, in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text, vocab_size=300):
        self.__init__()
        ids = list(text.encode("utf-8"))
        for new_id in range(256, vocab_size):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            pair, count = pairs.most_common(1)[0]
            if count < 2:
                break
            ids = _merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for pair, new_id in self.merges.items():
            ids = _merge(ids, pair, new_id)
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
