from bpe import Tokenizer

text = "the cat sat on the mat. the rat sat on the cat. " * 4
tok = Tokenizer()
tok.train(text, vocab_size=280)
ids = tok.encode("the cat sat on the rat.")
print([tok.vocab[i].decode() for i in ids])
print(f"{len('the cat sat on the rat.')} bytes -> {len(ids)} tokens")
