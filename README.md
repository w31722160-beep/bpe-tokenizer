# bpe-tokenizer

By William Lovequist

A byte-pair encoding tokenizer, the idea behind how many language models split text.

Python 3.8+, no dependencies.

```bash
python3 demo.py
python3 -m unittest
```

## How it works
Start with raw bytes, then repeatedly merge the most frequent adjacent pair into a new token. Encoding replays the merges in the order they were learned. It favours clarity over speed.

## License

[MIT](LICENSE)
