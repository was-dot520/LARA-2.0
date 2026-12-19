
from pathlib import Path

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
)


class LaraTokenizer:
    SPECIAL_TOKENS = [
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]",
        "[USER]",
        "[ASSISTANT]",
        "[SYSTEM]",
    ]

    def __init__(self):
        self.tokenizer = Tokenizer(
            models.BPE(unk_token="[UNK]")
        )

        self.tokenizer.pre_tokenizer = (
            pre_tokenizers.ByteLevel(
                add_prefix_space=False
            )
        )

        self.tokenizer.decoder = (
            decoders.ByteLevel()
        )

    def train(
        self,
        files,
        vocab_size=8000,
        min_frequency=2
    ):
        files = [str(Path(file)) for file in files]

        for file in files:
            if not Path(file).is_file():
                raise FileNotFoundError(
                    f"Training file not found: {file}"
                )

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=(
                pre_tokenizers.ByteLevel.alphabet()
            ),
            show_progress=True,
        )

        self.tokenizer.train(
            files=files,
            trainer=trainer
        )

        return self.get_vocab_size()

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):
        ids = self.tokenizer.encode(text).ids

        if add_bos:
            ids.insert(0, self.token_id("[BOS]"))

        if add_eos:
            ids.append(self.token_id("[EOS]"))

        return ids

    def decode(self, token_ids):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    def token_id(self, token):
        result = self.tokenizer.token_to_id(token)

        if result is None:
            raise ValueError(
                f"Unknown special token: {token}"
            )

        return result

    def save(self, path="lara_tokenizer.json"):
        self.tokenizer.save(str(path))

    def load(self, path="lara_tokenizer.json"):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

        self.tokenizer = Tokenizer.from_file(str(path))
        return self

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()
