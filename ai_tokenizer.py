
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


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
            BPE(unk_token="[UNK]")
        )

        self.tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = ByteLevelDecoder()

    def train(
        self,
        files,
        vocab_size=8000,
        min_frequency=2
    ):
        files = [
            str(Path(file))
            for file in files
        ]

        for file in files:
            if not Path(file).is_file():
                raise FileNotFoundError(
                    f"Training file not found: {file}"
                )

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=True
        )

        self.tokenizer.train(
            files=files,
            trainer=trainer
        )

        return self.tokenizer.get_vocab_size()

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):
        encoded = self.tokenizer.encode(text)

        ids = encoded.ids

        if add_bos:
            ids.insert(
                0,
                self.token_id("[BOS]")
            )

        if add_eos:
            ids.append(
                self.token_id("[EOS]")
            )

        return ids

    def decode(self, token_ids):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    def token_id(self, token):
        token_id = self.tokenizer.token_to_id(token)

        if token_id is None:
            raise ValueError(
                f"Unknown special token: {token}"
            )

        return token_id

    def save(self, path="lara_tokenizer.json"):
        self.tokenizer.save(str(path))

    def load(self, path="lara_tokenizer.json"):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

        self.tokenizer = Tokenizer.from_file(
            str(path)
        )

        return self

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()
