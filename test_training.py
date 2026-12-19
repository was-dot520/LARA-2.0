
import tempfile
from pathlib import Path

import torch

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer
from train import create_batch


def main():
    torch.manual_seed(42)

    print("LARA 2.0 TRAINING TEST")

    # Create temporary training corpus
    with tempfile.TemporaryDirectory() as temp_dir:
        corpus_path = Path(temp_dir) / "dataset.txt"

        corpus_path.write_text(
            (
                "Привет! Меня зовут Лара. "
                "Я изучаю русский язык. "
                "Я учусь понимать вопросы и отвечать на них. "
            ) * 100,
            encoding="utf-8"
        )

        tokenizer = LaraTokenizer()

        tokenizer.train(
            [corpus_path],
            vocab_size=1000,
            min_frequency=1
        )

        # Encode text
        token_ids = tokenizer.encode(
            "Привет! Меня зовут Лара."
        )

        assert len(token_ids) >= 2

        # Create model
        config = LaraConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=64,
            n_layers=2,
            n_heads=4,
            max_seq_len=128,
            dropout=0.0
        )

        model = LaraModel(config)

        # Create batch
        pad_id = tokenizer.token_id("[PAD]")

        sequences = [
            token_ids + [tokenizer.token_id("[EOS]")],
            token_ids[:max(2, len(token_ids) // 2)]
            + [tokenizer.token_id("[EOS]")]
        ]

        inputs, labels, attention_mask = create_batch(
            [
                torch.tensor(item, dtype=torch.long)
                for item in sequences
            ],
            pad_id
        )

        # Save initial weights
        initial_weights = (
            model.token_embedding.weight.detach().clone()
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001
        )

        # One training step
        model.train()
        optimizer.zero_grad(set_to_none=True)

        output = model(
            input_ids=inputs,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = output["loss"]

        assert loss is not None
        assert torch.isfinite(loss)

        loss.backward()

        assert (
            model.token_embedding.weight.grad is not None
        )

        optimizer.step()

        # Verify that weights changed
        assert not torch.equal(
            initial_weights,
            model.token_embedding.weight
        )

        print("Initial loss:", round(loss.item(), 4))
        print("Training step: PASSED")
        print("Weight update: PASSED")
        print("ALL TRAINING TESTS PASSED")


if __name__ == "__main__":
    main()
