
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


# ==========================================
# LARA 2.0 — TRAINING CONFIGURATION
# ==========================================

DATA_FILE = "dataset.txt"
TOKENIZER_FILE = "lara_tokenizer.json"
CHECKPOINT_DIR = Path("checkpoints")

BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 0.0001
SEQUENCE_LENGTH = 128

VOCAB_SIZE = 8000


# ==========================================
# DATASET
# ==========================================

class LaraDataset(Dataset):
    def __init__(self, token_sequences):
        self.sequences = token_sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]

        return torch.tensor(
            sequence,
            dtype=torch.long
        )


def load_dataset(tokenizer):
    path = Path(DATA_FILE)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Dataset is empty")

    token_ids = tokenizer.encode(text)

    if len(token_ids) < 2:
        raise ValueError("Not enough tokens")

    sequences = []

    for start in range(
        0,
        len(token_ids) - 1,
        SEQUENCE_LENGTH
    ):
        chunk = token_ids[
            start:start + SEQUENCE_LENGTH + 1
        ]

        if len(chunk) >= 2:
            sequences.append(chunk)

    return sequences


# ==========================================
# SAVE CHECKPOINT
# ==========================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss
):
    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "config": model.config.__dict__,
        },
        CHECKPOINT_DIR / "lara_checkpoint.pt"
    )


# ==========================================
# TRAINING
# ==========================================

def main():
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("LARA 2.0 training")
    print("Device:", device)

    tokenizer = LaraTokenizer()

    if not Path(TOKENIZER_FILE).exists():
        print("Training tokenizer...")

        tokenizer.train(
            [DATA_FILE],
            vocab_size=VOCAB_SIZE
        )

        tokenizer.save(TOKENIZER_FILE)
    else:
        tokenizer.load(TOKENIZER_FILE)

    actual_vocab_size = tokenizer.get_vocab_size()

    sequences = load_dataset(tokenizer)

    dataset = LaraDataset(sequences)

    def collate_fn(batch):
        max_length = max(len(item) for item in batch)

        inputs = torch.full(
            (len(batch), max_length - 1),
            tokenizer.token_id("[PAD]"),
            dtype=torch.long
        )

        labels = torch.full(
            (len(batch), max_length - 1),
            -100,
            dtype=torch.long
        )

        for index, sequence in enumerate(batch):
            inputs[index, :len(sequence) - 1] = sequence[:-1]
            labels[index, :len(sequence) - 1] = sequence[1:]

        return inputs, labels

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    config = LaraConfig(
        vocab_size=actual_vocab_size,
        max_seq_len=SEQUENCE_LENGTH
    )

    model = LaraModel(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(
        "Parameters:",
        model.count_parameters()
    )

    print(
        "Training sequences:",
        len(dataset)
    )

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        steps = 0

        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            output = model(
                input_ids,
                labels=labels
            )

            loss = output["loss"]

            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Invalid training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()
            steps += 1

        average_loss = total_loss / max(steps, 1)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"Loss: {average_loss:.4f}"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            average_loss
        )

    tokenizer.save(TOKENIZER_FILE)

    print("Training completed!")


if __name__ == "__main__":
    main()
