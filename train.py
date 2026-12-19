
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset, DataLoader

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


# ==========================================
# LARA 2.0 — TRAINING CONFIGURATION
# ==========================================

DATA_FILE = Path("dataset.txt")
TOKENIZER_FILE = Path("lara_tokenizer.json")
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
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return torch.tensor(
            self.sequences[index],
            dtype=torch.long
        )


def load_dataset(tokenizer):
    if not DATA_FILE.is_file():
        raise FileNotFoundError(DATA_FILE)

    text = DATA_FILE.read_text(
        encoding="utf-8"
    )

    if not text.strip():
        raise ValueError("Dataset is empty")

    token_ids = tokenizer.encode(text)

    if len(token_ids) < 3:
        raise ValueError(
            "Not enough training tokens"
        )

    sequences = []

    for start in range(
        0,
        len(token_ids) - 1,
        SEQUENCE_LENGTH
    ):
        chunk = token_ids[
            start:start + SEQUENCE_LENGTH + 1
        ]

        if len(chunk) >= 3:
            sequences.append(chunk)

    if not sequences:
        raise ValueError(
            "No training sequences created"
        )

    return sequences


# ==========================================
# BATCH PROCESSING
# ==========================================

def create_batch(batch, pad_id):
    max_length = max(
        len(item) for item in batch
    )

    inputs = torch.full(
        (len(batch), max_length - 1),
        pad_id,
        dtype=torch.long
    )

    labels = torch.full(
        (len(batch), max_length - 1),
        -100,
        dtype=torch.long
    )

    attention_mask = torch.zeros(
        (len(batch), max_length - 1),
        dtype=torch.bool
    )

    for index, sequence in enumerate(batch):
        length = len(sequence) - 1

        inputs[index, :length] = sequence[:-1]
        labels[index, :length] = sequence[1:]

        attention_mask[index, :length] = True

    return inputs, labels, attention_mask


# ==========================================
# CHECKPOINT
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

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "config": model.config.__dict__,
    }

    torch.save(
        checkpoint,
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

    print("================================")
    print("LARA 2.0 TRAINING")
    print("================================")
    print("Device:", device)

    # Load or train tokenizer

    tokenizer = LaraTokenizer()

    if TOKENIZER_FILE.exists():
        print("Loading tokenizer...")
        tokenizer.load(TOKENIZER_FILE)
    else:
        print("Training tokenizer...")

        tokenizer.train(
            [DATA_FILE],
            vocab_size=VOCAB_SIZE
        )

        tokenizer.save(TOKENIZER_FILE)

    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_id("[PAD]")

    print("Vocabulary size:", vocab_size)

    # Prepare dataset

    sequences = load_dataset(tokenizer)

    dataset = LaraDataset(sequences)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: create_batch(
            batch,
            pad_id
        )
    )

    print("Training sequences:", len(dataset))

    # Create model

    config = LaraConfig(
        vocab_size=vocab_size,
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

    # Training loop

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        steps = 0

        for inputs, labels, attention_mask in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            if inputs.size(1) > config.max_seq_len:
                raise ValueError(
                    "Sequence exceeds max_seq_len"
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model(
                input_ids=inputs,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = output["loss"]

            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(
                    "Invalid training loss"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()
            steps += 1

        if steps == 0:
            raise RuntimeError(
                "No training steps were completed"
            )

        average_loss = total_loss / steps

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            average_loss
        )

    tokenizer.save(TOKENIZER_FILE)

    print("================================")
    print("TRAINING COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
