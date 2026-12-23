
from pathlib import Path
import random
import shutil

import torch
from torch.utils.data import Dataset, DataLoader

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


# ==========================================
# LARA 2.0 — LEARNING SYSTEM 1.0
# ==========================================

DATA_FILE = Path("dataset.txt")
LEARNING_DATA_FILE = Path("learning_data.txt")

TOKENIZER_FILE = Path("lara_tokenizer.json")
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_FILE = CHECKPOINT_DIR / "lara_checkpoint.pt"
BACKUP_FILE = CHECKPOINT_DIR / "lara_checkpoint_previous.pt"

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


def load_dataset(tokenizer, sequence_length):

    texts = []

    for file in [DATA_FILE, LEARNING_DATA_FILE]:

        if file.is_file():
            content = file.read_text(encoding="utf-8")

            if content.strip():
                texts.append(content)

    if not texts:
        raise ValueError("No training data found")

    text = "\n\n".join(texts)
    token_ids = tokenizer.encode(text)

    if len(token_ids) < 3:
        raise ValueError("Not enough training tokens")

    sequences = []

    for start in range(
        0,
        len(token_ids) - 1,
        sequence_length
    ):
        chunk = token_ids[
            start:start + sequence_length + 1
        ]

        if len(chunk) >= 3:
            sequences.append(chunk)

    if not sequences:
        raise ValueError("No training sequences created")

    return sequences


# ==========================================
# BATCH PROCESSING
# ==========================================

def create_batch(batch, pad_id):

    max_length = max(len(item) for item in batch)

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

def save_checkpoint(model, optimizer, epoch, loss):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if CHECKPOINT_FILE.exists():
        shutil.copy2(
            CHECKPOINT_FILE,
            BACKUP_FILE
        )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "config": model.config.__dict__,
    }

    temporary_file = CHECKPOINT_DIR / "lara_checkpoint.tmp"

    torch.save(checkpoint, temporary_file)
    temporary_file.replace(CHECKPOINT_FILE)

    print("Checkpoint saved:", CHECKPOINT_FILE)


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
    print("LARA 2.0 LEARNING SYSTEM")
    print("================================")

    print("Device:", device)

    # TOKENIZER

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

    print("Vocabulary:", vocab_size)

    # CHECKPOINT

    checkpoint = None

    if CHECKPOINT_FILE.exists():

        print("Loading previous LARA model...")

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=device,
            weights_only=False
        )

        config = LaraConfig(**checkpoint["config"])

        if config.vocab_size != vocab_size:
            raise ValueError(
                "Tokenizer vocabulary does not match checkpoint"
            )

    else:

        print("Creating new LARA model...")

        config = LaraConfig(
            vocab_size=vocab_size,
            max_seq_len=SEQUENCE_LENGTH
        )

    # DATASET

    sequences = load_dataset(
        tokenizer,
        config.max_seq_len
    )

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

    # MODEL

    model = LaraModel(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_epoch = 0

    if checkpoint is not None:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if "optimizer_state_dict" in checkpoint:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        start_epoch = checkpoint.get("epoch", 0)

        print("Previous epoch:", start_epoch)

    print("Parameters:", model.count_parameters())

    # TRAINING LOOP

    for local_epoch in range(1, EPOCHS + 1):

        epoch = start_epoch + local_epoch

        model.train()

        total_loss = 0.0
        steps = 0

        for inputs, labels, attention_mask in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            output = model(
                input_ids=inputs,
                attention_mask=attention_mask,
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

        if steps == 0:
            raise RuntimeError("No training steps completed")

        average_loss = total_loss / steps

        print(
            f"Epoch {epoch} "
            f"| Loss: {average_loss:.4f}"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            average_loss
        )

    tokenizer.save(TOKENIZER_FILE)

    print("================================")
    print("LARA LEARNING COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
