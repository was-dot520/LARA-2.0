
from pathlib import Path

import torch

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


def main():
    print("=== LARA 2.0 CHAT TEST ===")

    checkpoint_path = Path("checkpoints/lara_checkpoint.pt")
    tokenizer_path = Path("lara_tokenizer.json")

    assert checkpoint_path.exists(), "Checkpoint not found!"
    assert tokenizer_path.exists(), "Tokenizer not found!"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading tokenizer...")

    tokenizer = LaraTokenizer()
    tokenizer.load(str(tokenizer_path))

    print("Loading checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    config = LaraConfig(**checkpoint["config"])
    model = LaraModel(config)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Model loaded successfully!")

    prompt = "Привет! Как тебя зовут?"

    input_ids = [
        tokenizer.token_id("[BOS]"),
        tokenizer.token_id("[USER]"),
        *tokenizer.encode(prompt),
        tokenizer.token_id("[ASSISTANT]")
    ]

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.ones_like(input_tensor)

    print("Generating answer...")

    with torch.no_grad():
        output = model(
            input_ids=input_tensor,
            attention_mask=attention_mask
        )

    logits = output["logits"][0, -1, :]
    next_token = torch.argmax(logits).item()

    answer = tokenizer.decode([next_token])

    print()
    print("LARA:", answer)
    print()
    print("=== TEST COMPLETED ===")


if __name__ == "__main__":
    main()
