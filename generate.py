
from pathlib import Path

import torch

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


CHECKPOINT_PATH = Path("checkpoints/lara_checkpoint.pt")
TOKENIZER_PATH = Path("lara_tokenizer.json")


class LaraGenerator:
    def __init__(self):
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                "Trained checkpoint not found. "
                "Run train.py first."
            )

        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(
                "Tokenizer not found. Run train.py first."
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = LaraTokenizer()
        self.tokenizer.load(TOKENIZER_PATH)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=True
        )

        config = LaraConfig(**checkpoint["config"])

        self.model = LaraModel(config).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.8
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        if temperature <= 0:
            raise ValueError("temperature must be positive")

        token_ids = self.tokenizer.encode(
            prompt,
            add_bos=True
        )

        if len(token_ids) > self.model.config.max_seq_len:
            raise ValueError("Prompt is too long")

        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device
        )

        for _ in range(max_new_tokens):
            input_ids = input_ids[
                :, -self.model.config.max_seq_len:
            ]

            output = self.model(input_ids=input_ids)

            logits = output["logits"][:, -1, :]

            logits = logits / temperature

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_id = next_token.item()

            if next_id == self.tokenizer.token_id("[EOS]"):
                break

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

        generated_ids = input_ids[0].tolist()

        return self.tokenizer.decode(generated_ids)


def main():
    generator = LaraGenerator()

    print("LARA 2.0")
    print("Введите текст. Для выхода напишите exit.")

    while True:
        prompt = input("\nВы: ").strip()

        if prompt.lower() in ("exit", "quit", "выход"):
            print("Лара завершает работу.")
            break

        if not prompt:
            continue

        try:
            answer = generator.generate(
                prompt,
                max_new_tokens=100
            )

            print("Лара:", answer)

        except Exception as error:
            print("Ошибка:", error)


if __name__ == "__main__":
    main()
