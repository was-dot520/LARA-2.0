
from pathlib import Path

import torch

from ai_model import LaraConfig, LaraModel
from ai_tokenizer import LaraTokenizer


CHECKPOINT_PATH = Path("checkpoints/lara_checkpoint.pt")
TOKENIZER_PATH = Path("lara_tokenizer.json")

MAX_NEW_TOKENS = 100
TEMPERATURE = 0.8
TOP_K = 40


def load_lara():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Не найден checkpoints/lara_checkpoint.pt")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError("Не найден lara_tokenizer.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Загружаю токенизатор...")

    tokenizer = LaraTokenizer()
    result = tokenizer.load(str(TOKENIZER_PATH))

    if result is not None:
        tokenizer = result

    print("Загружаю обученную Лару...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    config = LaraConfig(**checkpoint["config"])
    model = LaraModel(config)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Лара успешно загружена!")

    return model, tokenizer, device


def generate_answer(model, tokenizer, device, conversation):
    input_ids = conversation.copy()

    max_length = model.config.max_seq_len

    input_ids = input_ids[-max_length:]

    for _ in range(MAX_NEW_TOKENS):
        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device
        )

        attention_mask = torch.ones_like(input_tensor)

        with torch.no_grad():
            output = model(
                input_ids=input_tensor,
                attention_mask=attention_mask
            )

        logits = output["logits"][0, -1, :]
        logits = logits / TEMPERATURE

        if TOP_K > 0:
            values, _ = torch.topk(
                logits,
                min(TOP_K, logits.size(-1))
            )
            threshold = values[-1]
            logits[logits < threshold] = float("-inf")

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        ).item()

        eos_id = tokenizer.token_id("[EOS]")

        if next_token == eos_id:
            break

        input_ids.append(next_token)

        if len(input_ids) >= max_length:
            break

    new_tokens = input_ids[len(conversation):]

    return tokenizer.decode(new_tokens), input_ids


def main():
    print("================================")
    print("          LARA 2.0")
    print("================================")

    model, tokenizer, device = load_lara()

    bos_id = tokenizer.token_id("[BOS]")
    user_id = tokenizer.token_id("[USER]")
    assistant_id = tokenizer.token_id("[ASSISTANT]")

    conversation = [bos_id]

    print()
    print("Лара готова к общению!")
    print("Напиши 'выход', чтобы закончить.")
    print()

    while True:
        user_text = input("Ты: ").strip()

        if not user_text:
            continue

        if user_text.lower() in ["выход", "exit", "quit"]:
            print("Лара: До встречи!")
            break

        user_tokens = tokenizer.encode(user_text)

        conversation.append(user_id)
        conversation.extend(user_tokens)
        conversation.append(assistant_id)

        answer, updated_conversation = generate_answer(
            model,
            tokenizer,
            device,
            conversation
        )

        conversation = updated_conversation

        print()
        print("Лара:", answer.strip())
        print()


if __name__ == "__main__":
    main()
