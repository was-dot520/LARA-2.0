
from ai_tokenizer import LaraTokenizer


def main():
    print("=== LARA TOKENIZER TEST ===")

    tokenizer = LaraTokenizer()

    training_texts = [
        "Привет! Я Лара.",
        "Я создаю собственный искусственный интеллект.",
        "Нейронные сети умеют обрабатывать текст.",
        "Космос состоит из звёзд, планет и галактик.",
        "Python используется для машинного обучения.",
    ] * 100

    tokenizer.tokenizer.train_from_iterator(
        training_texts,
        trainer=__import__(
            "tokenizers"
        ).trainers.BpeTrainer(
            vocab_size=1000,
            special_tokens=tokenizer.SPECIAL_TOKENS,
            initial_alphabet=__import__(
                "tokenizers"
            ).pre_tokenizers.ByteLevel.alphabet()
        )
    )

    original = "Привет! Я Лара. Учусь понимать русский язык."

    encoded = tokenizer.encode(
        original,
        add_bos=True,
        add_eos=True
    )

    decoded = tokenizer.decode(encoded)

    tokenizer.save("test_tokenizer.json")

    print("Исходный текст:", original)
    print("Количество токенов:", len(encoded))
    print("Восстановленный текст:", decoded)

    assert decoded == original
    assert tokenizer.get_vocab_size() <= 1000

    print("LARA TOKENIZER: TEST PASSED")


if __name__ == "__main__":
    main()
