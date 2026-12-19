
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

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
        "[USER] Привет!",
        "[ASSISTANT] Здравствуй! Я Лара."
    ] * 100

    trainer = BpeTrainer(
        vocab_size=1000,
        min_frequency=1,
        special_tokens=tokenizer.SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet()
    )

    tokenizer.tokenizer.train_from_iterator(
        training_texts,
        trainer=trainer
    )

    original = "Привет! Я Лара. Учусь понимать русский язык."

    encoded = tokenizer.encode(
        original,
        add_bos=True,
        add_eos=True
    )

    decoded = tokenizer.decode(encoded)

    assert decoded == original
    assert tokenizer.get_vocab_size() <= 1000

    # Check special tokens
    user_id = tokenizer.token_id("[USER]")
    assistant_id = tokenizer.token_id("[ASSISTANT]")

    assert user_id != assistant_id

    # Check dialogue encoding
    dialogue = "[USER] Привет! [ASSISTANT] Здравствуй!"

    dialogue_ids = tokenizer.encode(dialogue)

    assert len(dialogue_ids) > 2

    tokenizer.save("test_tokenizer.json")

    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("Encoded tokens:", len(encoded))
    print("Special tokens: PASSED")
    print("Dialogue encoding: PASSED")
    print("Text restoration: PASSED")
    print("LARA TOKENIZER: TEST PASSED")


if __name__ == "__main__":
    main()
