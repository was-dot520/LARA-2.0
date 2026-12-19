
import torch

from ai_model import LaraConfig, LaraModel


def main():
    print("=== LARA 2.0 MODEL TEST ===")

    config = LaraConfig(
        vocab_size=8000,
        d_model=256,
        n_layers=6,
        n_heads=8,
        max_seq_len=512
    )

    model = LaraModel(config)

    parameters = model.count_parameters()

    print(f"Параметров: {parameters:,}")

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (2, 32)
    )

    labels = input_ids.clone()

    output = model(
        input_ids,
        labels=labels
    )

    logits = output["logits"]
    loss = output["loss"]

    assert logits.shape == (2, 32, 8000)
    assert loss is not None
    assert torch.isfinite(loss)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001
    )

    optimizer.zero_grad()
    loss.backward()

    assert model.token_embedding.weight.grad is not None

    optimizer.step()

    print(f"Размер выходных данных: {logits.shape}")
    print(f"Ошибка обучения: {loss.item():.4f}")
    print("Обратное распространение: OK")
    print("Обновление весов: OK")
    print("LARA 2.0: TEST PASSED")


if __name__ == "__main__":
    main()
