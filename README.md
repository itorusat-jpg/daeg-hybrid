# DAEG HYBRID
Drop-in замена Adam с φ-модуляцией градиента. Уровень 1 — Механика.
Copyright 2026 Павлов Кирилл Леонидович

## Использование
```python
from daeg import AdamWithDAEGModulation

optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    print(optimizer.g_daeg)  # скаляр модуляции (0, 1]
```

## Тесты
```bash
pip install pytest torch numpy
pytest tests/
```
