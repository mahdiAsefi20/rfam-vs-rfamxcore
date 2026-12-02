import copy

import torch

from trainer.ema import ModelEMA


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.register_buffer("counter", torch.tensor(3))


def test_ema_update_uses_warmup_decay():
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.999)
    model.weight.data = torch.tensor([3.0, 4.0])
    model.counter.fill_(9)
    ema.update(model)

    # updates=1 -> decay = min(0.999, 2/11); ema = decay*old + (1-decay)*new
    expected_decay = 2.0 / 11.0
    alpha = 1.0 - expected_decay
    assert torch.allclose(ema.ema.weight, torch.tensor([
        1.0 + alpha * 2.0,
        2.0 + alpha * 2.0,
    ]))
    assert ema.ema.counter.item() == 9
    assert ema.updates == 1


def test_ema_state_round_trip_and_copy_to_model():
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.9)
    model.weight.data = torch.tensor([5.0, 5.0])
    ema.update(model)

    state = copy.deepcopy(ema.state_dict())
    other = ModelEMA(_TinyModel(), decay=0.9)
    other.load_state_dict(state)
    assert torch.allclose(other.ema.weight, ema.ema.weight)

    target = _TinyModel()
    other.copy_to(target)
    assert torch.allclose(target.weight, ema.ema.weight)
