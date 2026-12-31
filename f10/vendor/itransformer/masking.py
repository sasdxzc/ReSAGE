import torch

class TriangularCausalMask:
    def __init__(self, batch_size, length, device="cpu"):
        shape = (batch_size, 1, length, length)
        with torch.no_grad():
            self._mask = torch.triu(
                torch.ones(shape, dtype=torch.bool), diagonal=1
            ).to(device)

    @property
    def mask(self):
        return self._mask
