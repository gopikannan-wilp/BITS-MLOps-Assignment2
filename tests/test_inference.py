import torch
from app.main import SimpleCNN

def test_model_output_shape():
    model=SimpleCNN(); out=model(torch.randn(1,3,224,224))
    assert tuple(out.shape)==(1,2)
