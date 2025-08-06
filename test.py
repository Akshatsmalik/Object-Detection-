import torch

print("CUDA Version:", torch.version.cuda)
print("Torch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    a = torch.randn(3, 3).cuda()
    print("Tensor on GPU:", a)
else:
    print("No GPU available")
