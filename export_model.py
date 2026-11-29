from google.colab import files
import torch
if not globals().get("is_model_trained", False):
    raise RuntimeError("Run the final training cell with the dataset first.")
torch.save({"state_dict": {k: v.detach().cpu() for k,v in model.state_dict().items()}, "classes": base_dataset.classes}, "/content/crack_model.pth")
print(base_dataset.classes)
files.download("/content/crack_model.pth")
