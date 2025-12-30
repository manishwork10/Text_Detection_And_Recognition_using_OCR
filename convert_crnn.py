import torch
import sys
import os

# Add the crnn.pytorch directory to the path so we can import the model
sys.path.append('./crnn.pytorch')

# Import the CRNN model
from models.crnn import CRNN

# Create the model with the same parameters as in the text detection script
model = CRNN(32, 1, 37, 256)

# Load the pretrained weights
model.load_state_dict(torch.load('crnn.pth', map_location='cpu', weights_only=False))

# Set the model to evaluation mode
model.eval()

# Create dummy input with the expected shape: (batch_size=1, channels=1, height=32, width=100)
dummy_input = torch.randn(1, 1, 32, 100)

# Export to ONNX format using tracing
with torch.no_grad():
    torch.onnx.export(
        model,
        dummy_input,
        "crnn.onnx",
        verbose=True,
        input_names=['input'],
        output_names=['output'],
        opset_version=18,
        export_params=True,
        training=torch.onnx.TrainingMode.EVAL
    )

print("CRNN model successfully converted to ONNX format!")