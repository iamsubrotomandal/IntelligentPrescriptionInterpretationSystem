from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

# Set device to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load TrOCR processor and model once
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten').to(device)

def recognize_with_trocr(image_path):
    image = Image.open(image_path).convert("RGB")
    # Open image and move to device
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # TrOCR does not provide a probability, so we return 1.0 as a placeholder
    return generated_text, 1.0
