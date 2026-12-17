from pathlib import Path
from datetime import datetime
import openvino
import openvino_genai as ov_genai
from PIL import Image

MODEL = Path(r"models\stable-diffusion-v1-5-int8-ov")
PROMPT = "a beautiful futuristic city at night, realistic, cinematic lighting"

print("OpenVINO:", openvino.__version__)
print("Model:", MODEL.resolve())

if not MODEL.exists():
    raise FileNotFoundError(f"Model folder not found: {MODEL.resolve()}")

if not (MODEL / "model_index.json").exists():
    raise FileNotFoundError("model_index.json is missing")

print("Loading Stable Diffusion model on CPU...")
pipe = ov_genai.Text2ImagePipeline(str(MODEL), "CPU")

print("Generating 512x512 image...")
image_tensor = pipe.generate(
    PROMPT,
    width=512,
    height=512,
    num_images_per_prompt=1,
    num_inference_steps=5,
    rng_seed=42,
)

# IMPORTANT:
# OpenVINO GenAI returns an ov.Tensor.
# The official API exposes the NumPy image data through .data.
# Do NOT use np.asarray(image_tensor), because that produces
# a 0-dimensional object array in this case.
print("Tensor shape:", image_tensor.shape)

output = Path(
    "test_image_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".png"
)

image = Image.fromarray(image_tensor.data[0])
image.save(output)

print("SUCCESS!")
print("Image saved to:", output.resolve())