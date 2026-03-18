import torch
from diffusers import StableDiffusionPipeline
import gradio as gr

# -------------------------------
# 🎨 CUSTOM CSS (ADD HERE)
# -------------------------------
custom_css = """
body {
    background: linear-gradient(to right, #667eea, #764ba2);
}
h1, h3 {
    color: black;
    text-align: center;
}
button {
    background-color: #ff4b2b !important;
    color: white !important;
    border-radius: 10px !important;
    font-size: 16px !important;
}
"""

# -------------------------------
# ⚙️ DEVICE SETUP
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# 🔥 FAST MODEL (Best for VS Code)
model_id = "stabilityai/sd-turbo"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)

pipe = pipe.to(device)
pipe.enable_attention_slicing()

# -------------------------------
# 📋 OPTIONS (YOUR LIST ✅)
# -------------------------------
room_options = [
    "Living Room",
    "Bedroom",
    "Kitchen",
    "Bathroom",
    "Office",
    "Dining Room",
    "Study Room",
    "Kids Room",
    "Luxury Hall",
    "Studio Apartment"
]

style_options = [
    "Modern",
    "Minimalist",
    "Luxury",
    "Vintage",
    "Industrial",
    "Scandinavian"
]

size_options = ["Small", "Medium", "Large"]
lighting_options = ["Bright", "Warm", "Natural"]

# -------------------------------
# 🧠 GENERATE FUNCTION
# -------------------------------
def generate_design(room, style, size, lighting):
    if not room or not style:
        return None

    prompt = f"{style} {room}, {size}, {lighting}, interior design, realistic"

    image = pipe(
        prompt,
        num_inference_steps=5,   # ⚡ fast
        guidance_scale=0
    ).images[0]

    return image

# -------------------------------
# 🖥️ UI DESIGN
# -------------------------------
with gr.Blocks() as demo:
    gr.Markdown("# 🏠 AI Interior Design Generator")
    gr.Markdown("### Create beautiful room designs using Generative AI ✨")

    with gr.Row():
        room = gr.Dropdown(room_options, label="Room Type")
        style = gr.Dropdown(style_options, label="Style")

    with gr.Row():
        size = gr.Dropdown(size_options, label="Room Size")
        lighting = gr.Dropdown(lighting_options, label="Lighting")

    btn = gr.Button("✨ Generate Design")

    output = gr.Image(label="Generated Design")

    btn.click(
        fn=generate_design,
        inputs=[room, style, size, lighting],
        outputs=output
    )

# -------------------------------
# 🚀 LAUNCH APP (IMPORTANT)
# -------------------------------
demo.launch(share=True, css=custom_css)