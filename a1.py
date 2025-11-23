import streamlit as st
import re
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
GEMINI_API_KEY = "AIzaSyDqy2dzInNKtLIccEC_UO1ctUbojlmZE6Y"
client = genai.Client(api_key=GEMINI_API_KEY)
def is_prompt_safe(prompt: str) -> bool:
    forbidden_keywords = [
        "violence", "weapon", "gun", "blood", "nude", "hate", "sex", "terror", "bomb", "abuse", "kill", "death", "self-harm", "hate speech"
    ]
    pattern = re.compile("I".join(forbidden_keywords), re.IGNORECASE)
    return not bool(pattern.search(prompt))
def generate_image(prompt: str):
    if not is_prompt_safe(prompt=prompt):
        return None
    try:
        model = "gemini-2.0-flash-preview-image-generation"
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        config = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"], response_mime_type="text/plain")
        for chunk in client.models.generate_content_stream(model=model, contents=contents, config=config):
            if (chunk.candidates is None or chunk.candidates[0].content is None or chunk.candidates[0].content.parts is None):
                continue
            if (chunk.candidates[0].content.parts[0].inline_data and chunk.candidates[0].content.parts[0].inline_data.data):
                inline_data = chunk.candidates[0].content.parts[0].inline_data
                data_buffer = inline_data.data
                image = Image.open(BytesIO(data_buffer))
                return image, None
            elif chunk.text:
                continue
            return None, "No image was generated in response"
    except Exception as e:
        return None, f"Error during image generation: {str(e)}"
def main():
    st.set_page_config(page_title="Safe AI Image GGenerator", layout="centered")
    st.title("Safe AI Image Generator")
    st.write(
        "Enter a description to generate a safe and responsible AI image using Gemini 2.0 Flash."
        "Examples : 'A serene sunset over a mountain lake.', 'A futuristic city skyline at night'"
    )
    st.info("This app uses Gemini 2.0 Flash Preview from image generationwith streaming response")
    with st.form(key="image_gen_form"):
        prompt = st.text_area(
            "Image Description:",
            height=120,
            placeholder="Describe the image you want to generate... Be specific for better results!"  
        )
        submit = st.form_submit_button("Generate Image")
        if submit:
            if not prompt.strip():
                st.warning("Please enter an image description.")
            else:
                with st.spinner("Generating image... This might take a few moments."):
                    image, error = generate_image(prompt.strip())
                if error:
                    st.error(error)
                elif image:
                    st.image(image, caption="Generated Image", use_container_width=True)
                    st.session_state.generated_image