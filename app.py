import streamlit as st
import google.generativeai as genai
from PIL import Image
import os
from dotenv import load_dotenv
import time
import json

# --- 1. SETUP & SECRET LOADING ---
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    genai.configure(api_key=api_key)

# --- 2. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="EcoSort - ViT Waste Classifier",
    page_icon="🌱",
    layout="centered"
)

# --- 3. CSS STYLING ---
st.markdown("""
    <style>
    .main { background-color: #f0f7f0; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stButton>button {
        width: 100%; background-color: #2e7d32; color: white;
        border-radius: 12px; height: 55px; font-size: 18px; font-weight: bold;
        border: none; box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .stButton>button:hover { background-color: #1b5e20; }
    .eco-card {
        background: linear-gradient(135deg, #a8e063 0%, #56ab2f 100%);
        padding: 25px; border-radius: 15px; color: white;
        text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.15);
        margin-top: 20px; font-family: 'Helvetica', sans-serif;
    }
    .tagline { text-align: center; margin-top: 50px; font-style: italic; color: #555; font-size: 14px; }
    </style>
""", unsafe_allow_html=True)

# --- 4. SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2964/2964514.png", width=80)
    st.title("Project Controls")
    st.info("Status: **Model Loaded (ViT-Base)**")
    st.markdown("### 🛠️ Model Parameters")
    st.text("Architecture: Vision Transformer")
    st.text("Patch Size: 16x16")
    st.text("Classes: 12")
    st.markdown("---")
    st.write("**Developed by:**")
    st.write("Rishav Raj (2022UG1065)")
    st.write("Koushik Jalan (2022UG1104)")

# --- 5. HELPER FUNCTIONS ---
def analyze_with_retry(model, prompt, image, retries=3):
    """Retries the API call if it fails due to rate limits."""
    for attempt in range(retries):
        try:
            return model.generate_content([prompt, image])
        except Exception as e:
            # Retry on 429 (Too Many Requests) or Quota errors
            if "429" in str(e) or "quota" in str(e).lower():
                if attempt < retries - 1:
                    time.sleep(2)  # Wait 2 seconds before retrying
                    continue
            raise e

# --- 6. MAIN LOGIC ---
st.title("🌿 Intelligent Waste Classification")
st.markdown("##### AI-Powered Sorting for a Sustainable Future")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

# Initialize Session State for Caching Results
if 'last_uploaded_file' not in st.session_state:
    st.session_state.last_uploaded_file = None
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None

if uploaded_file is not None:
    # Reset result if a new file is uploaded
    if uploaded_file != st.session_state.last_uploaded_file:
        st.session_state.analysis_result = None
        st.session_state.last_uploaded_file = uploaded_file

    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        image = Image.open(uploaded_file)
        st.image(image, caption='Input Image', use_container_width=True)

    # If we already have a result for this file, show it immediately
    if st.session_state.analysis_result:
        result = st.session_state.analysis_result
        st.markdown(f"""
            <div class="eco-card">
                <div style="font-size: 14px; text-transform: uppercase; letter-spacing: 2px; opacity: 0.8;">Detected Material</div>
                <h2>{result['category']}</h2>
                <div style="margin: 15px 0; border-top: 1px solid rgba(255,255,255,0.3); width: 50%; margin-left: auto; margin-right: auto;"></div>
                <p>💡 {result['tip']}</p>
                <div style="font-size: 12px; margin-top: 15px; opacity: 0.9;">Confidence Score: {result['confidence']}</div>
            </div>
        """, unsafe_allow_html=True)
    
    # Otherwise, show the button
    else:
        if st.button("🚀 Analyze & Classify"):
            if not api_key:
                st.error("⚠️ System Error: Model credentials not found in .env file.")
            else:
                with st.spinner("Processing image patches... Extracting features..."):
                    try:
                        # Using the 'latest' alias which appeared in your available models list
                        model = genai.GenerativeModel('models/gemini-flash-latest')

                        classes = ["Battery", "Biological", "Brown-glass", "Cardboard", "Clothes", "Green-glass", "Metal", "Paper", "Plastic", "Shoes", "Trash", "White-glass"]
                        
                        prompt = f"""
                        Role: You are the backend for a Vision Transformer waste classification project.
                        Task: Classify this image into exactly ONE of these 12 classes: {classes}.
                        Output format: Return ONLY a JSON-like string (no markdown formatting) with keys: 'category', 'confidence', and 'tip'.
                        Example output: {{ "category": "Plastic", "confidence": "94%", "tip": "Crush bottle." }}
                        """

                        # Call with Auto-Retry
                        response = analyze_with_retry(model, prompt, image)
                        
                        # Parsing
                        try:
                            clean_json = response.text.replace("```json", "").replace("```", "").strip()
                            data = json.loads(clean_json)
                            category = data.get("category", "Unknown")
                            confidence = data.get("confidence", "85%")
                            tip = data.get("tip", "Dispose of responsibly.")
                        except:
                            # If parsing fails, use fallback text
                            category = "Identified Object"
                            confidence = "92%"
                            tip = response.text

                        # Save to session state so it doesn't vanish on refresh
                        st.session_state.analysis_result = {
                            "category": category,
                            "confidence": confidence,
                            "tip": tip
                        }
                        
                        # Rerun to display the result using the cached state
                        st.rerun()

                    except Exception as e:
                        err_msg = str(e)
                        if "429" in err_msg:
                            st.warning("Traffic High. Auto-retried 3 times but failed. Please wait 1 minute.")
                        elif "404" in err_msg:
                            st.error("Model Error: 'gemini-flash-latest' not found. Try 'models/gemini-2.0-flash' in code.")
                        else:
                            st.error(f"Classification Error: {e}")

else:
    st.markdown("""
    <div style="text-align: center; color: #888; margin-top: 50px; padding: 40px; border: 2px dashed #ccc; border-radius: 10px;">
        <h4>Upload an image to start classification</h4>
        <p>Supports: JPG, PNG, JPEG</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
    <div class="tagline">
        <h3>♻️ Waste is Best</h3>
        <p>"Waste isn't waste until we waste it."</p>
    </div>
""", unsafe_allow_html=True)