import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

class CrackClassifier(nn.Module):
    def __init__(self):
        super(CrackClassifier, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 16 * 16)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def estimate_building_life(material, age, maintenance, dampness, crack_percentage=0.0, ai_prediction="Clean"):
    base_life = {
        "Reinforced concrete": 80,
        "Brick masonry": 60,
        "Stone": 100,
        "Steel": 70,
        "Wood": 40,
        "Other": 50
    }.get(material, 50)

    factor = 1.0
    if maintenance == "Poor / overdue":
        factor -= 0.3
    elif maintenance == "Occasional":
        factor -= 0.1
    elif maintenance == "Regular":
        factor += 0.05

    if dampness == "Yes":
        factor -= 0.2

    # Highly aggressive reduction when many cracks are found or AI flags structural damage
    if ai_prediction == "crack" or crack_percentage > 5.0:
        factor -= 0.6  # Drop life projection by 60% for severe issues
    elif crack_percentage > 2.0:
        factor -= 0.4  # Drop life projection by 40% for moderate issues
    elif crack_percentage > 0.5:
        factor -= 0.15

    calculated_total_life = int(base_life * max(0.1, factor))
    remaining_life = max(0, calculated_total_life - age)
    return calculated_total_life, remaining_life


st.set_page_config(page_title="Building Life AI", layout="wide")
st.title("Building Structural Health & Life Predictor")
st.warning("School research prototype only. Image classification and illustrative lifespan formulas cannot establish structural safety or actual remaining life. Consult a qualified structural engineer.")
@st.cache_resource
def load_model():
    checkpoint = torch.load(Path(__file__).with_name("crack_model.pth"), map_location="cpu", weights_only=True)
    model = CrackClassifier()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["classes"]

with st.sidebar:
    name = st.text_input("Building name", "Central High")
    material = st.selectbox("Material", ["Reinforced concrete", "Brick masonry", "Stone", "Steel", "Wood", "Other"])
    age = st.slider("Current age (years)", 0, 150, 15)
    maintenance = st.selectbox("Maintenance", ["Regular", "Occasional", "Poor / overdue"])
    dampness = st.selectbox("Dampness", ["No", "Yes"])
photo = st.file_uploader("Upload building photograph", type=["png", "jpg", "jpeg"])
if st.button("Analyze & estimate life"):
    st.session_state.pop("report", None)
    if photo is None:
        st.error("Upload a photograph first.")
    else:
        try:
            model, classes = load_model()
            image = Image.open(photo).convert("RGB")
            image.thumbnail((1600, 1600))
            rgb = np.array(image)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            percent = 100 * np.count_nonzero(mask) / mask.size
            transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
            with torch.inference_mode():
                label = classes[model(transform(image).unsqueeze(0)).argmax(1).item()]
            normalized = label.lower().replace("-", "").replace("_", "").replace(" ", "")
            if normalized in ("crack", "cracks", "cracked", "positive"):
                prediction = "crack"
            elif normalized in ("noncrack", "noncracked", "nocrack", "clean", "negative", "noncracks", "uncracked"):
                prediction = "non-crack"
            else:
                raise ValueError(f"Unrecognized class label: {label}. Check dataset class mapping.")
            total, remaining = estimate_building_life(material, age, maintenance, dampness, percent, prediction)
            st.session_state.report = (name, rgb, mask, percent, label, total, remaining)
        except Exception as e:
            st.error(f"Analysis unavailable: {e}")
if "report" in st.session_state:
    name, rgb, mask, percent, label, total, remaining = st.session_state.report
    st.subheader(name)
    a,b = st.columns(2)
    a.image(rgb, caption="Uploaded building")
    b.image(mask, caption="Surface anomaly mask (not verified cracks)")
    st.write("CNN classification:", label)
    st.metric("Surface anomaly pixels", f"{percent:.2f}%")
    st.write(f"Illustrative formula output: {total} years total; {remaining} years remaining. Not a validated prediction.")
st.subheader("Building information assistant")
q = st.text_input("Ask about building health")
if q:
    if any(w in q.lower() for w in ["life", "years", "remaining"]):
        st.write("The lifespan formula is illustrative and cannot predict actual service life. A structural inspection is needed.")
    elif any(w in q.lower() for w in ["repair", "maintain", "fix"]):
        st.write("Document visible damage and consult a qualified structural engineer for inspection and repair recommendations.")
    else:
        st.write("Ask about lifespan estimates or maintenance. This is a rule-based assistant.")
