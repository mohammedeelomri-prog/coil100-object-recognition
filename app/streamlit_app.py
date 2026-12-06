"""Interactive COIL-100 inference demo."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.explainability.gradcam import GradCAM
from src.models.architectures import MODEL_NAMES, build_model

st.set_page_config(page_title="COIL-100 Recognition", page_icon="🔎", layout="wide")
st.title("COIL-100 — reconnaissance d’objets")
st.info(
    "Le système reconnaît uniquement les 100 classes COIL-100 connues. Une confiance élevée ne garantit pas qu’un objet inconnu soit reconnu correctement."
)
model_name = st.selectbox("Architecture", MODEL_NAMES)
uploaded = st.file_uploader("Choisir une image", type=["png", "jpg", "jpeg"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = Path("checkpoints") / model_name / "best.pt"
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Image chargée", width=300)
    if checkpoint.exists():
        model = build_model(model_name).to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state.get("model", state))
        model.eval()
        pipeline = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,) * 3, (0.5,) * 3),
            ]
        )
        with torch.inference_mode():
            scores = model(pipeline(image).unsqueeze(0).to(device).float()).softmax(1)[0]
        values, indices = scores.topk(5)
        st.metric("Classe prédite", f"Objet {indices[0].item() + 1}", f"{values[0].item():.1%}")
        st.dataframe(
            {
                "Classe": [f"Objet {i + 1}" for i in indices.cpu().tolist()],
                "Confiance": [f"{v:.1%}" for v in values.cpu().tolist()],
            },
            hide_index=True,
        )
        if st.button("Afficher Grad-CAM"):
            if model_name.startswith("resnet"):
                target_layer = model.layer4[-1]
            elif model_name == "densenet121":
                target_layer = model.features.norm5
            elif model_name == "vgg16" or model_name in ("mobilenet_v3", "efficientnet_b0"):
                target_layer = model.features[-1]
            else:
                target_layer = model.features[-1]
            interpreter = GradCAM(model, target_layer)
            tensor = pipeline(image).unsqueeze(0).to(device).float()
            heatmap = interpreter(tensor)[0, 0].detach().cpu().numpy()
            interpreter.close()
            base = np.asarray(image.resize((128, 128))).astype(np.float32) / 255.0
            colored = plt.get_cmap("jet")(heatmap)[..., :3]
            overlay = np.clip(0.55 * base + 0.45 * colored, 0, 1)
            st.image(overlay, caption="Grad-CAM — zones contribuant à la classe prédite")
    else:
        st.warning(f"Checkpoint absent : {checkpoint}. Entraînez ce modèle avant l’inférence.")

comparison = Path("reports/figures/model_comparison.png")
if comparison.exists():
    st.subheader("Comparaison des architectures")
    st.image(str(comparison))
for figure in (
    f"{model_name}_training_curves.png",
    f"{model_name}_confusion_matrix.png",
    "class_distribution.png",
    "angle_distribution.png",
    "object_gallery.png",
    "rotation_examples.png",
    "pixel_color_distribution.png",
    "object_similarity.png",
):
    path = Path("reports/figures") / figure
    if path.exists():
        with st.expander(figure.replace("_", " ").removesuffix(".png")):
            st.image(str(path))

st.subheader("Parcourir COIL-100 par angle")
object_id = st.number_input("Objet", min_value=1, max_value=100, value=1)
angle = st.select_slider("Angle", options=list(range(0, 360, 5)), value=0)
image_name = f"obj{object_id}__{angle}.png"
image_root = Path("coil-100/coil-100")
if not image_root.exists():
    image_root = Path("data/raw")
object_matches = list(image_root.rglob(image_name)) if image_root.exists() else []
if object_matches:
    st.image(str(object_matches[0]), caption=f"Objet {object_id}, angle {angle}°", width=320)
else:
    st.info("Dataset local indisponible pour la galerie.")
