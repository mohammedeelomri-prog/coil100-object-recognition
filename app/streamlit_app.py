"""DeepVision100 studio for local COIL-100 inference and exploration."""

from __future__ import annotations

import base64
import json
import logging
import pickle
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image, ImageOps
from torchvision import transforms

from src.explainability.gradcam import GradCAM
from src.models.architectures import MODEL_NAMES, build_model

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOTS = (ROOT / "checkpoints", ROOT / "outputs" / "checkpoints")
IMAGE_ROOTS = (ROOT / "coil-100" / "coil-100", ROOT / "data" / "raw")
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
ANGLES = tuple(range(0, 360, 5))
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "lenet5": "LeNet-5",
    "alexnet": "AlexNet compact",
    "vgg16": "VGG-16",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
    "mobilenet_v3": "MobileNet V3",
    "efficientnet_b0": "EfficientNet B0",
}
PIPELINE = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ]
)
LOGGER = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_dataset_image(object_id: int, angle: int) -> Path | None:
    name = f"obj{object_id}__{angle}.png"
    return next((root / name for root in IMAGE_ROOTS if (root / name).is_file()), None)


def find_checkpoints() -> dict[str, Path]:
    checkpoints = {}
    for root in CHECKPOINT_ROOTS:
        for name in MODEL_NAMES:
            path = root / name / "best.pt"
            if path.is_file():
                checkpoints.setdefault(name, path)
    return checkpoints


def read_image(source: Path | BytesIO) -> Image.Image:
    with Image.open(source) as image:
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError("Utilise une image PNG ou JPEG.")
        if image.width * image.height > 25_000_000:
            raise ValueError("Réduis l’image à 25 mégapixels ou moins.")
        return ImageOps.exif_transpose(image).convert("RGB")


def image_uri(image: Image.Image) -> str:
    preview = image.copy()
    preview.thumbnail((720, 720))
    buffer = BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def specimen(image: Image.Image, caption: str, *, mini: bool = False) -> None:
    style = "specimen specimen--mini" if mini else "specimen"
    caption = escape(caption)
    st.markdown(
        f'<figure class="{style}"><img src="{image_uri(image)}" alt="{caption}">'
        f"<figcaption>{caption}</figcaption></figure>",
        unsafe_allow_html=True,
    )


def hero() -> None:
    frames = []
    for angle in (0, 45, 90):
        path = find_dataset_image(6, angle)
        if path is None:
            continue
        try:
            uri = image_uri(read_image(path))
        except (OSError, ValueError):
            continue
        frames.append(
            f'<div class="contact-frame"><img src="{uri}" alt="Objet 6 vu à {angle} degrés">'
            f"<span>{angle:03d}°</span></div>"
        )
    strip = (
        '<figure class="contact-strip"><figcaption>COIL-100 / OBJET 06</figcaption>'
        + "".join(frames)
        + "</figure>"
        if len(frames) == 3
        else ""
    )
    st.markdown(
        '<div class="studio-hero"><div><h1>Reconnaissance<br>d’objets</h1>'
        "<p>Choisis un modèle et une image pour voir ses prédictions et les zones "
        f"qui ont influencé sa décision.</p></div>{strip}</div>",
        unsafe_allow_html=True,
    )


def load_model(name: str, path: Path) -> torch.nn.Module:
    # Keep one model per session. Grad-CAM attaches hooks to this instance.
    key = (name, path, path.stat().st_mtime_ns, DEVICE.type)
    entry = st.session_state.get("loaded_model")
    if entry is not None and entry[0] == key:
        return entry[1]
    st.session_state.pop("loaded_model", None)
    del entry
    model = build_model(name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state))
    model = model.to(DEVICE).eval().requires_grad_(False)
    for layer in model.modules():
        if hasattr(layer, "inplace"):
            layer.inplace = False
    st.session_state["loaded_model"] = (key, model)
    return model


def gradcam_image(model, name, image, tensor, class_index) -> Image.Image:
    if name.startswith("resnet"):
        target = model.layer4[-1]
    elif name == "densenet121":
        # The final normalization is followed by a functional in-place ReLU.
        target = model.features.denseblock4
    else:
        target = model.features[-1]
    interpreter = GradCAM(model, target)
    try:
        heatmap = interpreter(tensor.detach().requires_grad_(True), class_index)
        heatmap = heatmap[0, 0].detach().cpu().numpy()
    finally:
        interpreter.close()
    base = np.asarray(image.resize((128, 128)), dtype=np.float32) / 255
    color = colormaps["magma"](heatmap)[..., :3]
    alpha = (heatmap[..., None] * 0.65).clip(0, 1)
    return Image.fromarray((255 * (base * (1 - alpha) + color * alpha)).astype(np.uint8))


def angle_label(angle: int) -> str:
    return f"{angle}°"


def render_prediction(name, path, image, expected) -> None:
    try:
        with st.spinner(f"Analyse avec {MODEL_LABELS[name]}…"):
            model = load_model(name, path)
            tensor = PIPELINE(image).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                scores, indices = model(tensor).softmax(dim=1)[0].topk(5)
            predictions = list(zip(indices.cpu().tolist(), scores.cpu().tolist()))
            if not all(np.isfinite(score) for _, score in predictions):
                raise ValueError("Scores non finis")
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        pickle.UnpicklingError,
    ):
        LOGGER.exception("Échec de l’inférence pour %s", name)
        st.error(
            "Ce modèle n’a pas pu analyser l’image. Essaie un autre modèle ou vérifie son fichier best.pt."
        )
        return

    class_index, score = predictions[0]
    st.caption(MODEL_LABELS[name])
    st.markdown(
        '<div class="result-lead"><div><small>Classe prédite</small>'
        f"<strong>Objet {class_index + 1:02d}</strong></div>"
        f'<div><small>Score du modèle</small><strong class="confidence">{score:.1%}</strong></div></div>',
        unsafe_allow_html=True,
    )
    if expected is not None:
        status = "Prédiction correcte" if class_index + 1 == expected else "Prédiction incorrecte"
        css = "" if class_index + 1 == expected else " different"
        st.markdown(
            f'<div class="expected{css}">{status} · classe attendue Objet {expected:02d}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("**Cinq meilleures prédictions**")
    rows = []
    for rank, (index, value) in enumerate(predictions, 1):
        rows.append(
            f'<li class="rank-row"><span class="rank-number">{rank:02d}</span>'
            f"<span>Objet {index + 1:02d}</span>"
            f'<span class="rank-track" aria-hidden="true"><span class="rank-fill" '
            f'style="width:{value:.3%}"></span></span><span class="rank-score">{value:.1%}</span></li>'
        )
    st.markdown(f'<ol class="ranking">{"".join(rows)}</ol>', unsafe_allow_html=True)
    if st.checkbox("Afficher la carte Grad-CAM", key="show_gradcam"):
        try:
            with st.spinner("Calcul de Grad-CAM…"):
                overlay = gradcam_image(model, name, image, tensor, class_index)
            specimen(overlay, f"Grad-CAM · objet {class_index + 1:02d}")
            st.caption("Les zones colorées ont contribué au score de la classe prédite.")
        except (RuntimeError, ValueError, AttributeError):
            LOGGER.exception("Échec de Grad-CAM pour %s", name)
            st.warning("La carte Grad-CAM est indisponible pour cette prédiction.")


def analysis_page(checkpoints: dict[str, Path]) -> None:
    hero()
    image, expected, name = None, None, None
    with st.container(key="analysis_layout"):
        left, right = st.columns([1, 1.16], gap="medium")
    with left, st.container(border=True, key="input_panel"):
        st.subheader("Image à analyser")
        default = st.session_state.get("analysis_model")
        choices = [model for model in MODEL_NAMES if model in checkpoints]
        if choices:
            name = st.selectbox(
                "Modèle",
                choices,
                index=choices.index(default) if default in choices else 0,
                format_func=MODEL_LABELS.__getitem__,
            )
            st.session_state["analysis_model"] = name
        else:
            st.warning(
                "Ajoute un fichier best.pt dans checkpoints/<modèle>/ ou outputs/checkpoints/<modèle>/."
            )
        source = st.radio(
            "Source de l’image",
            ("COIL-100", "Importer"),
            horizontal=True,
            key="image_source",
        )
        if source == "COIL-100":
            obj, view = st.columns(2)
            expected = obj.number_input("Objet", 1, 100, 6)
            angle = view.selectbox("Angle", ANGLES, format_func=angle_label)
            path = find_dataset_image(expected, angle)
            if path is None:
                st.info(
                    "Cette vue est absente du jeu local. Choisis un autre angle ou importe une image."
                )
            else:
                try:
                    image = read_image(path)
                    specimen(image, f"Objet {expected:02d} · {angle:03d}°")
                except (OSError, ValueError):
                    st.warning("Cette vue est illisible. Essaie un autre angle.")
        else:
            upload = st.file_uploader("Image PNG ou JPEG", type=["png", "jpg", "jpeg"])
            if upload is not None:
                try:
                    image = read_image(upload)
                    specimen(image, f"{upload.name} · {image.width} × {image.height} px")
                except (OSError, Image.DecompressionBombError):
                    st.error("Image illisible ou trop grande. Essaie un autre fichier PNG ou JPEG.")
                except ValueError as exc:
                    st.error(str(exc))

    with right, st.container(border=True, key="result_panel"):
        st.subheader("Prédiction")
        if name is None:
            st.info("Installe les poids d’un modèle pour activer la prédiction.")
        elif image is None:
            st.markdown(
                '<div class="empty-result">Choisis une vue COIL-100 ou importe une image '
                "pour lancer l’analyse.</div>",
                unsafe_allow_html=True,
            )
        else:
            render_prediction(name, checkpoints[name], image, expected)
        if source == "Importer":
            st.caption(
                "Pour une image hors COIL-100, un score élevé peut correspondre à une classe incorrecte."
            )


def gallery_page() -> None:
    st.title("Galerie COIL-100")
    st.write("Observe le même objet sous différents angles, par pas de 5°.")
    with st.container(border=True, key="gallery_panel"):
        left, right = st.columns([1, 2])
        obj = left.number_input("Objet", 1, 100, 6, key="gallery_object")
        angle = right.select_slider("Angle principal", ANGLES, format_func=angle_label)
        main, details = st.columns([1, 1.15])
        with main:
            path = find_dataset_image(obj, angle)
            if path:
                try:
                    specimen(read_image(path), f"Objet {obj:02d} · {angle:03d}°")
                except (OSError, ValueError):
                    st.warning("Cette vue est illisible.")
            else:
                st.warning("Vue absente. Vérifie que COIL-100 est extrait dans coil-100/coil-100/.")
        with details:
            st.subheader("Vues voisines")
            for offsets in ((-30, -15), (15, 30)):
                for col, offset in zip(st.columns(2), offsets):
                    offset_angle = (angle + offset) % 360
                    path = find_dataset_image(obj, offset_angle)
                    with col:
                        if path:
                            try:
                                specimen(read_image(path), f"{offset_angle:03d}°", mini=True)
                                continue
                            except (OSError, ValueError):
                                pass
                        st.caption(f"Vue {offset_angle}° indisponible")


def read_json(path: Path, default):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result, type(default)) else default
    except (OSError, ValueError):
        return default


def results_page(checkpoints: dict[str, Path]) -> None:
    st.title("Résultats expérimentaux")
    st.write(
        "Le modèle final est choisi sur la validation. Le test COIL-100 réservé sert à l’évaluation finale."
    )
    test_reports = {
        name: METRICS / f"{name}_test.json"
        for name in MODEL_NAMES
        if (METRICS / f"{name}_test.json").is_file()
    }
    models = [name for name in MODEL_NAMES if name in checkpoints or name in test_reports]
    if models:
        preferred = next(iter(test_reports), models[0])
        with st.container(border=True, key="metrics_panel"):
            name = st.selectbox(
                "Architecture du rapport",
                models,
                index=models.index(preferred),
                format_func=MODEL_LABELS.__getitem__,
            )
            values = read_json(METRICS / f"{name}_test.json", {})
            st.subheader("Test COIL-100 réservé")
            st.caption(f"{MODEL_LABELS[name]} · 1 200 vues dans le protocole du projet")
            if values:
                cols = st.columns(4)
                for col, (label, key, format_spec, unit) in zip(
                    cols,
                    (
                        ("Taux de bonnes réponses", "accuracy", ".2%", ""),
                        ("Réussite dans le top 5", "top5_accuracy", ".2%", ""),
                        ("F1 macro", "f1_macro", ".2%", ""),
                        ("Inférence par image", "inference_ms_per_image", ".1f", " ms"),
                    ),
                ):
                    value = values.get(key)
                    col.metric(
                        label,
                        f"{value:{format_spec}}{unit}" if isinstance(value, (int, float)) else "—",
                    )
            else:
                st.info(
                    f"Aucun rapport de test lisible pour {MODEL_LABELS[name]} dans reports/metrics/."
                )
            history_figures = (
                ("Courbes d’entraînement et de validation", f"{name}_training_curves.png"),
                ("Matrice de confusion sur le test", f"{name}_confusion_matrix.png"),
                ("Prédictions correctes sur le test", f"{name}_correct.png"),
                ("Erreurs sur le test", f"{name}_errors.png"),
            )
            available = [
                (label, file) for label, file in history_figures if (FIGURES / file).is_file()
            ]
            if available:
                for label, file in available:
                    with st.expander(label):
                        st.image(str(FIGURES / file))
            else:
                st.caption("Aucun graphique enregistré pour cette architecture.")
    else:
        st.info("Aucun modèle ou rapport de test disponible.")

    st.subheader("Graphiques du projet")
    project_figures = {
        "Données COIL-100": (
            ("Distribution des classes", "class_distribution.png"),
            ("Distribution des angles", "angle_distribution.png"),
            ("Distribution des couleurs", "pixel_color_distribution.png"),
            ("Similarité visuelle des objets", "object_similarity.png"),
        ),
        "Rapports de test enregistrés": (
            ("Comparaison des architectures", "model_comparison.png"),
            ("Taux de bonnes réponses par angle", "accuracy_by_angle.png"),
            ("Taux de bonnes réponses et temps d’inférence", "accuracy_vs_inference_time.png"),
            ("Taux de bonnes réponses et nombre de paramètres", "accuracy_vs_parameters.png"),
        ),
    }
    category = st.radio("Type de graphique", tuple(project_figures), horizontal=True)
    available = [
        (label, file) for label, file in project_figures[category] if (FIGURES / file).is_file()
    ]
    if not available:
        st.info("Aucun graphique disponible dans reports/figures/ pour cette catégorie.")
        return
    labels = dict(available)
    label = st.selectbox("Graphique", tuple(labels))
    st.image(str(FIGURES / labels[label]))


def main() -> None:
    st.set_page_config(
        page_title="DeepVision100 · Studio COIL-100",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="auto",
    )
    css = Path(__file__).with_name("studio.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    checkpoints = find_checkpoints()
    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark" aria-hidden="true"></span>'
            "<div><strong>DeepVision100</strong><small>Studio COIL-100</small></div></div>",
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", ("Analyse", "Galerie", "Résultats"), key="workspace")
        hardware = "GPU CUDA" if DEVICE.type == "cuda" else "CPU"
        st.markdown(
            '<div class="rail-status"><span class="ready" aria-hidden="true"></span>'
            f"<strong>{len(checkpoints)}/{len(MODEL_NAMES)} modèles disponibles</strong><br>"
            f"Calcul local · {hardware}<br>COIL-100 · 100 objets / 72 angles</div>",
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="page-context">Studio COIL-100 / {page}</div>', unsafe_allow_html=True)
    if page == "Analyse":
        analysis_page(checkpoints)
    elif page == "Galerie":
        gallery_page()
    else:
        results_page(checkpoints)


main()
