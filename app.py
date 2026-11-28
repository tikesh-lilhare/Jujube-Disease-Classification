
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

from PIL import Image
from torchvision import transforms

from models.hybrid_vit import HybridCNNViT
from gradcam import GradCAM, create_overlay


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Jujube Disease Detection",
    page_icon="🍃",
    layout="wide"
)


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

CLASS_NAMES = [
    "Anthracnose",
    "Healthy",
    "Insect Damage",
    "Powdery Mildew",
    "Yellow Leaf"
]

CHECKPOINT_PATH = "checkpoints/hybrid_v2/best_hybrid_v2.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = HybridCNNViT(
        num_classes=5,
        dropout=0.3,
        pretrained=False
    )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    # Handle DataParallel checkpoints
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #16A34A;
    text-align: center;
}

.sub-title {
    text-align: center;
    color: gray;
    font-size: 15px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: rgba(22, 163, 74, 0.10);
    border: 1px solid rgba(22, 163, 74, 0.4);
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🍃 Indian Jujube Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Hybrid CNN–ViT V2 | Deep Learning | Grad-CAM Explainability</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🍃 Navigation")

    page = st.radio(
        "Select Page",
        [
            "Disease Detection",
            "About Model"
        ]
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** Hybrid CNN–ViT V2")
    st.write("**Input Size:** 224 × 224")
    st.write("**Classes:** 5")
    st.write("**Grad-CAM:** Enabled")

    st.write(f"**Device:** {DEVICE}")


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

if page == "About Model":

    st.header("About the Proposed Model")

    st.write("""
    The proposed Hybrid CNN–ViT V2 combines a custom CNN feature
    extractor with a pretrained Vision Transformer encoder.

    The CNN extracts local visual features from leaf images.
    Multi-scale feature fusion combines information from different
    CNN stages. The Vision Transformer processes the fused features
    to capture contextual information before classification.
    """)

    st.subheader("Disease Categories")

    for name in CLASS_NAMES:
        st.write("•", name)

    st.subheader("Model Test Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "83.66%")
    col2.metric("Macro F1 Score", "82.07%")
    col3.metric("Inference Time", "14.36 ms")

    st.info(
        "These are the previously recorded test results for "
        "the trained Hybrid CNN–ViT V2 checkpoint."
    )


# --------------------------------------------------
# DISEASE DETECTION PAGE
# --------------------------------------------------

elif page == "Disease Detection":

    st.header("Upload a Jujube Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                original_image,
                use_container_width=True
            )

        with col2:

            st.subheader("Image Information")

            st.write("**Image Format:**", original_image.format or "Uploaded image")
            st.write("**Original Dimensions:**", original_image.size)
            st.write("**Model Input:** 224 × 224")

        st.divider()

        if st.button(
            "🔍 Analyze Leaf Image",
            type="primary",
            use_container_width=True
        ):

            try:

                model = load_model()

                input_tensor = transform(
                    original_image
                ).unsqueeze(0).to(DEVICE)

                # Grad-CAM target: final CNN stage
                cam_engine = GradCAM(
                    model,
                    model.cnn.stage4
                )

                with st.spinner(
                    "Analyzing image and generating Grad-CAM..."
                ):

                    logits, heatmap = cam_engine.generate(
                        input_tensor
                    )

                    probabilities = F.softmax(
                        logits,
                        dim=1
                    )[0].cpu().numpy()

                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = probabilities[
                        predicted_index
                    ] * 100

                    overlay = create_overlay(
                        original_image,
                        heatmap
                    )

                    cam_engine.remove_hooks()

                # ----------------------------------
                # PREDICTION RESULTS
                # ----------------------------------

                st.divider()

                st.header("Prediction Results")

                result1, result2 = st.columns(2)

                with result1:

                    st.metric(
                        "Predicted Disease",
                        predicted_class
                    )

                with result2:

                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                # ----------------------------------
                # CLASS PROBABILITIES
                # ----------------------------------

                st.subheader("Class-wise Prediction Scores")

                probability_df = pd.DataFrame({
                    "Disease": CLASS_NAMES,
                    "Probability (%)": probabilities * 100
                })

                probability_df = probability_df.sort_values(
                    "Probability (%)",
                    ascending=False
                )

                st.bar_chart(
                    probability_df.set_index("Disease")
                )

                st.dataframe(
                    probability_df.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                # ----------------------------------
                # GRAD-CAM
                # ----------------------------------

                st.divider()

                st.header("Grad-CAM Explainability")

                st.write(
                    "The heatmap highlights image regions "
                    "that influenced the predicted class."
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.subheader("Original Image")

                    st.image(
                        original_image.resize((224, 224)),
                        use_container_width=True
                    )

                with col2:

                    st.subheader("Grad-CAM Heatmap")

                    st.image(
                        heatmap,
                        clamp=True,
                        use_container_width=True
                    )

                with col3:

                    st.subheader("Heatmap Overlay")

                    st.image(
                        overlay,
                        use_container_width=True
                    )

                # ----------------------------------
                # DOWNLOAD RESULT
                # ----------------------------------

                from PIL import Image as PILImage
                import io

                output_image = PILImage.fromarray(
                    overlay
                )

                buffer = io.BytesIO()

                output_image.save(
                    buffer,
                    format="PNG"
                )

                st.download_button(
                    label="⬇ Download Grad-CAM Image",
                    data=buffer.getvalue(),
                    file_name="jujube_gradcam.png",
                    mime="image/png"
                )

                st.success(
                    "Disease prediction and Grad-CAM completed!"
                )

                st.caption(
                    "Grad-CAM is an explanatory visualization, "
                    "not proof of the disease location or a substitute "
                    "for expert diagnosis."
                )

            except Exception as error:

                st.error(
                    "An error occurred during prediction."
                )

                st.exception(error)
