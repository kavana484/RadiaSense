import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
import urllib.request

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="RadiaSense",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 RadiaSense")
st.subheader(
    "Explainable Diagnostic Imaging Assistant "
    "for Brain MRI Classification"
)

st.markdown("""
Upload a brain MRI image to get a model prediction
and a Grad-CAM visualization showing image regions
that influenced the prediction.
""")

# --------------------------------
# 2. DEVICE AND CLASS NAMES
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# --------------------------------
# 3. LOAD TRAINED RESNET50 MODEL
# --------------------------------
MODEL_URL = "https://github.com/kavana484/RadiaSense/releases/download/v1.0/RadiaSense_ResNet50.pth"

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "RadiaSense_ResNet50.pth"
)

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
@st.cache_resource
def load_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    state_dict = torch.load(
        MODEL_PATH,
            map_location=device,
            weights_only=True
        )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model


try:
    model = load_model()
    st.success("ResNet50 model loaded successfully!")

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# --------------------------------
# 4. IMAGE PREPROCESSING
# --------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------
# 5. GRAD-CAM CLASS
# --------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.handle = target_layer.register_forward_hook(
            self.forward_hook
        )

    def forward_hook(self, module, inputs, output):

        self.activations = output

        if output.requires_grad:
            output.register_hook(self.save_gradient)

    def save_gradient(self, grad):

        self.gradients = grad

    def generate(self, image, class_index=None):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Enable gradients for frozen model layers
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)

        image = image.detach().clone()

        with torch.enable_grad():

            output = self.model(image)

            if class_index is None:
                class_index = output.argmax(dim=1).item()

            output[:, class_index].sum().backward()

        if self.gradients is None:
            raise RuntimeError(
                "Gradients were not captured."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.relu(
            (weights * self.activations).sum(
                dim=1,
                keepdim=True
            )
        )

        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

    def remove_hooks(self):
        self.handle.remove()


# --------------------------------
# 6. IMAGE UPLOAD
# --------------------------------

st.divider()

uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded MRI Image")

    st.image(
        image,
        caption="Original Brain MRI",
        width=350
    )

    input_tensor = transform(image).unsqueeze(0).to(device)

    # --------------------------------
    # 7. ANALYZE BUTTON
    # --------------------------------

    if st.button("🔍 Analyze MRI", type="primary"):

        with st.spinner("Analyzing MRI image..."):

            # Prediction
            with torch.no_grad():

                output = model(input_tensor)

                probabilities = torch.softmax(
                    output,
                    dim=1
                )

                predicted_class = output.argmax(
                    dim=1
                ).item()

                confidence = probabilities[
                    0, predicted_class
                ].item() * 100

            # --------------------------------
            # 8. DISPLAY PREDICTION
            # --------------------------------

            st.divider()
            st.header("Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Class",
                    classes[predicted_class]
                )

            with col2:
                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

            st.subheader("Class Probabilities")

            for i, class_name in enumerate(classes):

                probability = (
                    probabilities[0, i].item() * 100
                )

                st.write(
                    f"**{class_name.capitalize()}**"
                )

                st.progress(
                    int(round(probability))
                )

                st.write(f"{probability:.2f}%")

            # --------------------------------
            # 9. GENERATE GRAD-CAM
            # --------------------------------

            st.divider()
            st.header("Explainable AI - Grad-CAM")

            gradcam = GradCAM(
                model,
                model.layer4[-1]
            )

            try:

                heatmap = gradcam.generate(
                    input_tensor,
                    predicted_class
                )

                # Convert original image for display
                mean = np.array(
                    [0.485, 0.456, 0.406]
                )

                std = np.array(
                    [0.229, 0.224, 0.225]
                )

                original = (
                    input_tensor[0]
                    .detach()
                    .cpu()
                    .permute(1, 2, 0)
                    .numpy()
                )

                original = original * std + mean

                original = np.clip(
                    original,
                    0,
                    1
                )

                # --------------------------------
                # 10. VISUALIZATION
                # --------------------------------

                fig, axes = plt.subplots(
                    1, 3,
                    figsize=(15, 5)
                )

                axes[0].imshow(original)
                axes[0].set_title("Original MRI")

                axes[1].imshow(
                    heatmap,
                    cmap="jet"
                )

                axes[1].set_title("Grad-CAM Heatmap")

                axes[2].imshow(original)

                axes[2].imshow(
                    heatmap,
                    cmap="jet",
                    alpha=0.4
                )

                axes[2].set_title(
                    "MRI + Grad-CAM"
                )

                for ax in axes:
                    ax.axis("off")

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.success(
                    "Grad-CAM visualization generated!"
                )

            except Exception as e:

                st.error(
                    f"Grad-CAM error: {e}"
                )

            finally:
                gradcam.remove_hooks()

# --------------------------------
# 11. FOOTER
# --------------------------------

st.divider()

st.info("""
**Important Medical Disclaimer**

RadiaSense is an educational AI/ML project.
It is not a clinically validated diagnostic system.
Predictions and heatmaps must not be used to make
medical decisions. Consult qualified medical
professionals for diagnosis and treatment.
""")

st.caption("RadiaSense | Deep Learning + Explainable AI")
