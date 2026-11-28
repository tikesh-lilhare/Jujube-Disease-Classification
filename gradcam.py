
import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, inputs, output):
        self.activations = output
        output.retain_grad()

    def generate(self, input_tensor, class_index=None):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Gradients must remain enabled for Grad-CAM
        with torch.enable_grad():

            input_tensor = input_tensor.detach().requires_grad_(True)

            logits = self.model(input_tensor)

            if class_index is None:
                class_index = int(logits.argmax(dim=1).item())

            score = logits[:, class_index].sum()
            score.backward()

        gradients = self.activations.grad
        activations = self.activations.detach()

        if gradients is None:
            raise RuntimeError("Gradients were not captured.")

        # Global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of feature maps
        cam = (weights * activations).sum(dim=1)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        # Normalize heatmap
        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        return logits.detach(), cam

    def remove_hooks(self):
        self.forward_handle.remove()


def create_overlay(original_image, heatmap, alpha=0.4):

    original = np.array(
        original_image.resize((224, 224)).convert("RGB")
    )

    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original,
        1 - alpha,
        colored_heatmap,
        alpha,
        0
    )

    return overlay
