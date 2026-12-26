
from PIL import Image
import numpy as np
import torch 


def preprocess(image_path, mask_path):
    image = Image.open(image_path).convert("L")
    mask = Image.open(mask_path).convert("L")
    image = image.resize((299, 299), Image.BILINEAR)
    mask = mask.resize((299, 299), Image.NEAREST)
    image = np.array(image, dtype="float32") / 255
    mask = np.array(mask, dtype="float32") 
    mask = mask > 0
    image = torch.from_numpy(image).unsqueeze(0)
    mask = torch.from_numpy(mask).unsqueeze(0)
    return image * mask


if __name__ == "__main__":

    import matplotlib.pyplot as plt

    image_path, mask_path = "data/raw/COVID/images/COVID-3615.png", "data/raw/COVID/masks/COVID-3615.png"
    masked_image = preprocess(image_path, mask_path)
    plt.imshow(masked_image.permute(1, 2, 0))
    plt.axis('off')
    plt.show()