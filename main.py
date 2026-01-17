import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image


# -------------------------------------------------
# DATASET
# -------------------------------------------------

class ImageDataset(Dataset):
    def __init__(self, image_size: int, length: int = 1000):
        self.image_size = image_size
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return torch.randn(3, self.image_size, self.image_size)


# -------------------------------------------------
# MODEL
# -------------------------------------------------

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 3, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------
# TRAIN FUNCTION
# -------------------------------------------------

def train_model(
    precision: str = "float32",   
    image_size: int = 64,
    batch_size: int = 8,
    epochs: int = 5,
    learning_rate: float = 1e-4,
    output_path: str = "result.png"
):

    device = "cpu"

    dataset = ImageDataset(image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SimpleCNN().to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()

    for epoch in range(epochs):
        for batch in loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f}")

    # -------------------------------------------------
    # GENERATE IMAGE
    # -------------------------------------------------

    model.eval()
    with torch.no_grad():
        noise = torch.randn(1, 3, image_size, image_size)
        image = model(noise)
        image = (image.clamp(-1, 1) + 1) / 2
        save_image(image, output_path)


# -------------------------------------------------
# FUNCTIONS FOR GUI
# -------------------------------------------------

def start_training(precision: str):
    """
    Вызывается из GUI
    precision принимаем, но не используем (архитектурно правильно)
    """
    train_model(
        precision="float32",
        epochs=5
    )


def start_generation(precision: str):
    """
    Заглушка (если потом захочешь
    использовать torch-модель отдельно)
    """
    train_model(
        precision="float32",
        epochs=1
    )
