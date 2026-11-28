import os
import glob
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'digit_cnn.pt')

class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 7x7

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 9)  # Digits 1-9 (classes 0-8)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def get_core_fonts():
    font_names = [
        'Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf',
        'Times New Roman.ttf', 'Times New Roman Bold.ttf', 'Times New Roman Italic.ttf',
        'Georgia.ttf', 'Georgia Bold.ttf', 'Georgia Italic.ttf',
        'Trebuchet MS.ttf', 'Trebuchet MS Bold.ttf',
        'Verdana.ttf', 'Verdana Bold.ttf',
        'Courier New.ttf', 'Courier New Bold.ttf',
        'Tahoma.ttf', 'Tahoma Bold.ttf'
    ]
    fonts = []
    for name in font_names:
        p = os.path.join('/System/Library/Fonts/Supplemental', name)
        if os.path.exists(p):
            fonts.append(p)
    return fonts

def render_digit(digit, font_path, size=45, angle=0, bold=False, thin=False, blur=False):
    font = ImageFont.truetype(font_path, size)
    img = Image.new('L', (90, 90), color=0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (90 - tw) // 2 - bbox[0]
    ty = (90 - th) // 2 - bbox[1]
    draw.text((tx, ty), str(digit), fill=255, font=font)

    if angle != 0:
        img = img.rotate(angle, resample=Image.BILINEAR)

    arr = np.array(img)
    if bold:
        arr = cv2.dilate(arr, np.ones((2, 2), np.uint8), iterations=1)
    elif thin:
        arr = cv2.erode(arr, np.ones((2, 2), np.uint8), iterations=1)

    if blur:
        arr = cv2.GaussianBlur(arr, (3, 3), 0)

    # Tight crop
    thresh = (arr > 40).astype(np.uint8)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w == 0 or h == 0:
        return None
    crop = arr[y:y+h, x:x+w]

    # Pad to square
    max_dim = max(h, w)
    pad_y = (max_dim - h) // 2
    pad_x = (max_dim - w) // 2
    padded = np.zeros((max_dim, max_dim), dtype=np.uint8)
    padded[pad_y:pad_y+h, pad_x:pad_x+w] = crop

    # 15% border
    border = max(2, int(max_dim * 0.15))
    padded = cv2.copyMakeBorder(padded, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0

class SyntheticDataset(Dataset):
    def __init__(self, fonts, samples_per_digit=600):
        self.samples = []
        for d in range(1, 10):
            for _ in range(samples_per_digit):
                f = random.choice(fonts)
                sz = random.randint(38, 52)
                ang = random.uniform(-6, 6)
                bld = random.random() < 0.35
                thn = random.random() < 0.15
                blr = random.random() < 0.25
                im = render_digit(d, f, sz, ang, bld, thn, blr)
                if im is not None:
                    self.samples.append((im, d - 1))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return torch.from_numpy(self.samples[i][0]).unsqueeze(0).float(), self.samples[i][1]

def train_and_save(model_path=MODEL_PATH, epochs=5):
    fonts = get_core_fonts()
    print(f'Training on {len(fonts)} core fonts...')
    dataset = SyntheticDataset(fonts, samples_per_digit=700)
    print(f'Total dataset size: {len(dataset)} samples')

    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    model = DigitCNN().to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=0.001)

    for ep in range(epochs):
        cor, tot, loss_sum = 0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            cor += (out.argmax(1) == y).sum().item()
            tot += x.size(0)
            loss_sum += loss.item() * x.size(0)
        print(f'Epoch {ep+1}/{epochs}: Loss = {loss_sum/tot:.4f}, Accuracy = {cor/tot*100:.2f}%')

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f'Model successfully saved to {model_path}')
    return model

class DigitRecognizer:
    def __init__(self, model_path=MODEL_PATH):
        self.device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        self.model = DigitCNN().to(self.device)
        if not os.path.exists(model_path):
            train_and_save(model_path)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def predict(self, digit_img_28x28):
        # digit_img_28x28 is float32 in [0, 1] or uint8 in [0, 255]
        if digit_img_28x28.dtype == np.uint8:
            digit_img_28x28 = digit_img_28x28.astype(np.float32) / 255.0
        tensor = torch.from_numpy(digit_img_28x28).unsqueeze(0).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            out = self.model(tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            pred_class = int(np.argmax(probs))
            conf = float(probs[pred_class])
        return pred_class + 1, conf  # 1-indexed digit, confidence

if __name__ == '__main__':
    train_and_save()
