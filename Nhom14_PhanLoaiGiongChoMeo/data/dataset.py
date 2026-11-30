"""Dataset đọc ảnh theo file split (data/splits/*.csv) và các phép biến đổi ảnh."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / 'data' / 'raw' / 'oxford-iiit-pet' / 'images'
SPLIT_DIR = ROOT / 'data' / 'splits'

# chuẩn hóa theo mean/std của ImageNet (dùng chung cho mọi mô hình để so sánh công bằng)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(train, augment=True, img_size=224, crop_scale=(0.5, 1.0)):
    """train + augment: RandomResizedCrop (vùng cắt 50-100% ảnh), lật ngang, xoay ±15°, ColorJitter nhẹ.
    Còn lại (train không augment, validation, test): Resize 256 rồi CenterCrop 224."""
    if train and augment:
        return T.Compose([
            # scale=(0.5, 1.0): vùng cắt ít nhất 50% ảnh. Mặc định (0.08, 1.0) cắt quá nhỏ, nhiều ảnh mất hẳn
            # con vật (phát hiện ở bước sanity check, notebook 02 mục 3.2)
            T.RandomResizedCrop(img_size, scale=tuple(crop_scale)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class PetDataset(Dataset):
    def __init__(self, split, transform=None):
        self.df = pd.read_csv(SPLIT_DIR / f'{split}.csv')
        self.files = self.df['file'].tolist()
        self.labels = self.df['label'].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(IMG_DIR / self.files[i]).convert('RGB')   # 3 ảnh RGBA cũng về RGB
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def get_classes():
    """Danh sách 37 tên giống theo thứ tự nhãn 0..36."""
    df = pd.concat([pd.read_csv(SPLIT_DIR / f'{s}.csv') for s in ('train', 'val', 'test')])
    return df.drop_duplicates('label').sort_values('label')['class'].tolist()
