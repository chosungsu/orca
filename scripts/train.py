from __future__ import print_function
import os
import re
import glob
import json
import random
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from albumentations.core.transforms_interface import ImageOnlyTransform

from pytorch_metric_learning import losses
from sklearn.metrics import accuracy_score
import faiss

warnings.filterwarnings(action='ignore')
plt.ion()

# ==========================================
# 0. 경로 및 환경 설정
# ==========================================
DATA_DIR = '/data'

CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 50,
    'LEARNING_RATE': 5e-6,
    'EMBEDDING': 768,
    'BATCH_SIZE': 24,
    'SEED': 42,
    'SAVE_IMAGE': True
}

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. FAISS 기반 KNeighborsClassifier 수정
# ==========================================
class KNeighborsClassifier:
    def __init__(self, n_neighbors=5, metric='cosine'):
        self.k = n_neighbors
        self.metric = metric
        self.index = None
        self.y = None

    def fit(self, X, y):
        X = X.astype(np.float32)
        if self.metric == 'cosine':
            # Cosine 유사도를 위해 L2 Normalization 후 Inner Product 사용
            faiss.normalize_L2(X)
            self.index = faiss.IndexFlatIP(X.shape[1])
        else:
            self.index = faiss.IndexFlatL2(X.shape[1])
            
        self.index.add(X)
        self.y = np.array(y)

    def predict(self, X):
        X = X.astype(np.float32)
        if self.metric == 'cosine':
            faiss.normalize_L2(X)
            
        distances, indices = self.index.search(X, k=self.k)
        votes = self.y[indices]
        predictions = np.array([np.argmax(np.bincount(x)) for x in votes])
        return predictions

# ==========================================
# 2. Custom Dataset & Augmentations
# ==========================================
class CustomDataset(Dataset):
    def __init__(self, img_path_list, label_list=None, transforms=None):
        self.img_path_list = img_path_list
        self.label_list = label_list
        self.transforms = transforms

    def __getitem__(self, index):
        img_path = self.img_path_list[index]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found at path: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transforms is not None:
            image = self.transforms(image=image)['image']

        if self.label_list is not None:
            label = self.label_list[index]
            return image, label
        else:
            return image

    def __len__(self):
        return len(self.img_path_list)

# Cutout 함수 정의
def custom_cutout_v1(img):
    x_center = img.shape[1] // 2
    img[:, :x_center, :] = 0
    return img

def custom_cutout_v2(img):
    y_center = img.shape[0] // 2
    img[:y_center, :, :] = 0
    return img

def custom_cutout_v3(img):
    x_center = img.shape[1] // 2
    img[:, x_center:, :] = 0
    return img

def custom_cutout_v4(img):
    y_center = img.shape[0] // 2
    img[y_center:, :, :] = 0
    return img

def custom_cutout_v5(img):
    y_center = img.shape[0] // 2
    x_center = img.shape[1] // 2
    ratio = np.random.uniform(0.1, 0.25)
    x_erase = int(img.shape[1] * ratio)
    y_erase = int(img.shape[0] * ratio)
    img[y_center - y_erase : y_center + y_erase, x_center - x_erase : x_center + x_erase, :] = 0
    return img

class CustomCutout_v1(ImageOnlyTransform):
    def apply(self, img, **params): return custom_cutout_v1(img)

class CustomCutout_v2(ImageOnlyTransform):
    def apply(self, img, **params): return custom_cutout_v2(img)

class CustomCutout_v3(ImageOnlyTransform):
    def apply(self, img, **params): return custom_cutout_v3(img)

class CustomCutout_v4(ImageOnlyTransform):
    def apply(self, img, **params): return custom_cutout_v4(img)

class CustomCutout_v5(ImageOnlyTransform):
    def apply(self, img, **params): return custom_cutout_v5(img)
    
# ==========================================
# 3. 데이터 로드 및 COCO JSON 파싱
# ==========================================
# 3-1. Train DataFrame 구축
all_img_list = sorted(
    glob.glob(os.path.join(DATA_DIR, 'train', '*.png')) +
    glob.glob(os.path.join(DATA_DIR, 'train', '*.jpg'))
)

def extract_numeric_label(path):
    filename = os.path.basename(path)
    match = re.search(r'^\d+', filename)
    return int(match.group()) if match else 0

df = pd.DataFrame({'img_path': all_img_list})
df['label'] = df['img_path'].apply(extract_numeric_label)

if df['label'].min() == 1:
    df['label'] = df['label'] - 1

# 3-2. COCO Validation JSON 파싱 및 output_df 생성 (경로 수정 적용)
def load_coco_validation_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
        
    annotations_by_img_id = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        annotations_by_img_id[ann["image_id"]].append(ann)
        
    valid_imgs = []
    for img in coco_data.get("images", []):
        img_id = img["id"]
        img_anns = annotations_by_img_id.get(img_id, [])
        valid_imgs.append({
            "id": img_id,
            "file_name": img["file_name"],
            "annotations": img_anns
        })
    return valid_imgs

json_file_path = os.path.join(DATA_DIR, "validation1_10_coco_remapped_ver2.json")
valid_imgs = load_coco_validation_data(json_file_path)

val_rows = []
missing_count = 0

for item in valid_imgs:
    # 무조건 /data/valid/ 디렉토리 기준으로 경로 지정
    img_path = os.path.join(DATA_DIR, 'valid', item['file_name'])
    
    # 1. 파일이 실제로 존재하는 경우만 추가
    if os.path.exists(img_path):
        label = item['annotations'][0]['category_id'] if item['annotations'] else 0
        val_rows.append({'img_path': img_path, 'label': label})
    else:
        missing_count += 1

output_df = pd.DataFrame(val_rows)

print(f"✅ 검증 데이터 로드 완료: 총 {len(output_df)}개 (누락되어 제외된 이미지: {missing_count}개)")

# 2. 라벨 보정 (0부터 연속된 정수 인덱스로 매핑)
# Train 데이터 라벨과의 일관성을 유지하기 위해 필요시 인코딩 적용
if output_df['label'].min() == 1:
    output_df['label'] = output_df['label'] - 1

print(f"Validation Label Range: {output_df['label'].min()} ~ {output_df['label'].max()}")

# ==========================================
# 4. Transform 및 ConcatDataset 준비
# ==========================================
valid_transform = A.Compose([
    A.PadIfNeeded(min_height=384, min_width=384, p=1.0),
    A.CenterCrop(CFG['IMG_SIZE'], CFG['IMG_SIZE'], p=1.0),
    A.Resize(CFG['IMG_SIZE'], CFG['IMG_SIZE']),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0),
    ToTensorV2()
])

valid_dataset = CustomDataset(
    img_path_list=output_df['img_path'].values, 
    label_list=output_df['label'].values, 
    transforms=valid_transform
)

embed_transform1 = A.Compose([
    A.Resize(CFG['IMG_SIZE'], CFG['IMG_SIZE']),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0),
    ToTensorV2()
])

embed_transform2 = A.Compose([
    A.Resize(CFG['IMG_SIZE'] * 2, CFG['IMG_SIZE'] * 2),
    A.RandomCrop(CFG['IMG_SIZE'], CFG['IMG_SIZE'], p=1.0),
    A.Resize(CFG['IMG_SIZE'], CFG['IMG_SIZE']),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.Rotate(p=0.5),
    ToTensorV2()
])

cutout_transforms = [CustomCutout_v1, CustomCutout_v2, CustomCutout_v3, CustomCutout_v4, CustomCutout_v5]
embed_datasets = [
    CustomDataset(df['img_path'].values, df['label'].values, embed_transform1),
    CustomDataset(df['img_path'].values, df['label'].values, embed_transform2)
]

for cutout_cls in cutout_transforms:
    tf = A.Compose([
        A.Resize(CFG['IMG_SIZE'], CFG['IMG_SIZE']),
        cutout_cls(p=1.0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Rotate(p=0.5),
        ToTensorV2()
    ])
    embed_datasets.append(CustomDataset(df['img_path'].values, df['label'].values, tf))

embed_dataset = ConcatDataset(embed_datasets)

all_labels = df['label'].values

print("최소 라벨:", all_labels.min())
print("최대 라벨:", all_labels.max())
print("Unique 클래스 개수:", len(np.unique(all_labels)))

# ==========================================
# 5. 모델 정의 및 평가/학습 함수
# ==========================================
class DINO_FACE(nn.Module):
    def __init__(self):
        super(DINO_FACE, self).__init__()
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

    def forward(self, img):
        return self.model(img)

def get_embeddings_with_label(model, dataset):
    model.eval()
    loader = DataLoader(
        dataset, batch_size=CFG['BATCH_SIZE'], shuffle=False, 
        pin_memory=True, num_workers=0, worker_init_fn=seed_worker
    )
    
    embeddings_list, labels_list = [], []
    
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Extracting Embeddings", leave=False):
            imgs = imgs.to(device, torch.float)
            embed = model(imgs)
            embed = F.normalize(embed, p=2, dim=1)
            
            embeddings_list.append(embed.cpu().numpy())
            labels_list.append(labels.numpy())

    return np.concatenate(embeddings_list, axis=0), np.concatenate(labels_list, axis=0)

def valid_one_epoch(model, train_dataset, valid_dataset):
    model.eval()
    with torch.no_grad():
        train_embed, train_labels = get_embeddings_with_label(model, train_dataset)
        valid_embed, valid_labels = get_embeddings_with_label(model, valid_dataset)
        
        clf = KNeighborsClassifier(n_neighbors=5, metric='cosine')
        clf.fit(train_embed, train_labels)
        valid_preds = clf.predict(valid_embed)

        score = accuracy_score(valid_labels, valid_preds)
    return score

def train_one_epoch(model, train_loader, optimizer, loss_optim, ang_loss_fn, scaler):
    model.train()
    running_ang_loss = []
    prog_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc="Training")
    
    for batch, (imgs, labels) in prog_bar:
        optimizer.zero_grad()
        loss_optim.zero_grad()
        
        imgs = imgs.to(device, torch.float)
        labels = labels.to(device, torch.long)

        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            embed = model(imgs)
            loss = ang_loss_fn(embed, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.step(loss_optim)
        scaler.update()

        running_ang_loss.append(loss.item())
        prog_bar.set_description(f"ang_loss: {np.mean(running_ang_loss):.4f}")

    return np.mean(running_ang_loss)

def train(model, train_dataset, valid_dataset):
    # 라벨 범위가 0~109 이므로 클래스 수는 110개
    num_classes = len(np.unique(df['label'].values))
    
    # dinov2_vitb14는 EMBEDDING_SIZE = 768
    ang_loss_fn = losses.ArcFaceLoss(
        num_classes=num_classes, 
        embedding_size=CFG['EMBEDDING'], 
        margin=20
    ).to(device)
    
    loss_optim = torch.optim.AdamW(ang_loss_fn.parameters(), lr=CFG["LEARNING_RATE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["LEARNING_RATE"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=10, T_mult=1, verbose=False)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    train_loader = DataLoader(
        train_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=True, 
        drop_last=True, pin_memory=True, num_workers=0, worker_init_fn=seed_worker
    )

    best_val_score = 0.0
    best_model_state = None

    for e in range(1, CFG['EPOCHS'] + 1):
        print(f"\n--- Epoch {e}/{CFG['EPOCHS']} ---")
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_optim, ang_loss_fn, scaler)
        
        if e % 10 == 0 or e == CFG['EPOCHS']:
            valid_score = valid_one_epoch(model, train_dataset, valid_dataset)
            print(f"Epoch {e} Validation Accuracy (K-NN): {valid_score:.4f}")
            
            if best_val_score < valid_score:
                best_val_score = valid_score
                raw_model = model.module if isinstance(model, nn.DataParallel) else model
                best_model_state = raw_model.state_dict().copy()
                print(f"--> Saved Best Model Checkpoint at Epoch {e} (Score: {best_val_score:.4f})")

        scheduler.step()

    return best_model_state, model, ang_loss_fn

# ==========================================
# 6. 실행 및 모델 가중치 저장
# ==========================================
model2 = DINO_FACE().to(device)
if torch.cuda.device_count() > 1:
    model2 = torch.nn.DataParallel(model2)

best_model_state, final_model, loss_func = train(model2, embed_dataset, valid_dataset)

raw_final_model = final_model.module if isinstance(final_model, nn.DataParallel) else final_model

save_checkpoint_path = os.path.join(DATA_DIR, 'vitb_checkpoint_additional_v3_emb768_b24_e50_final.pt')
torch.save({
    'model_state_dict': raw_final_model.state_dict(),
    'best_model_state_dict': best_model_state,
    'loss_func_state_dict': loss_func.state_dict()
}, save_checkpoint_path)

print(f"\nModel successfully saved at: {save_checkpoint_path}")