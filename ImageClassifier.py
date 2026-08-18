"""
=============================================================================
Laboratori XNDL Final - Classificació d'imatges 32x32 (14 categories)
=============================================================================

JUSTIFICACIÓ DE LES DECISIONS DE DISSENY:

1. Arquitectura (Half-ResNet18):
   Un model Multi-Layer Perceptron (fully connected) pla ignora l'estructura espacial. 
   Per solucionar-ho, hem implementat una xarxa convolucional (CNN) basada en ResNet18. 
   Com que treballem amb imatges petites (32x32) i en escala de grisos (1 canal), 
   una ResNet18 estàndard té masses paràmetres, afavoreix l'overfitting i triga massa. 
   Per això hem dividit el nombre de canals per dos (32 -> 64 -> 128 -> 256). Això 
   manté la capacitat de detectar patrons (de vores a formes complexes) 
   però accelera dràsticament l'entrenament per complir el límit de 5 minuts.

2. Prevenció d'Overfitting i Data Augmentation:
   Com que entrenem des de zero sense pesos pre-entrenats, el risc de memoritzar 
   el dataset d'entrenament és alt. Hem afegit:
   - RandomAffine, RandomCrop i RandomHorizontalFlip: Simulen variacions naturals de càmera.
   - RandomErasing: Oculta parts de la imatge forçant la xarxa a fixar-se en tot l'objecte.
   - Dropout (0.5) i Label Smoothing (0.2): Eviten que el model depengui de neurones 
     individuals o estigui massa segur de les seves prediccions.

3. Optimització per convergir (5 minuts):
   - Optimizer i Scheduler: Usem AdamW (bona regularització de pesos) juntament amb 
     OneCycleLR. OneCycleLR puja el learning rate molt ràpid al principi per escapar 
     de mínims locals i el baixa progressivament al final per consolidar el coneixement.
   - AMP (Automatic Mixed Precision) i Memory Format (channels_last): Redueixen l'ús de 
     memòria VRAM i acceleren l'entrenament a la GPU, permetent un Batch Size massiu (2048).

4. Tècniques per millorar l'Accuracy (Inferencia i Validació):
   - SWA (Stochastic Weight Averaging): Durant els últims 10 epochs fem la mitjana 
     dels pesos. Això ens porta al centre d'una vall de mínim més plana i generalitzable.
   - TTA (Test-Time Augmentation): En fase de test, el model prediu sobre 10 vistes 
     diferents de la mateixa imatge (desplaçaments i reflexos) i en fa la mitjana. 
     Això millora la robustesa de la decisió final.
=============================================================================
"""

import os, time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np                        
from torch.utils.data import DataLoader, Dataset 
from torchvision import transforms
from torch.optim.swa_utils import AveragedModel, update_bn
import random

# ======================================================================
# HIPERPARÀMETRES I CONFIGURACIÓ
# ======================================================================
DATA_DIR    = os.getenv("DATA_DIR", "/scratch/nas/1/PDI/xndl0/Laboratori_XNDL_final/data_npz")
BATCH_SIZE  = 2048
EPOCHS      = 115   
LR          = 1e-2
SWA_START   = 100  
TIME_LIMIT  = 5 * 60 # Restricció estricta de 5 minuts
VAL_START_EPOCH = EPOCHS - int(EPOCHS * 0.2) + 1  
SEED        = 11 

# Fixem la llavor per assegurar la reproductibilitat de l'experiment
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

if device.type == 'cuda':
    # Activem cudnn.benchmark per permetre a PyTorch triar l'algorisme de convolució més ràpid
    torch.backends.cudnn.benchmark = True

# ======================================================================
# PIPELINES DE DADES (DATA AUGMENTATION)
# ======================================================================
# Transformacions intenses per combatre l'overfitting al no tenir pre-entrenament
gpu_transforms = transforms.Compose([
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.Normalize((0.5,), (0.5,)),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.1), value=0)
])

gpu_val_transforms = transforms.Compose([
    transforms.Normalize((0.5,), (0.5,)),
])

class NpzImageDataset(Dataset):
    def __init__(self, npz_path, transform=None):
        data = np.load(npz_path)
        self.images = data["images"]
        self.labels = data["labels"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Convertim imatges a float32 i escalem entre 0 i 1 
        img = self.images[idx].astype(np.float32) / 255.0
        # Afegim la dimensió de canal (1x32x32) per ser compatible amb CNNs
        img = torch.from_numpy(img).unsqueeze(0)
        label = int(self.labels[idx])
        return img, label

# Càrrega ràpida a memòria: num_workers=2 i pin_memory=True transfereixen dades més ràpid a la GPU
train_ds = NpzImageDataset(os.path.join(DATA_DIR, "train.npz"))
val_ds   = NpzImageDataset(os.path.join(DATA_DIR, "val.npz"))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

with open(os.path.join(DATA_DIR, "classes.txt"), "r") as f:
    classes = [line.strip() for line in f.readlines()]

n_classes = len(classes)
print(f"Classes ({n_classes}): {classes}")
print(f"Train: {len(train_ds):,}  |  Val: {len(val_ds):,}\n")

# ======================================================================
# ARQUITECTURA: HALF-RESNET18
# ======================================================================
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.SiLU(inplace=True) # SiLU sol rendir lleugerament millor que ReLU en xarxes profundes
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.SiLU(inplace=True)

        self.shortcut = nn.Sequential()
        # Si canvien les dimensions espacials o el número de canals, adaptem la connexió residual (skip connection)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x) # Suma residual clau de ResNet
        out = self.act2(out)
        return out

class HalfResNet18(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.use_tta = True

        # Capa d'entrada: Comencem amb 32 canals en lloc dels 64 habituals (Half-ResNet)
        self.prep = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Extracció de característiques espacials: Downsampling progressiu (32 -> 16 -> 8 -> 4)
        self.layer1 = self._make_layer(32, 32, blocks=2, stride=1)   # Mida: 32x32
        self.layer2 = self._make_layer(32, 64, blocks=2, stride=2)   # Mida: 16x16  
        self.layer3 = self._make_layer(64, 128, blocks=2, stride=2)  # Mida: 8x8
        self.layer4 = self._make_layer(128, 256, blocks=2, stride=2) # Mida: 4x4
        
        # Classificador final
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), 
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes)
        )

        self.eval()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [BasicBlock(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _forward_logits(self, x):
        """Passada endavant estàndard de la xarxa que retorna els logits directes."""
        x = self.prep(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.classifier(x)

    def forward(self, x):
        if self.training or not self.use_tta:
            # MODE ENTRENAMENT: Passada normal directa (sense TTA)
            return self._forward_logits(x)
        else:
            # MODE PREDICCIÓ / EVALUACIÓ: TTA Avançat de 10 vistes integrat al model
            # Ens dona millor estabilitat sumant probabilitats de diverses perspectives
            
            # Vista 1: Base (Original)
            prob_sum = self._forward_logits(x).softmax(dim=1)
            
            # Vista 2: Mirall (Horizontal Flip)
            prob_sum += self._forward_logits(torch.flip(x, dims=[3])).softmax(dim=1)
            
            # Vistes 3-10: 4 Desplaçaments espacials + els seus respectius flips
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                x_shift = torch.roll(x, shifts=(dx, dy), dims=(2, 3))
                prob_sum += self._forward_logits(x_shift).softmax(dim=1)
                prob_sum += self._forward_logits(torch.flip(x_shift, dims=[3])).softmax(dim=1)
            
            # Calculem la probabilitat mitjana de l'ensemble de vistes
            prob_avg = prob_sum / 10.0
            
            # Retornem en format logaritme (pseudo-logits) per garantir compatibilitat total 
            # amb CrossEntropyLoss, argmax() o operacions de Softmax posteriors.
            return torch.log(prob_avg.clamp(min=1e-12))

# Inicialització del model i SWA optimitzant format de memòria per tensors d'imatge a Pytorch
model = HalfResNet18(n_classes).to(device, memory_format=torch.channels_last)
swa_model = AveragedModel(model)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Paràmetres entrenables: {n_params:,}\n")

# ======================================================================
# OPTIMITZACIÓ I ENTRENAMENT
# ======================================================================
# Label smoothing "suavitza" les etiquetes correctes, reduint excessiva confiança
criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
# AdamW amb weight decay aplicat directament als pesos i no als gradients
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-2)
# AdamW amb weight decay aplicat directament als pesos i no als gradients
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LR, steps_per_epoch=len(train_loader),
    epochs=EPOCHS, pct_start=0.2 # Arribem al LR màxim al 20% de l'entrenament
)
scaler = torch.cuda.amp.GradScaler() # Necessari pel Automatic Mixed Precision (AMP)

def evaluate(m, loader, apply_tta=False):
    """Funció per avaluar l'accuracy amb opció a activar el Test-Time Augmentation."""
    m.eval()
    
    # Suport pel SWA model o el model normal
    base_model = m.module if hasattr(m, 'module') else m
    original_tta_state = base_model.use_tta
    base_model.use_tta = apply_tta
    
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device, non_blocking=True, memory_format=torch.channels_last), labels.to(device, non_blocking=True)
            imgs = gpu_val_transforms(imgs)
            # Avaluació amb AMP per estalviar VRAM sense perdre capacitat predictiva
            with torch.cuda.amp.autocast():
                out  = m(imgs)
                loss = criterion(out, labels)
            loss_sum += loss.item() * len(labels)
            correct  += (out.argmax(1) == labels).sum().item()
            total    += len(labels)
            
    base_model.use_tta = original_tta_state
    
    return correct / total, loss_sum / total

print(f"La validació comenzarà a l'epoch {VAL_START_EPOCH}")
print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>7}  {'SWA?':>5}")
print("─" * 72)

best_val_acc = 0.0
t_start = time.time()

for epoch in range(1, EPOCHS + 1):
    if time.time() - t_start > TIME_LIMIT:
        print(f"Temps exhaurit abans de l'epoch {epoch}. Aturant.")
        break

    model.train()
    correct, total, loss_sum = 0, 0, 0.0

    for imgs, labels in train_loader:
        # Control del temps límit 
        if time.time() - t_start > TIME_LIMIT:
            print(f"Temps exhaurit abans de l'epoch {epoch}. Aturant.")
            break

        imgs, labels = imgs.to(device, non_blocking=True, memory_format=torch.channels_last), labels.to(device, non_blocking=True)
        imgs = gpu_transforms(imgs)
        optimizer.zero_grad(set_to_none=True) # set_to_none=True allibera lleugerament memòria

        # Passada forward i càlcul de pèrdua en Mixed Precision (FP16/FP32 combinat)
        with torch.cuda.amp.autocast():
            out  = model(imgs)
            loss = criterion(out, labels)

        # Retropagació escalada per evitar el 'underflow' del gradient en FP16
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step() # Actualització constant del learning rate (OneCycleLR)

        loss_sum += loss.item() * len(labels)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += len(labels)

    if total == 0:
        break

    train_acc  = correct / total
    train_loss = loss_sum / total
    
    # Avaluació tardana per estalviar còmput    
    if epoch >= VAL_START_EPOCH:
        val_acc, val_loss = evaluate(model, val_loader, apply_tta=False)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "./best_model.pt")
        
        val_loss_str = f"{val_loss:>8.4f}"
        val_acc_str  = f"{val_acc:>6.2%}"
    else:
        val_loss_str = f"{'---':>8}"
        val_acc_str  = f"{'---':>7}"
    
    # Control d'incorporació al model Stochastic Weight Averaging
    using_swa = epoch >= SWA_START
    if using_swa:
        swa_model.update_parameters(model)

    print(f"{epoch:>5}  {train_loss:>10.4f}  {train_acc:>8.2%}  "
          f"{val_loss_str}  {val_acc_str}  {'swa' if using_swa else '':>5}")

print(f"Temps entrenament: {time.time()-t_start:.0f}s")

# ======================================================================
# ACTUALITZACIÓ BATCH NORM PER A SWA I AVALUACIÓ FINAL
# ======================================================================
class WrappedLoader:
    """Wrapper ràpid per recalcular estadístiques de BatchNorm sobre dades augmentades."""

    def __init__(self, loader, transform):
        self.loader = loader
        self.transform = transform

    def __iter__(self):
        for imgs, labels in self.loader:
            imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last)
            imgs = self.transform(imgs)
            yield imgs, labels
            
    def __len__(self):
        return len(self.loader)
    
# El model SWA necessita actualitzar les mitjanes dels blocs BatchNorm abans de test
transformed_loader = WrappedLoader(train_loader, gpu_transforms)
update_bn(transformed_loader, swa_model, device=device)

# Avaluació final detallada fent servir TTA
print("\n── Resultats finals (Half-ResNet18 amb TTA integrat al Forward) ──")
base_tta_acc, _ = evaluate(model,     val_loader, apply_tta=True)
swa_tta_acc,  _ = evaluate(swa_model, val_loader, apply_tta=True)

print(f"Model base (amb 10-TTA automàtic):  {base_tta_acc:.2%}")
print(f"Model SWA  (amb 10-TTA automàtic):  {swa_tta_acc:.2%}")

# Guardar millor model
if swa_tta_acc >= base_tta_acc:
    torch.save(swa_model.module.state_dict(), "./best_model.pt")
    print("\nGuardat: model SWA (inclou TTA en l'eval)")
else:
    torch.save(model.state_dict(), "./best_model.pt")
    print("\nGuardat: model base (inclou TTA en l'eval)")

