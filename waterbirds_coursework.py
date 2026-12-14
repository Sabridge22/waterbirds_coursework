import os, random, time, json, zipfile
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from wilds import get_dataset
from wilds.common.data_loaders import get_eval_loader

# ─── display ───
try:
    from IPython.display import display as _ipy_display
    def display(df): _ipy_display(df)
except ImportError:
    def display(df):
        print(df.to_string() if hasattr(df, "to_string") else df)

# ─── ПУТИ И НАСТРОЙКИ ───
OUTPUT_DIR = Path("./waterbirds_results")
CKPT_DIR = OUTPUT_DIR / "checkpoints"
FIG_DIR = OUTPUT_DIR / "figures"
DATA_DIR = Path("./data")  # Локальная папка с датасетом
for d in (OUTPUT_DIR, CKPT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUTPUT_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
_log_file = open(LOG_PATH, "w", encoding="utf-8")

def log(*args, **kwargs):
    msg = " ".join(str(a) for a in args)
    print(msg, **kwargs)
    _log_file.write(msg + "\n")
    _log_file.flush()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Device: {device} | Torch: {torch.__version__}")

BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAYS = [1e-5, 1e-3, 1e-1]
SEEDS = [0, 1, 2]
DRO_ETA = 0.01
PATIENCE = 5
DROPOUT_P = 0.5
NOISE_STD = 0.1
NUM_WORKERS = 0 if os.name == "nt" else 2

GROUP_NAMES = ["landbird/land", "landbird/water", "waterbird/land", "waterbird/water"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def set_seed(seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def set_rng_state(s):
    if s is None: return
    random.setstate(s["python"]); np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if torch.cuda.is_available() and s.get("cuda") is not None:
        torch.cuda.set_rng_state_all(s["cuda"])

set_seed(0)
log("OUTPUT:", OUTPUT_DIR.resolve())

# ══════════════════════════════════════════════════════════
# ЭТАП 0: ЗАГРУЗКА ДАННЫХ
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("Загрузка локального датасета (download=False)")
log("=" * 70)
dataset = get_dataset(dataset="waterbirds", root_dir=str(DATA_DIR), download=False)

train_data = dataset.get_subset("train")
val_data = dataset.get_subset("val")
test_data = dataset.get_subset("test")

def group_ids(subset):
    return (2 * subset.y_array.long() + subset.metadata_array[:, 0].long()).long()

group_count_rows = []
for name, s in [("train", train_data), ("val", val_data), ("test", test_data)]:
    cnt = torch.bincount(group_ids(s), minlength=4)
    log(f"{name}: {cnt.tolist()}")
    for g, gn in enumerate(GROUP_NAMES):
        group_count_rows.append({"split": name, "group_id": g, "group": gn, "count": int(cnt[g])})
group_counts_df = pd.DataFrame(group_count_rows)
assert (len(train_data), len(val_data), len(test_data)) == (4795, 1199, 5794), \
    "Размеры split не совпадают с официальными!"
log("Размеры split: OK")

# ══════════════════════════════════════════════════════════
# ЭТАП 1: ПРЕОБРАЗОВАНИЯ И ЗАГРУЗЧИКИ ДАННЫХ
# ══════════════════════════════════════════════════════════
def make_train_tf(strong=False):
    if strong: # Для strong augmentation (в экспериментах с регуляризацией)
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    # Стандартная аугментация для всех базовых экспериментов
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_data.transform = make_train_tf(False)
val_data.transform = eval_tf
test_data.transform = eval_tf

val_loader = get_eval_loader("standard", val_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
test_loader = get_eval_loader("standard", test_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
pin = torch.cuda.is_available()

def make_train_loader(mode, seed):
    """
    Если mode='balanced', создаем WeightedRandomSampler.
    Если mode='erm' или 'dro', используется обычный shuffle.
    """
    g = torch.Generator(); g.manual_seed(seed)
    if mode == "balanced":
        gids = 2 * train_data.y_array + train_data.metadata_array[:, 0]
        counts = torch.bincount(gids, minlength=4).float()
        weights = (1.0 / counts)[gids] # Веса обратно пропорциональны частоте группы
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True, generator=g)
        return torch.utils.data.DataLoader(
            train_data, batch_size=BATCH_SIZE, sampler=sampler,
            num_workers=NUM_WORKERS, generator=g, pin_memory=pin)
    
    # Для ERM и DRO: обычный перемешанный датасет
    return torch.utils.data.DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, generator=g, pin_memory=pin)

# ══════════════════════════════════════════════════════════
# ЭТАП 2: МОДЕЛЬ И ОЦЕНКА
# ══════════════════════════════════════════════════════════
def build_model(dropout_p=0.0):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = (nn.Sequential(nn.Dropout(dropout_p), nn.Linear(512, 2))
            if dropout_p > 0 else nn.Linear(512, 2))
    # Замораживаем все слои, кроме layer4 и fc
    for name, p in m.named_parameters():
        if "layer4" not in name and "fc" not in name:
            p.requires_grad = False
    return m.to(device)

def train_mode_bn_frozen(m):
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.eval() # Замораживаем статистики BatchNorm

def state_trainable(m):
    return {n: p.detach().cpu().clone() for n, p in m.named_parameters() if p.requires_grad}

def load_state(m, s):
    full = m.state_dict(); full.update(s); m.load_state_dict(full)

_m = build_model()
log(f"Всего: {sum(p.numel() for p in _m.parameters()):,} | "
    f"Обучаемых: {sum(p.numel() for p in _m.parameters() if p.requires_grad):,}")
del _m
if torch.cuda.is_available(): torch.cuda.empty_cache()

@torch.no_grad()
def evaluate(m, loader, with_wilds=False):
    m.eval()
    P, Y, M = [], [], []
    for x, y, meta in loader:
        P.append(m(x.to(device)).argmax(1).cpu()); Y.append(y.cpu()); M.append(meta.cpu())
    p, y, meta = torch.cat(P), torch.cat(Y), torch.cat(M)
    g = (2 * y + meta[:, 0]).long()
    gacc = {i: (p[g == i] == y[g == i]).float().mean().item() for i in range(4)}
    out = {"avg": (p == y).float().mean().item(),
           "worst": min(gacc.values()), "group_accs": gacc,
           "preds": p, "targets": y, "groups": g, "metadata": meta}
    if with_wilds:
        try:
            wres, _ = dataset.eval(p, y, meta)
            out["adj_acc_avg"] = float(wres.get("adj_acc_avg", float("nan")))
            out["acc_wg"] = float(wres.get("acc_wg", out["worst"]))
            out["wilds_group_accs"] = {
                k: float(v) for k, v in wres.items() if k.startswith("acc_y:")}
        except Exception as e:
            log(f"[WILDS fail] {e}")
            out["adj_acc_avg"] = None
            out["acc_wg"] = out["worst"]
            out["wilds_group_accs"] = {}
    return out

# ══════════════════════════════════════════════════════════
# ЭТАП 3: КЛАСС GROUP DRO (ИСПОЛЬЗУЕТСЯ ТОЛЬКО ДЛЯ MODE='DRO')
# ══════════════════════════════════════════════════════════
class GroupDRO:
    """Этот класс реализует логику обновления весов групп для метода DRO."""
    def __init__(self, n=4, eta=0.01):
        self.q = torch.ones(n, device=device) / n
        self.eta, self.n = eta, n

    def loss(self, logits, y, groups, crit):
        present = torch.unique(groups)
        losses = torch.stack([crit(logits[groups == g], y[groups == g]) for g in present])
        qp = self.q[present]
        return (qp * losses).sum() / qp.sum().clamp_min(1e-12), losses, present

    def update(self, losses, present):
        with torch.no_grad():
            self.q[present] *= torch.exp(self.eta * losses.detach())
            self.q /= self.q.sum()

def safe_load(p):
    try: return torch.load(p, map_location="cpu", weights_only=False)
    except TypeError: return torch.load(p, map_location="cpu")

CFG_KEYS = ["mode", "wd", "seed", "regularizer", "dropout_p", "noise_std",
            "augmentation", "patience", "batch_size", "lr", "momentum", "epochs", "dro_eta"]

# ══════════════════════════════════════════════════════════
# ЭТАП 4: ФУНКЦИЯ ОБУЧЕНИЯ (ОБУЧАЮТСЯ ВСЕ МЕТОДЫ)
# ══════════════════════════════════════════════════════════
def train_model(mode, wd, seed, regularizer="none", run_name=""):
    set_seed(seed)
    dropout_p = DROPOUT_P if regularizer == "dropout" else 0.0
    noise_std = NOISE_STD if regularizer == "noise" else 0.0
    strong = regularizer == "augmentation"
    patience = PATIENCE if regularizer == "early_stopping" else None

    cfg = {"mode": mode, "wd": float(wd), "seed": int(seed),
           "regularizer": regularizer, "dropout_p": dropout_p,
           "noise_std": noise_std, "augmentation": strong, "patience": patience,
           "batch_size": BATCH_SIZE, "lr": LR,
           "momentum": MOMENTUM, "epochs": EPOCHS, "dro_eta": DRO_ETA}

    ckpt = CKPT_DIR / f"{run_name}.pt"
    start_ep, history = 0, []
    best_w = [-1.0, None, 0]; best_a = [-1.0, None, 0]; no_imp = 0
    saved = None

    if ckpt.exists():
        saved = safe_load(ckpt)
        if all(saved.get("config", {}).get(k) == cfg[k] for k in CFG_KEYS):
            if saved.get("completed"):
                log(f"[LOAD] {run_name}"); return saved
            log(f"[RESUME] {run_name} с эпохи {saved['last_epoch']}")
            start_ep = saved["last_epoch"]; history = saved["history"]
            best_w = [saved["best_worst"], saved["best_worst_state"], saved["best_worst_ep"]]
            best_a = [saved["best_avg"], saved["best_avg_state"], saved["best_avg_ep"]]
            no_imp = saved["no_improve"]
        else:
            log(f"[MISMATCH] {run_name}"); ckpt.unlink()

    train_data.transform = make_train_tf(strong)
    
    # 1. ВЫБИРАЕТСЯ ЗАГРУЗЧИК (Balanced или обычный)
    loader = make_train_loader(mode, seed)
    
    model = build_model(dropout_p=dropout_p)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=LR, momentum=MOMENTUM, weight_decay=wd)
    crit = nn.CrossEntropyLoss()
    
    # 2. ИНИЦИАЛИЗИРУЕТСЯ DRO (если mode='dro')
    dro = GroupDRO(eta=DRO_ETA) if mode == "dro" else None

    if start_ep > 0:
        load_state(model, saved["last_state"])
        opt.load_state_dict(saved["optimizer_state"])
        if dro is not None and saved.get("dro_q") is not None:
            dro.q = saved["dro_q"].to(device)
        set_rng_state(saved.get("rng_state"))

    t0 = time.time()
    try:
        for ep in range(start_ep, EPOCHS):
            train_mode_bn_frozen(model)
            tot_loss, tot_n = 0.0, 0
            for x, y, meta in loader:
                x, y, meta = x.to(device), y.to(device), meta.to(device)
                g = (2 * y + meta[:, 0]).long()
                if noise_std > 0: x = x + noise_std * torch.randn_like(x)
                opt.zero_grad(); logits = model(x)
                
                # 3. ВЫБИРАЕТСЯ ФУНКЦИЯ ПОТЕРЬ (DRO или стандартная CrossEntropy)
                if mode == "dro":
                    loss, gl, present = dro.loss(logits, y, g, crit)
                    loss.backward(); opt.step(); dro.update(gl, present)
                else:
                    # Это стандартный ERM или Balanced. Просто CrossEntropy.
                    loss = crit(logits, y); loss.backward(); opt.step()
                    
                tot_loss += loss.item() * x.size(0); tot_n += x.size(0)

            val = evaluate(model, val_loader)
            history.append({"epoch": ep + 1, "train_loss": tot_loss / max(tot_n, 1),
                            "val_avg": val["avg"], "val_worst": val["worst"]})

            if val["worst"] > best_w[0]:
                best_w = [val["worst"], state_trainable(model), ep + 1]; no_imp = 0
            else: no_imp += 1
            if val["avg"] > best_a[0]:
                best_a = [val["avg"], state_trainable(model), ep + 1]

            if (ep + 1) % 5 == 0 or ep == 0 or ep == EPOCHS - 1:
                log(f"[{run_name}] ep{ep+1:02d}/{EPOCHS} "
                    f"loss={tot_loss/tot_n:.3f} val_avg={val['avg']:.3f} val_worst={val['worst']:.3f}")

            torch.save({
                "config": {**cfg, "epochs_completed": len(history)},
                "completed": False, "last_epoch": ep + 1,
                "last_state": state_trainable(model),
                "optimizer_state": opt.state_dict(),
                "dro_q": dro.q.cpu() if dro else None,
                "history": history,
                "best_worst": best_w[0], "best_worst_state": best_w[1], "best_worst_ep": best_w[2],
                "best_avg": best_a[0], "best_avg_state": best_a[1], "best_avg_ep": best_a[2],
                "no_improve": no_imp,
                "rng_state": get_rng_state(),
            }, ckpt)

            if patience is not None and no_imp >= patience:
                log(f"[{run_name}] early stop на эпохе {ep+1}"); break
    except KeyboardInterrupt:
        log(f"\n[INTERRUPT] {run_name} прерван. Прогресс в {ckpt.name}, можно продолжить.")
        raise

    result = {"run_name": run_name,
              "config": {**cfg, "epochs_completed": len(history)},
              "history": history,
              "best_worst": best_w[0], "best_worst_state": best_w[1], "best_worst_ep": best_w[2],
              "best_avg": best_a[0], "best_avg_state": best_a[1], "best_avg_ep": best_a[2],
              "completed": True, "elapsed_sec": time.time() - t0}
    torch.save(result, ckpt)
    del model, opt, loader
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    log(f"[{run_name}] готово за {result['elapsed_sec']/60:.1f} мин")
    return result

def test_state(r, state_key="best_worst_state", with_wilds=True):
    dp = DROPOUT_P if r["config"]["regularizer"] == "dropout" else 0.0
    m = build_model(dropout_p=dp)
    load_state(m, r[state_key]); m.eval()
    out = evaluate(m, test_loader, with_wilds=with_wilds)
    del m
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {k: v for k, v in out.items() if k not in ("preds", "targets", "groups", "metadata")}

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 1: GRID SEARCH (ОБУЧАЮТСЯ ВСЕ МЕТОДЫ)
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 1: Grid search")
log("=" * 70)
grid = []
# цикл по трем методам ERM, Balanced, DRO обучаются по очереди.
for mode in ["erm", "balanced", "dro"]:
    for wd in WEIGHT_DECAYS:
        # Вызывается один и тот же train_model, но с разным mode
        grid.append(train_model(mode, wd, 0, run_name=f"grid_{mode}_wd{wd:.0e}"))

grid_df = pd.DataFrame([{
    "mode": r["config"]["mode"], "wd": r["config"]["wd"],
    "val_worst": r["best_worst"], "val_avg": r["best_avg"],
    "best_ep_w": r["best_worst_ep"], "best_ep_a": r["best_avg_ep"],
} for r in grid])
display(grid_df.sort_values("val_worst", ascending=False).reset_index(drop=True))

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 2: 3 SEED (ОБУЧЕНИЕ ЛУЧШИХ КОНФИГУРАЦИЙ НА РАЗНЫХ СИДАХ)
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 2: 3 seed для лучшего wd каждого метода")
log("=" * 70)
best_wd_by_mode = {}
for mode in ["erm", "balanced", "dro"]:
    sub = [r for r in grid if r["config"]["mode"] == mode]
    best_wd_by_mode[mode] = max(sub, key=lambda r: r["best_worst"])["config"]["wd"]
log(f"Best wd per mode: {best_wd_by_mode}")

core_runs = []
for mode in ["erm", "balanced", "dro"]:
    wd = best_wd_by_mode[mode]
    for seed in SEEDS:
        if seed == 0:
            r = next(rr for rr in grid if rr["config"]["mode"] == mode and rr["config"]["wd"] == wd)
        else:
            # Снова вызываем train_model с тем же mode, но с новым seed
            r = train_model(mode, wd, seed, run_name=f"core_{mode}_wd{wd:.0e}_s{seed}")
        core_runs.append(r)

by_mode = defaultdict(list)
for r in core_runs: by_mode[r["config"]["mode"]].append(r)

mode_mean = {m: {"mean_worst": np.mean([r["best_worst"] for r in runs]),
                 "std_worst":  np.std([r["best_worst"] for r in runs], ddof=1),
                 "mean_avg":   np.mean([r["best_avg"] for r in runs])}
             for m, runs in by_mode.items()}
for m, s in mode_mean.items():
    log(f"{m:9s}: mean val_worst = {s['mean_worst']:.4f} ± {s['std_worst']:.4f}")

best_mode = max(mode_mean,
                key=lambda m: (mode_mean[m]["mean_worst"], mode_mean[m]["mean_avg"]))
best_wd = best_wd_by_mode[best_mode]
log(f"\n>>> Best mode = {best_mode}, wd = {best_wd}")

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 3: РЕГУЛЯРИЗАТОРЫ (ОБУЧЕНИЕ DRO С РАЗНЫМИ РЕГУЛЯРИЗАЦИЯМИ)
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log(f"PART 3: Регуляризаторы × 3 seed на {best_mode}")
log("=" * 70)
REGULARIZERS = ["early_stopping", "dropout", "noise", "augmentation"]
reg_runs = {reg: [] for reg in REGULARIZERS}
for reg in REGULARIZERS:
    for seed in SEEDS:
        # Тут mode всегда best_mode (DRO), но меняется параметр regularizer
        reg_runs[reg].append(train_model(best_mode, best_wd, seed, regularizer=reg,
                                         run_name=f"reg_{reg}_s{seed}"))

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 4: АНСАМБЛЬ
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 4: Ансамбль")
log("=" * 70)
best_mode_runs = sorted([r for r in core_runs if r["config"]["mode"] == best_mode],
                        key=lambda r: r["config"]["seed"])

@torch.no_grad()
def eval_ensemble(runs, loader, with_wilds=False):
    ms = []
    for r in runs:
        m = build_model(); load_state(m, r["best_worst_state"]); m.to(device).eval(); ms.append(m)
    P, Y, M = [], [], []
    for x, y, meta in loader:
        probs = torch.stack([torch.softmax(m(x.to(device)), 1) for m in ms]).mean(0)
        P.append(probs.argmax(1).cpu()); Y.append(y.cpu()); M.append(meta.cpu())
    p, y, meta = torch.cat(P), torch.cat(Y), torch.cat(M)
    g = (2 * y + meta[:, 0]).long()
    gacc = {i: (p[g == i] == y[g == i]).float().mean().item() for i in range(4)}
    out = {"avg": (p == y).float().mean().item(), "worst": min(gacc.values()),
           "group_accs": gacc}
    if with_wilds:
        try:
            wres, _ = dataset.eval(p, y, meta)
            out["adj_acc_avg"] = float(wres.get("adj_acc_avg", float("nan")))
            out["acc_wg"] = float(wres.get("acc_wg", out["worst"]))
        except Exception as e:
            out["adj_acc_avg"] = None; out["acc_wg"] = out["worst"]
    del ms
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return out

ens_val = eval_ensemble(best_mode_runs, val_loader, with_wilds=False)
ens_test = eval_ensemble(best_mode_runs, test_loader, with_wilds=True)
log(f"Ensemble: val_worst={ens_val['worst']:.4f} | "
    f"test_worst={ens_test['worst']:.4f}, test_avg={ens_test['avg']:.4f}")

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 5: ТАБЛИЦЫ
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 5: Финальный тест")
log("=" * 70)

for r in core_runs:
    r["test_worst_sel"] = test_state(r, "best_worst_state", with_wilds=True)
    r["test_avg_sel"] = test_state(r, "best_avg_state", with_wilds=False)
# Результаты каждого отдельного seed
seed_rows = []

for r in core_runs:
    test = r["test_worst_sel"]

    seed_rows.append({
        "Method": r["config"]["mode"],
        "Seed": r["config"]["seed"],
        "Val worst": r["best_worst"],
        "Test worst": test["worst"],
        "Test average": test["avg"],
        "Landbird/land": test["group_accs"][0],
        "Landbird/water": test["group_accs"][1],
        "Waterbird/land": test["group_accs"][2],
        "Waterbird/water": test["group_accs"][3]
    })

seed_df = pd.DataFrame(seed_rows)
display(seed_df.sort_values(["Method", "Seed"]).round(4))
for reg in REGULARIZERS:
    for r in reg_runs[reg]:
        r["test_worst_sel"] = test_state(r, "best_worst_state", with_wilds=True)

def ms(vals):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    return np.mean(vals), (np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

def fmt(v, s): return f"{v:.4f}±{s:.4f}"

core_summary = pd.DataFrame([{
    "mode": m,
    "val_worst": fmt(*ms([r["best_worst"] for r in runs])),
    "val_avg": fmt(*ms([r["best_avg"] for r in runs])),
    "test_worst_sel_worst": fmt(*ms([r["test_worst_sel"]["worst"] for r in runs])),
    "test_worst_sel_avg":   fmt(*ms([r["test_avg_sel"]["worst"] for r in runs])),
    "test_avg_sel_worst":   fmt(*ms([r["test_worst_sel"]["avg"] for r in runs])),
    "test_avg_sel_avg":     fmt(*ms([r["test_avg_sel"]["avg"] for r in runs])),
} for m, runs in by_mode.items()])
display(core_summary)

reg_rows = []
bw_runs = best_mode_runs
reg_rows.append({
    "method": f"Baseline ({best_mode})", "n": 3,
    "val_worst": fmt(*ms([r["best_worst"] for r in bw_runs])),
    "test_worst": fmt(*ms([r["test_worst_sel"]["worst"] for r in bw_runs])),
    "test_avg": fmt(*ms([r["test_worst_sel"]["avg"] for r in bw_runs])),
})
for reg in REGULARIZERS:
    runs = reg_runs[reg]
    reg_rows.append({
        "method": reg, "n": 3,
        "val_worst": fmt(*ms([r["best_worst"] for r in runs])),
        "test_worst": fmt(*ms([r["test_worst_sel"]["worst"] for r in runs])),
        "test_avg": fmt(*ms([r["test_worst_sel"]["avg"] for r in runs])),
    })
reg_rows.append({
    "method": "Ensemble", "n": 1,
    "val_worst": f"{ens_val['worst']:.4f}",
    "test_worst": f"{ens_test['worst']:.4f}",
    "test_avg": f"{ens_test['avg']:.4f}",
})
reg_df = pd.DataFrame(reg_rows)
display(reg_df)

def grp(name, accs):
    return {"method": name, **{GROUP_NAMES[i]: f"{accs[i]:.4f}" for i in range(4)}}

group_rows = [grp(f"Baseline ({best_mode})",
                  {i: np.mean([r["test_worst_sel"]["group_accs"][i] for r in bw_runs])
                   for i in range(4)})]
for reg in REGULARIZERS:
    group_rows.append(grp(reg,
        {i: np.mean([r["test_worst_sel"]["group_accs"][i] for r in reg_runs[reg]])
         for i in range(4)}))
group_rows.append(grp("Ensemble", ens_test["group_accs"]))
group_df = pd.DataFrame(group_rows)
display(group_df)

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 6: ГРАФИКИ И ПРИМЕРЫ КАРТИНОК
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 6: графики и примеры картинок")
log("=" * 70)

for f in FIG_DIR.glob("*.png"): f.unlink()

modes = ["erm", "balanced", "dro"]
labels = ["ERM", "Balanced", "DRO"]

def parse_mean(s):
    s = str(s)
    return float(s.split("±")[0]) if "±" in s else float(s)

# ─── FIG 1: Кривые методов + регуляризаций (seed 0) ───
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

for m, lbl in zip(modes, labels):
    r = next(rr for rr in grid if rr["config"]["mode"] == m and rr["config"]["wd"] == best_wd_by_mode[m])
    h = pd.DataFrame(r["history"])
    axes[0].plot(h["epoch"], h["val_worst"], label=lbl, linewidth=2)
axes[0].set(title="Сравнение методов (seed 0)", xlabel="Epoch", ylabel="Worst Accuracy")
axes[0].legend(); axes[0].grid(alpha=0.3)

base_run = next(r for r in grid if r["config"]["mode"] == best_mode and r["config"]["wd"] == best_wd)
h = pd.DataFrame(base_run["history"])
axes[1].plot(h["epoch"], h["val_worst"], label="Baseline DRO", linewidth=2.5)
for reg in REGULARIZERS:
    h = pd.DataFrame(reg_runs[reg][0]["history"])
    axes[1].plot(h["epoch"], h["val_worst"], label=reg, alpha=0.8)
axes[1].set(title=f"Регуляризации на {best_mode}", xlabel="Epoch", ylabel="Worst Accuracy")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_curves.png", dpi=150)
plt.close()
log("fig1_curves.png")

# ─── FIG 2: Столбики методов ───
vals_v  = [parse_mean(core_summary[core_summary["mode"] == m].iloc[0]["val_worst"]) for m in modes]
vals_tw = [parse_mean(core_summary[core_summary["mode"] == m].iloc[0]["test_worst_sel_worst"]) for m in modes]
vals_ta = [parse_mean(core_summary[core_summary["mode"] == m].iloc[0]["test_avg_sel_worst"]) for m in modes]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, vals, title in zip(axes, [vals_v, vals_tw, vals_ta],
                            ["Val worst-group", "Test worst-group", "Test average"]):
    ax.bar(labels, vals)
    ax.set_title(title); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_methods_bars.png", dpi=150)
plt.close()
log("fig2_methods_bars.png")

# ─── FIG 3: Столбики регуляризаций ───
reg_plot_df = reg_df[reg_df["method"] != "Ensemble"].copy()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col, title in zip(axes, ["val_worst", "test_worst"],
                           ["Val worst-group", "Test worst-group"]):
    ax.bar(reg_plot_df["method"], [parse_mean(x) for x in reg_plot_df[col]])
    ax.set_title(title); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_reg_bars.png", dpi=150)
plt.close()
log("fig3_reg_bars.png")

# ─── FIG 4: Подбор weight decay ───
fig, ax = plt.subplots(figsize=(10, 6))
for m, lbl in zip(modes, labels):
    ys = [grid_df[(grid_df["mode"] == m) & np.isclose(grid_df["wd"], wd)].iloc[0]["val_worst"]
          for wd in WEIGHT_DECAYS]
    ax.plot(WEIGHT_DECAYS, ys, marker="o", label=lbl)
ax.set_xscale("log")
ax.set_xlabel("Weight decay"); ax.set_ylabel("Val worst-group accuracy")
ax.set_title("Подбор weight decay")
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_weight_decay.png", dpi=150)
plt.close()
log("fig4_weight_decay.png")

# ─── ПРЕДСКАЗАНИЯ ДЛЯ ПРИМЕРОВ ───
log("Загрузка предсказаний для картинок...")

def get_preds(r):
    dp = DROPOUT_P if r["config"]["regularizer"] == "dropout" else 0.0
    m = build_model(dropout_p=dp)
    load_state(m, r["best_worst_state"]); m.eval()
    P, Y, G = [], [], []
    with torch.no_grad():
        for x, y, meta in test_loader:
            P.append(m(x.to(device)).argmax(1).cpu())
            Y.append(y.cpu())
            G.append((2 * y + meta[:, 0]).long().cpu())
    del m
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return torch.cat(P), torch.cat(Y), torch.cat(G)

preds_dict = {}
targets, groups = None, None

# Методы
for mode, name in [("erm", "ERM"), ("balanced", "Balanced"), ("dro", "DRO")]:
    r = next(rr for rr in grid if rr["config"]["mode"] == mode and rr["config"]["wd"] == best_wd_by_mode[mode])
    p, y, g = get_preds(r)
    preds_dict[name] = p
    if targets is None:
        targets, groups = y, g

# Регуляризации (seed 0)
for reg in REGULARIZERS:
    p, _, _ = get_preds(reg_runs[reg][0])
    preds_dict[reg] = p

# Индексы: где ERM ошибается, DRO прав
idx_by_group = {}
for g_id in range(4):
    found = None
    for i in range(len(targets)):
        if groups[i] == g_id and preds_dict["ERM"][i] != targets[i] and preds_dict["DRO"][i] == targets[i]:
            found = i; break
    if found is None:
        found = next(i for i in range(len(targets)) if groups[i] == g_id)
    idx_by_group[g_id] = found

# ─── FIG 5: ERM vs Balanced vs DRO ───
fig, axes = plt.subplots(4, 3, figsize=(12, 14))
for row, g_id in enumerate(range(4)):
    idx = idx_by_group[g_id]
    img_tensor, _, _ = test_data[idx]
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * np.array(STD) + np.array(MEAN), 0, 1)
    for col, name in enumerate(["ERM", "Balanced", "DRO"]):
        ax = axes[row, col]
        ax.imshow(img); ax.axis("off")
        pred = preds_dict[name][idx].item()
        ok = (pred == targets[idx].item())
        true_lbl = "waterbird" if targets[idx] == 1 else "landbird"
        pred_lbl = "waterbird" if pred == 1 else "landbird"
        result_txt = "Верно" if ok else "Ошибка"
        ax.set_title(f"{name}\nИстина: {true_lbl}\nПред: {pred_lbl} ({result_txt})",
                     fontsize=10, color="green" if ok else "red")
    axes[row, 0].text(-0.15, 0.5, GROUP_NAMES[g_id],
                       transform=axes[row, 0].transAxes,
                       rotation=90, va="center", ha="right", fontsize=11)
plt.suptitle("Сравнение методов: ERM vs Balanced vs DRO", fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_examples_methods.png", dpi=150)
plt.close()
log("fig5_examples_methods.png")

# ─── FIG 6: Регуляризации ───
fig, axes = plt.subplots(4, 5, figsize=(18, 14))
reg_names_plot = ["DRO"] + REGULARIZERS
for row, g_id in enumerate(range(4)):
    idx = idx_by_group[g_id]
    img_tensor, _, _ = test_data[idx]
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * np.array(STD) + np.array(MEAN), 0, 1)
    for col, name in enumerate(reg_names_plot):
        ax = axes[row, col]
        ax.imshow(img); ax.axis("off")
        pred = preds_dict[name][idx].item()
        ok = (pred == targets[idx].item())
        true_lbl = "waterbird" if targets[idx] == 1 else "landbird"
        pred_lbl = "waterbird" if pred == 1 else "landbird"
        disp = "Baseline DRO" if name == "DRO" else name
        result_txt = "Верно" if ok else "Ошибка"
        ax.set_title(f"{disp}\nИстина: {true_lbl}\nПред: {pred_lbl} ({result_txt})",
                     fontsize=9, color="green" if ok else "red")
    axes[row, 0].text(-0.12, 0.5, GROUP_NAMES[g_id],
                       transform=axes[row, 0].transAxes,
                       rotation=90, va="center", ha="right", fontsize=11)
plt.suptitle("Сравнение регуляризаций на базе DRO", fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_examples_regularizers.png", dpi=150)
plt.close()
log("fig6_examples_regularizers.png")

# ─── FIG 7: Ошибки лучшей модели (DRO) ───
idx_errors = {}
for g_id in range(4):
    for i in range(len(targets)):
        if groups[i] == g_id and preds_dict["DRO"][i] != targets[i]:
            idx_errors[g_id] = i; break

if idx_errors:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for col, g_id in enumerate(range(4)):
        ax = axes[col]
        if g_id in idx_errors:
            idx = idx_errors[g_id]
            img_tensor, _, _ = test_data[idx]
            img = img_tensor.cpu().numpy().transpose(1, 2, 0)
            img = np.clip(img * np.array(STD) + np.array(MEAN), 0, 1)
            ax.imshow(img); ax.axis("off")
            pred = preds_dict["DRO"][idx].item()
            true_lbl = "waterbird" if targets[idx] == 1 else "landbird"
            pred_lbl = "waterbird" if pred == 1 else "landbird"
            ax.set_title(f"{GROUP_NAMES[g_id]}\nИстина: {true_lbl}\nDRO: {pred_lbl} (Ошибка)",
                          fontsize=10, color="darkred")
        else:
            ax.axis("off"); ax.set_title(f"{GROUP_NAMES[g_id]}\n(нет ошибок)", fontsize=10)
    plt.suptitle("Ошибки лучшей модели (Group DRO)", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_errors_best_model.png", dpi=150)
    plt.close()
    log("fig7_errors_best_model.png")

# ══════════════════════════════════════════════════════════
# ЧАСТЬ 7: СОХРАНЕНИЕ
# ══════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("PART 7: сохранение")
log("=" * 70)

grid_df.to_csv(OUTPUT_DIR / "01_grid.csv", index=False)
core_summary.to_csv(OUTPUT_DIR / "02_core_summary.csv", index=False)
reg_df.to_csv(OUTPUT_DIR / "03_regularization.csv", index=False)
group_counts_df.to_csv(OUTPUT_DIR / "04_group_counts.csv", index=False)
group_df.to_csv(OUTPUT_DIR / "05_group_accuracies.csv", index=False)

uniq = {}
for r in grid + core_runs + [x for v in reg_runs.values() for x in v]:
    uniq[r["run_name"]] = r
hist = [{"run_name": r["run_name"], **r["config"], **h}
        for r in uniq.values() for h in r["history"]]
pd.DataFrame(hist).to_csv(OUTPUT_DIR / "06_history.csv", index=False)

try:
    with pd.ExcelWriter(OUTPUT_DIR / "results.xlsx", engine="xlsxwriter") as w:
        grid_df.to_excel(w, "grid", index=False)
        core_summary.to_excel(w, "core", index=False)
        reg_df.to_excel(w, "regularization", index=False)
        group_df.to_excel(w, "groups", index=False)
        group_counts_df.to_excel(w, "group_counts", index=False)
    log("Excel: " + str(OUTPUT_DIR / "results.xlsx"))
except Exception as e:
    log(f"[Excel fail] {e}")

zip_path = Path("./waterbirds_results.zip")
if zip_path.exists(): zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUTPUT_DIR.rglob("*"):
        if f.is_file() and CKPT_DIR not in f.parents:
            z.write(f, arcname=str(f.relative_to(OUTPUT_DIR)))
log(f"ZIP: {zip_path.resolve()}")

log("\n" + "═" * 70)
log("ГОТОВО")
log("═" * 70)
log(f"Результаты:  {(OUTPUT_DIR / 'results.xlsx').resolve()}")
log(f"Графики:     {FIG_DIR.resolve()}")
log(f"ZIP:         {zip_path.resolve()}")
_log_file.close()