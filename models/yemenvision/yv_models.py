"""YemenVision — النماذج (PyTorch): هياكل عملاقة مفتوحة المصدر + LoRA + ReID + مصنّف الفئات + قارئ اللوحات CRNN-CTC."""
from __future__ import annotations
import os, re, sys, json, math, time, copy, random, collections, hashlib, shutil
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFilter
import torchvision.transforms as T
import torch.utils.checkpoint
from yv_core import status, save_json, load_json
from yv_logic import eval_reid, boot_ci_map, re_ranking, wilson, reject_threshold, expected_calibration_error, levenshtein, normalize_ar, hamming_groups, split_groups

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def amp_dtype():
    return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

def load_rgb(p):
    with Image.open(p) as im: return im.convert('RGB')

def snap_res(res, patch):
    return max(patch, int(round(res / patch)) * patch)

# ============================================================ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features)); self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in self.base.parameters(): p.requires_grad_(False)
    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale

def apply_lora(module, r=16, alpha=32, targets=('qkv', 'proj', 'fc1', 'fc2', 'q_proj', 'k_proj', 'v_proj')):
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets: setattr(module, name, LoRALinear(child, r, alpha)); n += 1
        else: n += apply_lora(child, r, alpha, targets)
    return n

# ============================================================ هيكل ViT (timm) مع تدريب جزئي + LoRA
class TimmViT(nn.Module):
    """ViT من timm (DINOv2/CLIP/…): كتل مجمَّدة بلا تدرّج + آخر n كتل بـ LoRA (يوفّر ذاكرة كبيرة). المخرج = [CLS ‖ متوسط الرقع]."""
    def __init__(self, name, res=224, n_trainable=0, lora_r=16, lora_alpha=32, grad_ckpt=True, pretrained=True):
        super().__init__()
        import timm
        self.name, self.grad_ckpt = name, grad_ckpt
        self.m = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=res)
        cfg = getattr(self.m, 'pretrained_cfg', {}) or {}
        self.mean, self.std = tuple(cfg.get('mean', IN_MEAN)), tuple(cfg.get('std', IN_STD))
        self.res = res
        for p in self.m.parameters(): p.requires_grad_(False)
        self.is_vit = hasattr(self.m, 'blocks') and hasattr(self.m, '_pos_embed') and hasattr(self.m, 'patch_embed')
        depth = len(self.m.blocks) if self.is_vit else 0
        self.k = max(0, depth - n_trainable) if self.is_vit else 0
        self.n_trainable = n_trainable if self.is_vit else 0
        if self.n_trainable > 0:
            for b in self.m.blocks[self.k:]:
                if lora_r > 0: apply_lora(b, lora_r, lora_alpha)
                else:
                    for p in b.parameters(): p.requires_grad_(True)
            for p in self.m.norm.parameters(): p.requires_grad_(True)
        e = getattr(self.m, 'embed_dim', None) or self.m.num_features
        self.dim = 2 * e if self.is_vit else e
    def forward(self, x):
        m = self.m
        if not self.is_vit:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.n_trainable > 0): return m(x)
        x = m.patch_embed(x); x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)
        if hasattr(m, 'norm_pre'): x = m.norm_pre(x)
        if self.k > 0:
            with torch.no_grad():
                for b in m.blocks[:self.k]: x = b(x)
        for b in m.blocks[self.k:]:
            x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False) if (self.grad_ckpt and self.training and torch.is_grad_enabled()) else b(x)
        x = m.norm(x)
        return torch.cat([x[:, 0], x[:, m.num_prefix_tokens:].mean(1)], 1)

class OpenCLIPFrozen(nn.Module):
    def __init__(self, spec_id, res=224):
        super().__init__()
        import open_clip
        name, tag = spec_id.split('|')
        self.m, _, _ = open_clip.create_model_and_transforms(name, pretrained=tag); self.m.eval()
        for p in self.m.parameters(): p.requires_grad_(False)
        self.mean, self.std, self.res = CLIP_MEAN, CLIP_STD, res
        with torch.no_grad(): self.dim = self.m.encode_image(torch.zeros(1, 3, res, res)).shape[1]
    @torch.no_grad()
    def forward(self, x): return self.m.encode_image(x)

def build_backbone(spec, n_trainable=0, lora_r=16, lora_alpha=32, grad_ckpt=True):
    k = spec['kind']
    if k == 'openclip': return OpenCLIPFrozen(spec['id'], spec.get('res', 224))
    res = spec.get('res', 224); m = TimmViT(spec['id'], res, n_trainable, lora_r, lora_alpha, grad_ckpt, pretrained=spec.get('pretrained', True)); return m

def make_tfms(res, mean, std, train=False, erase=0.5):
    if not train: return T.Compose([T.Resize((res, res), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(mean, std)])
    return T.Compose([T.Resize((res, res), interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip(0.5), T.Pad(res // 16, padding_mode='edge'), T.RandomCrop(res),
                      T.RandomApply([T.ColorJitter(0.35, 0.35, 0.3, 0.04)], 0.8), T.RandomApply([T.RandomAffine(6, translate=(0.04, 0.04), scale=(0.92, 1.08))], 0.5),
                      T.RandomApply([T.Lambda(lowres_aug)], 0.3), T.RandomApply([T.GaussianBlur(5, (0.3, 1.6))], 0.2), T.ToTensor(), T.Normalize(mean, std), T.RandomErasing(erase, value='random')])

def lowres_aug(im):
    w, h = im.size; s = random.uniform(0.25, 0.6)
    return im.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR).resize((w, h), Image.BICUBIC)

# ============================================================ ReID
def batch_hard_triplet(emb, y, margin):
    d = 1 - emb @ emb.T; same = y[:, None] == y[None, :]
    dp = d.masked_fill(~same, -1).max(1).values; dn = d.masked_fill(same, 9).min(1).values
    return F.relu(dp - dn + margin).mean()

def circle_loss(emb, y, m, gamma):
    s = emb @ emb.T; same = y[:, None] == y[None, :]; eye = torch.eye(len(y), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    ap = F.relu(1 + m - s.detach()); an = F.relu(s.detach() + m)
    lp = (-gamma * ap * (s - (1 - m))).masked_fill(~pos, -1e4); ln = (gamma * an * (s - m)).masked_fill(~neg, -1e4)
    ok = pos.any(1) & neg.any(1)
    return F.softplus(torch.logsumexp(lp, 1) + torch.logsumexp(ln, 1))[ok].mean() if ok.any() else s.sum() * 0

class ReIDNet(nn.Module):
    def __init__(self, backbone, out_dim=768, n_ids=0):
        super().__init__()
        self.backbone = backbone
        self.fc = nn.Sequential(nn.LayerNorm(backbone.dim), nn.Linear(backbone.dim, out_dim))
        self.bn = nn.BatchNorm1d(out_dim); self.bn.bias.requires_grad_(False)
        self.cls = nn.Linear(out_dim, n_ids, bias=False) if n_ids else None
    def forward(self, x):
        f = self.fc(self.backbone(x).float()); g = self.bn(f)
        return F.normalize(f, dim=1), g, (self.cls(g) if self.cls is not None else None)
    @torch.no_grad()
    def embed(self, x): return F.normalize(self.bn(self.fc(self.backbone(x).float())), dim=1)
    def export_state(self):
        train_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if (not k.startswith('backbone.')) or k in train_names or k.endswith(('.A', '.B'))}

class _ImgDS(torch.utils.data.Dataset):
    def __init__(self, paths, labels=None, tfm=None): self.p, self.y, self.t = list(paths), labels, tfm
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        try: im = load_rgb(self.p[i])
        except Exception: im = Image.new('RGB', (224, 224))
        x = self.t(im); return (x, int(self.y[i]) if self.y is not None else -1, i)

class PKBatchSampler(torch.utils.data.Sampler):
    """P هوية × K صورة؛ أوزان الهويات تسمح بمضاعفة سحب هوياتك اليمنية."""
    def __init__(self, labels, P, K, steps, id_weights=None, seed=0):
        self.by = collections.defaultdict(list)
        for i, y in enumerate(labels): self.by[int(y)].append(i)
        self.ids = sorted(self.by); self.P, self.K, self.steps, self.seed, self.epoch = min(P, len(self.ids)), K, steps, seed, 0
        w = np.array([id_weights.get(i, 1.0) if id_weights else 1.0 for i in self.ids], float); self.w = w / w.sum()
    def set_epoch(self, e): self.epoch = e
    def __len__(self): return self.steps
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.steps):
            chosen = rng.choice(len(self.ids), size=self.P, replace=False, p=self.w); idx = []
            for c in chosen:
                pool = self.by[self.ids[c]]; idx += list(rng.choice(pool, self.K, replace=len(pool) < self.K))
            yield [int(i) for i in idx]

@torch.no_grad()
def embed_paths(model, paths, tfm, device, bs=128, flip=True, workers=4):
    model.eval(); dl = torch.utils.data.DataLoader(_ImgDS(paths, None, tfm), batch_size=bs, shuffle=False, num_workers=workers, pin_memory=(device == 'cuda'))
    out = np.zeros((len(paths), model.bn.num_features), np.float32); dt = amp_dtype()
    for x, _, idx in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type='cuda' if device == 'cuda' else 'cpu', dtype=dt, enabled=(device == 'cuda')):
            e = model.embed(x)
            if flip: e = F.normalize(e + model.embed(torch.flip(x, dims=[3])), dim=1)
        out[idx.numpy()] = e.float().cpu().numpy()
    return out

def make_val_split(df, frac=0.08, min_ids=8, seed=0):
    """يعزل هويات تحقق من التدريب (بالهوية) للاختيار النزيه لأفضل epoch دون لمس الاختبار."""
    ids = sorted(df.pid.unique()); rng = np.random.default_rng(seed); rng.shuffle(ids)
    nv = max(min_ids, int(len(ids) * frac)) if len(ids) >= 3 * min_ids else 0
    val_ids = set(ids[:nv]); tr = df[~df.pid.isin(val_ids)].reset_index(drop=True); va = df[df.pid.isin(val_ids)].reset_index(drop=True)
    if len(va):
        q_idx = va.groupby(['pid', 'cam']).head(1).index; q = va.loc[q_idx]; g = va.drop(q_idx)
        return tr, q.reset_index(drop=True), g.reset_index(drop=True)
    return tr, None, None

def train_reid(df_train, cfg, out_dir, device, budget_h=None, sync_dir=None, user_prefixes=('yem',), seed=0, log=print):
    """df_train: أعمدة path,pid,cam,dataset. cfg: backbone spec + مفاتيح التدريب. يستأنف تلقائيًا من reid_last.pt."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); t_start = time.time()
    if sync_dir:      # جلسة جديدة (القرص المحلي فارغ): استرجع آخر checkpoint من التخزين الدائم
        for f in ('reid_last.pt', 'reid_best.pt'):
            if (Path(sync_dir) / f).is_file() and not (out_dir / f).is_file(): shutil.copy2(Path(sync_dir) / f, out_dir / f)
    tr, vq, vg = make_val_split(df_train, seed=seed)
    pids = sorted(tr.pid.unique()); pid2i = {p: i for i, p in enumerate(pids)}; y = tr.pid.map(pid2i).values
    spec = cfg['backbone']; bb = build_backbone(spec, cfg['n_trainable'], cfg['lora_r'], cfg['lora_alpha'], cfg.get('grad_ckpt', True))
    model = ReIDNet(bb, cfg['embed_dim'], len(pids)).to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad); n_all = sum(p.numel() for p in model.parameters())
    log(f'ReID: {spec["id"]} | قابل للتدريب {n_tr/1e6:.1f}M من {n_all/1e6:.0f}M | هويات={len(pids)} صور={len(tr)}')
    res = bb.res; mean, std = bb.mean, bb.std
    tf_tr, tf_ev = make_tfms(res, mean, std, True), make_tfms(res, mean, std, False)
    P, K = cfg['P'], cfg['K']; steps = max(2, min(cfg.get('max_steps_per_epoch', 800), len(tr) // (P * K)))
    idw = {pid2i[p]: (cfg.get('user_weight', 3.0) if str(p).startswith(tuple(user_prefixes)) else 1.0) for p in pids}
    sampler = PKBatchSampler(y, P, K, steps, idw, seed)
    dl = torch.utils.data.DataLoader(_ImgDS(tr.path.values, y, tf_tr), batch_sampler=sampler, num_workers=cfg.get('workers', 4), pin_memory=(device == 'cuda'), persistent_workers=cfg.get('workers', 4) > 0)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
    opt = torch.optim.AdamW([{'params': bb_params, 'lr': cfg['lr_backbone']}, {'params': head_params, 'lr': cfg['lr_head']}], weight_decay=cfg['wd'])
    E = cfg['epochs']; total = E * steps; warm = steps
    base_lrs = [cfg['lr_backbone'], cfg['lr_head']]
    def set_lr(it):
        f = (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))
        for g, b in zip(opt.param_groups, base_lrs): g['lr'] = b * max(f, 0.01)
    use_scaler = (device == 'cuda' and amp_dtype() == torch.float16); scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    last, best_p = out_dir / 'reid_last.pt', out_dir / 'reid_best.pt'; ep0, best_map, hist = 0, -1.0, []
    sig = hashlib.md5(json.dumps({'b': spec, 'd': cfg['embed_dim'], 'n': len(pids), 'nt': cfg['n_trainable'], 'r': cfg['lora_r']}, sort_keys=True).encode()).hexdigest()
    if last.is_file():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        if ck.get('sig') == sig:
            model.load_state_dict(ck['state'], strict=False); opt.load_state_dict(ck['opt']); ep0, best_map, hist = ck['epoch'], ck['best_map'], ck.get('hist', []); log(f'⏯️ استئناف ReID من epoch {ep0}')
        else: log('⚠️ checkpoint قديم غير متوافق مع الإعداد الحالي — تدريب من الصفر')
    def evaluate():
        if vq is None: return float('nan')
        eq, eg = embed_paths(model, vq.path.values, tf_ev, device, workers=cfg.get('workers', 4)), embed_paths(model, vg.path.values, tf_ev, device, workers=cfg.get('workers', 4))
        return eval_reid(1 - eq @ eg.T, vq.pid.values, vq.cam.values, vg.pid.values, vg.cam.values)['mAP']
    stopped_early = False; it = ep0 * steps; dt = amp_dtype()
    for ep in range(ep0, E):
        model.train(); sampler.set_epoch(ep); tot, n = 0.0, 0; t0 = time.time()
        for x, yy, _ in dl:
            set_lr(it); it += 1; x, yy = x.to(device, non_blocking=True), yy.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda' if device == 'cuda' else 'cpu', dtype=dt, enabled=(device == 'cuda')):
                emb, g, logit = model(x)
            loss = F.cross_entropy(logit.float(), yy, label_smoothing=cfg['label_smooth']) + batch_hard_triplet(emb.float(), yy, cfg['margin']) + 0.5 * circle_loss(F.normalize(g.float(), dim=1), yy, cfg['circle_m'], cfg['circle_gamma'])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0); scaler.step(opt); scaler.update()
            tot += float(loss); n += 1
            if budget_h and (time.time() - t_start) / 3600 > budget_h: stopped_early = True; break
        m = evaluate() if ((ep + 1) % cfg.get('eval_every', 2) == 0 or ep == E - 1 or stopped_early) else float('nan')
        hist.append({'epoch': ep + 1, 'loss': tot / max(n, 1), 'val_mAP': m, 'sec': time.time() - t0}); log(f'epoch {ep+1:3d}/{E} loss={tot/max(n,1):.4f} val_mAP={m:.4f} ({time.time()-t0:.0f}s)')
        if not math.isnan(m) and m > best_map: best_map = m; torch.save({'state': model.export_state(), 'epoch': ep + 1, 'val_mAP': m}, best_p)
        torch.save({'state': model.export_state(), 'opt': opt.state_dict(), 'epoch': ep + 1 if not stopped_early else ep, 'best_map': best_map, 'hist': hist, 'sig': sig}, last)
        if sync_dir and ((ep + 1) % cfg.get('sync_every', 2) == 0 or stopped_early or ep == E - 1):
            Path(sync_dir).mkdir(parents=True, exist_ok=True)
            for f in (last, best_p):
                if f.is_file(): torch.save(torch.load(f, map_location='cpu', weights_only=False), Path(sync_dir) / f.name)
        if stopped_early: log('⏱️ نفدت ميزانية الوقت لهذه المرحلة — حُفظ checkpoint؛ أعد تشغيل الخلية في جلسة جديدة للاستئناف'); break
    if not best_p.is_file():       # لم يتوفر تحقق صالح (هويات قليلة/كاميرا واحدة): احفظ آخر حالة كي لا ينكسر ما بعده
        torch.save({'state': model.export_state(), 'epoch': len(hist), 'val_mAP': float('nan')}, best_p)
    if sync_dir:
        Path(sync_dir).mkdir(parents=True, exist_ok=True); shutil.copy2(best_p, Path(sync_dir) / best_p.name)
    ck = torch.load(best_p, map_location='cpu', weights_only=False); model.load_state_dict(ck['state'], strict=False)
    return {'model': model, 'complete': (not stopped_early), 'epochs_done': len(hist), 'best_val_mAP': best_map, 'hist': hist, 'tfm_eval': tf_ev, 'n_ids': len(pids), 'spec': spec,
            'meta': {'backbone': spec, 'embed_dim': cfg['embed_dim'], 'res': res, 'mean': mean, 'std': std, 'n_trainable': cfg['n_trainable'], 'lora_r': cfg['lora_r'], 'lora_alpha': cfg['lora_alpha'], 'n_ids': len(pids)}}

def load_reid(meta, state_path, device):
    bb = build_backbone(meta['backbone'], meta['n_trainable'], meta['lora_r'], meta['lora_alpha'], False)
    m = ReIDNet(bb, meta['embed_dim'], meta.get('n_ids', 0)).to(device)
    ck = torch.load(state_path, map_location='cpu', weights_only=False); m.load_state_dict(ck['state'], strict=False); return m.eval()

def evaluate_reid(models_tfms, q, g, device, rerank=(20, 6, 0.3), workers=4, B=200):
    """models_tfms: [(model, tfm)] — عدة نماذج تُدمج بصماتها (تجميع). q/g: DataFrames. يقارن بدون/مع إعادة الترتيب مع فاصل ثقة."""
    def emb(df):
        parts = [embed_paths(m, df.path.values, t, device, workers=workers) for m, t in models_tfms]
        e = np.concatenate(parts, 1) / math.sqrt(len(parts)); return e
    eq, eg = emb(q), emb(g); d = 1 - eq @ eg.T
    qp, qc, gp, gc = q.pid.values, q.cam.values, g.pid.values, g.cam.values
    r = {'plain': eval_reid(d, qp, qc, gp, gc)}; r['plain']['mAP_ci95'] = boot_ci_map(d, qp, qc, gp, gc, B)
    if rerank and len(g) <= 8000:
        r['rerank'] = eval_reid(re_ranking(d, 1 - eq @ eq.T, 1 - eg @ eg.T, *rerank), qp, qc, gp, gc)
    elif rerank: r['rerank'] = 'SKIPPED_gallery_too_large'
    return r

# ============================================================ مرمّز مجمَّد (للميزات: فئات المركبة)
class FrozenEncoder:
    def __init__(self, specs, device, fp16=True):
        self.device, self.parts = device, []
        self.dt = torch.float16 if (fp16 and device == 'cuda') else torch.float32
        for s in specs:
            m = build_backbone(s, 0).to(device).eval()
            if self.dt == torch.float16: m = m.half()
            self.parts.append((s, m, make_tfms(s.get('res', 224), m.mean, m.std, False), make_tfms(s.get('res', 224), m.mean, m.std, True, erase=0.25)))
        self.dim = sum(m.dim for _, m, _, _ in self.parts)
    @torch.no_grad()
    def encode(self, pils, aug=False):
        out = []
        for s, m, tf, tfa in self.parts:
            x = torch.stack([(tfa if aug else tf)(im) for im in pils]).to(self.device).to(self.dt); f = m(x).float()
            out.append(F.normalize(f, dim=1))
        return torch.cat(out, 1).cpu().numpy()
    def encode_paths(self, paths, n_views=1, aug=False, bs=64, log=None):
        N = len(paths); X = np.zeros((N, n_views, self.dim), np.float16)
        for i in range(0, N, bs):
            ims = []
            for p in paths[i:i + bs]:
                try: ims.append(load_rgb(p))
                except Exception: ims.append(Image.new('RGB', (224, 224)))
            for v in range(n_views): X[i:i + len(ims), v] = self.encode(ims, aug=(aug and v > 0)).astype(np.float16)
            if log and (i // bs) % 50 == 0: log(f'  ميزات {i}/{N}')
        return X

# ============================================================ رأس تصنيف الفئات (هرمي) + معايرة + رفض المجهول
class ClsHead(nn.Module):
    def __init__(self, d, n_fine, n_coarse, h=1024, p=0.3):
        super().__init__(); self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(p))
        self.fine, self.coarse = nn.Linear(h, n_fine), nn.Linear(h, n_coarse)
    def forward(self, x): h = self.trunk(x); return self.fine(h), self.coarse(h)

def train_cls_head(X, y_fine, y_coarse, fine_to_coarse, splits, cfg, device, log=print, class_weights=True):
    """X: (N,V,D). splits: مصفوفة 'train'/'val'/'test' (مقسمة بالمجموعات). يعيد النموذج + معايرة + عتبة رفض + تقييم الاختبار."""
    N, V, D = X.shape; tr, va, te = [np.where(splits == s)[0] for s in ('train', 'val', 'test')]
    nf, nc = int(y_fine.max()) + 1, int(y_coarse.max()) + 1
    head = ClsHead(D, nf, nc).to(device); opt = torch.optim.AdamW(head.parameters(), lr=cfg['lr'], weight_decay=cfg['wd']); E = cfg['epochs']; BS = 256
    cnt = np.bincount(y_fine[tr], minlength=nf).astype(np.float32); w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, device=device); w = w / w.mean()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=E * math.ceil(len(tr) / BS))
    Xt = torch.from_numpy(X); yf, yc = torch.from_numpy(y_fine), torch.from_numpy(y_coarse); best, best_state, bad = 1e9, None, 0
    def logits_of(idx, view=0):
        out = []
        head.eval()
        with torch.no_grad():
            for i in range(0, len(idx), 1024): out.append(head(Xt[torch.as_tensor(idx[i:i + 1024]), view].to(device).float())[0].cpu())
        return torch.cat(out) if out else torch.zeros(0, nf)
    for ep in range(E):
        head.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            ix = torch.as_tensor(perm[i:i + BS]); v = torch.randint(0, V, (len(ix),)); x = Xt[ix, v].to(device).float(); a, b = yf[ix].to(device), yc[ix].to(device)
            lf, lc = head(x); loss = F.cross_entropy(lf, a, weight=w if class_weights else None, label_smoothing=0.1) + 0.3 * F.cross_entropy(lc, b, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if len(va) and (ep % 5 == 4 or ep == E - 1):
            vl = F.cross_entropy(logits_of(va), yf[torch.as_tensor(va)]).item()
            if vl < best - 1e-4: best, best_state, bad = vl, copy.deepcopy(head.state_dict()), 0
            else:
                bad += 1
                if bad >= 6: break
    if best_state: head.load_state_dict(best_state)
    res = {'head': head}
    if len(va):
        lv = logits_of(va); Tt = torch.ones(1, requires_grad=True); o = torch.optim.LBFGS([Tt], lr=0.1, max_iter=60)
        def closure(): o.zero_grad(); l = F.cross_entropy(lv / Tt.clamp(min=0.05), yf[torch.as_tensor(va)]); l.backward(); return l
        o.step(closure); temp = float(Tt.clamp(min=0.05)); pv = F.softmax(lv / temp, 1).numpy(); conf, pred = pv.max(1), pv.argmax(1)
        thr, cov, prec = reject_threshold(conf, pred == y_fine[va], cfg['target_precision'])
        res.update({'temperature': temp, 'reject_threshold': thr, 'val_coverage': cov, 'val_precision_at_thr': prec, 'ece_val': expected_calibration_error(conf, pred == y_fine[va])})
    else: res.update({'temperature': 1.0, 'reject_threshold': 0.5})
    if len(te) >= 5:
        pt = F.softmax(logits_of(te) / res['temperature'], 1).numpy(); conf, pred = pt.max(1), pt.argmax(1); ok = pred == y_fine[te]
        ans = conf >= res['reject_threshold']
        conf_pairs = collections.Counter((int(a), int(b)) for a, b, o_ in zip(y_fine[te], pred, ok) if not o_).most_common(8)
        res['test'] = {'n': len(te), 'top1_all': wilson(int(ok.sum()), len(te)), 'answered_frac': float(ans.mean()), 'top1_when_answered': wilson(int((ok & ans).sum()), int(ans.sum())) if ans.any() else None,
                       'top3': float(np.mean([y_fine[te][i] in np.argsort(-pt[i])[:3] for i in range(len(te))])), 'top_confusions': conf_pairs, 'ece': expected_calibration_error(conf, ok)}
    else: res['test'] = 'NOT_EVALUATED'
    return res

# ============================================================ قارئ اللوحات CRNN-CTC
class CRNN(nn.Module):
    def __init__(self, nc):
        super().__init__()
        def blk(i, o, pool): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), *([nn.MaxPool2d(pool)] if pool else []))
        self.cnn = nn.Sequential(blk(3, 64, (2, 2)), blk(64, 128, (2, 2)), blk(128, 256, None), blk(256, 256, (2, 1)), blk(256, 384, None), blk(384, 384, (2, 1)))
        self.rnn = nn.LSTM(384, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2); self.fc = nn.Linear(512, nc)
    def forward(self, x):
        f = self.cnn(x).mean(2).permute(0, 2, 1); o, _ = self.rnn(f); return self.fc(o)

def ctc_decode(logits, charset):
    p = logits.softmax(-1); conf, idx = p.max(-1); res = []
    for b in range(idx.shape[0]):
        s, cs, prev = [], [], 0
        for t in range(idx.shape[1]):
            k = int(idx[b, t])
            if k != 0 and k != prev: s.append(charset[k]); cs.append(float(conf[b, t]))
            prev = k
        res.append((''.join(s), float(np.mean(cs)) if cs else 0.0))
    return res

def plate_prep(im, H, W, train):
    im = im.convert('RGB')
    if train:
        im = T.RandomAffine(4, translate=(0.03, 0.06), scale=(0.9, 1.1), shear=6)(im); im = T.ColorJitter(0.5, 0.5, 0.4, 0.03)(im)
        if random.random() < 0.3: im = lowres_aug(im)
        if random.random() < 0.2: im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
    return torch.from_numpy(np.asarray(im.resize((W, H), Image.BICUBIC), np.float32) / 255.).permute(2, 0, 1)

def train_plate_ocr(real_df, synth_df, cfg, device, out_dir, budget_h=None, log=print, seed=0):
    """real_df/synth_df: أعمدة path,norm(النص المُطبَّع). التحقق والاختبار من اللوحات الحقيقية فقط (مقسَّمة بنص اللوحة). الاصطناعي للتهيئة فقط."""
    H, W = cfg['img_h'], cfg['img_w']; t_start = time.time(); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    have_real = real_df is not None and len(real_df) >= 60
    texts = sorted(real_df.norm.unique()) if have_real else []
    rng = random.Random(seed); rng.shuffle(texts); nt = len(texts)
    n_te = max(1, round(nt * 0.15)) if nt >= 7 else 0; n_va = max(1, round(nt * 0.15)) if nt >= 5 else 0
    te, va = set(texts[:n_te]), set(texts[n_te:n_te + n_va])
    if have_real: real_df = real_df.assign(split=real_df.norm.map(lambda t: 'test' if t in te else 'val' if t in va else 'train'))
    parts = {s: real_df[real_df.split == s].reset_index(drop=True) for s in ('train', 'val', 'test')} if have_real else {'train': real_df.iloc[:0] if real_df is not None else None, 'val': None, 'test': None}
    tr_real = parts['train'] if have_real else None
    import pandas as pd
    pieces = [d for d in (synth_df, *([tr_real] * cfg.get('real_oversample', 4) if tr_real is not None else [])) if d is not None and len(d)]
    train_df = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=['path', 'norm'])
    if len(train_df) < 50: return {'status': 'NOT_TRAINED', 'reason': 'بيانات OCR أقل من 50 صورة'}
    charset = ['<blank>'] + sorted(set(''.join(pd.concat([d.norm for d in (real_df, synth_df) if d is not None and len(d)])))); c2i = {c: i for i, c in enumerate(charset)}
    net = CRNN(len(charset)).to(device); ctc = nn.CTCLoss(blank=0, zero_infinity=True); BS = 64; E = cfg['epochs']
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=1e-4); spe = math.ceil(len(train_df) / BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=E * spe)
    cache = {}
    def img_of(p):
        if p not in cache: cache[p] = load_rgb(p)
        return cache[p]
    def run_eval(df):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(df), 128):
                x = torch.stack([plate_prep(img_of(p), H, W, False) for p in df.path.values[i:i + 128]]).to(device); out += ctc_decode(net(x).float().cpu(), charset)
        gt = list(df.norm); em = float(np.mean([a == b[0] for a, b in zip(gt, out)])) if gt else float('nan')
        cer = float(sum(levenshtein(a, b[0]) for a, b in zip(gt, out)) / max(1, sum(len(a) for a in gt))); return em, cer, out
    best, best_state, bad, stopped = 9.0, None, 0, False
    for ep in range(E):
        net.train(); perm = np.random.permutation(len(train_df))
        for i in range(0, len(perm), BS):
            sub = train_df.iloc[perm[i:i + BS]]; x = torch.stack([plate_prep(img_of(p), H, W, True) for p in sub.path.values]).to(device)
            tg = [torch.tensor([c2i[c] for c in t if c in c2i]) for t in sub.norm]; lp = net(x).log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, torch.cat(tg).to(device), torch.full((len(sub),), lp.shape[0], dtype=torch.long), torch.tensor([len(t) for t in tg]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if budget_h and (time.time() - t_start) / 3600 > budget_h: stopped = True
        if (ep % 3 == 2 or ep == E - 1 or stopped) and have_real and len(parts['val']):
            em, cer, _ = run_eval(parts['val']); log(f'OCR epoch {ep+1} val exact={em:.3f} CER={cer:.3f}')
            if cer < best: best, best_state, bad = cer, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= 6: break
        if stopped: break
    if best_state: net.load_state_dict(best_state)
    rep = {'status': 'TRAINED', 'epochs': ep + 1, 'n_real_train': int(len(tr_real)) if tr_real is not None else 0, 'n_synth': int(len(synth_df)) if synth_df is not None else 0}
    if have_real and len(parts['test']) >= 5:
        em, cer, _ = run_eval(parts['test']); rep['test'] = {'exact_match': wilson(int(round(em * len(parts['test']))), len(parts['test'])), 'CER': cer, 'n_test': len(parts['test'])}
    else: rep['test'] = 'NOT_EVALUATED: يلزم لوحات حقيقية (≥60 صورة، ≥7 نصوص فريدة) — الاصطناعي لا يصلح للقياس'
    net.eval(); torch.save({'state': net.state_dict(), 'charset': charset, 'H': H, 'W': W}, out_dir / 'plate_ocr.pt'); save_json(out_dir / 'plate_ocr_report.json', rep)
    return {'net': net, 'charset': charset, 'report': rep, 'H': H, 'W': W}

class PlateReader:
    def __init__(self, ckpt, device):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False); self.charset, self.H, self.W, self.device = ck['charset'], ck['H'], ck['W'], device
        self.net = CRNN(len(self.charset)); self.net.load_state_dict(ck['state']); self.net.to(device).eval()
    @torch.no_grad()
    def read(self, pils):
        if not pils: return []
        x = torch.stack([plate_prep(im, self.H, self.W, False) for im in pils]).to(self.device); return ctc_decode(self.net(x).float().cpu(), self.charset)


class RawEmbedder(nn.Module):
    """خط أساس: بصمات الهيكل الخام بلا تدريب (لقياس ما أضافه الضبط الفعلي)."""
    def __init__(self, bb):
        super().__init__(); import types; self.bb = bb; self.bn = types.SimpleNamespace(num_features=bb.dim)
    @torch.no_grad()
    def embed(self, x): return F.normalize(self.bb(x).float(), dim=1)
