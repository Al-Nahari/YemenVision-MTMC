"""YemenVision — المنطق الخالص (numpy/scipy فقط): قابل للاختبار دون GPU ويُنسخ حرفيًا إلى وحدة التشغيل النهائية."""
from __future__ import annotations
import re, math, hashlib, collections
import numpy as np

# ============================================================ نصوص عربية ولوحات
_AR_DIG = {ord(c): str(i) for i, c in enumerate('٠١٢٣٤٥٦٧٨٩')}
_AR_DIG.update({ord(c): str(i) for i, c in enumerate('۰۱۲۳۴۵۶۷۸۹')})
_DIAC = re.compile('[\u064b-\u065f\u0670\u0640]')

def normalize_ar(s):
    s = (s or '').translate(_AR_DIG)
    s = _DIAC.sub('', s)
    s = re.sub('[أإآٱ]', 'ا', s).replace('ى', 'ي').replace('ة', 'ه').replace('ؤ', 'و').replace('ئ', 'ي')
    return re.sub(r'\s+', ' ', s).strip()

def levenshtein(a, b):
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def text_sim(a, b):
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein(a, b) / m

def parse_plate(text, governorates=(), gov_thr=0.72):
    t = normalize_ar(text)
    digits = re.findall(r'\d+', t)
    letters = re.findall(r'[\u0621-\u064a]+', t)
    number = max(digits, key=len) if digits else ''
    gov, gov_score = None, 0.0
    ng = {g: normalize_ar(g) for g in governorates}
    cands = letters + ([' '.join(letters)] if len(letters) > 1 else [])
    for c in cands:
        for g, gn in ng.items():
            s = text_sim(c, gn)
            if s > gov_score: gov, gov_score = g, s
    if gov_score < gov_thr: gov = None
    rest = [l for l in letters if gov is None or text_sim(l, ng[gov]) < gov_thr]
    return {'raw': text, 'normalized': t, 'number': number, 'all_numbers': digits, 'governorate': gov,
            'governorate_score': round(float(gov_score), 3), 'letters': rest, 'valid': bool(number)}

def hash_plate(text, salt):
    return hashlib.sha256((salt + normalize_ar(text)).encode('utf-8')).hexdigest()[:16]

def vote_plate(reads, min_conf=0.15):
    """reads: [(text, conf)] — تصويت موزون بالثقة على مستوى الحرف بعد اختيار الطول الغالب."""
    reads = [(normalize_ar(t), float(c)) for t, c in reads if t and c >= min_conf]
    if not reads: return {'text': '', 'conf': 0.0, 'agreement': 0.0, 'n': 0}
    wlen = {}
    for t, c in reads: wlen[len(t)] = wlen.get(len(t), 0.0) + c
    L = max(wlen, key=wlen.get)
    sel = [(t, c) for t, c in reads if len(t) == L]
    out, confs = [], []
    for i in range(L):
        tally = {}
        for t, c in sel: tally[t[i]] = tally.get(t[i], 0.0) + c
        ch = max(tally, key=tally.get); out.append(ch); confs.append(tally[ch] / sum(tally.values()))
    text = ''.join(out)
    agree = sum(1 for t, _ in sel if t == text) / len(sel)
    return {'text': text, 'conf': float(np.mean(confs)) * (len(sel) / len(reads)) ** 0.5, 'agreement': agree, 'n': len(sel)}

def plate_search(query, records, max_edits=1, key='plate'):
    """بحث تقريبي عن لوحة (للمحققين): يطابق التام، ثم الجزئي (يحتوي)، ثم ضمن عدد تعديلات محدود (أخطاء OCR)."""
    q = normalize_ar(query).replace(' ', '')
    hits = []
    for r in records:
        p = normalize_ar(r.get(key) or '').replace(' ', '')
        if not p: continue
        if p == q: hits.append((0, 0, r))
        elif len(q) >= 3 and (q in p): hits.append((1, len(p) - len(q), r))
        else:
            d = levenshtein(q, p)
            if d <= max_edits: hits.append((2, d, r))
    hits.sort(key=lambda x: (x[0], x[1]))
    return [dict(h[2], match_kind=('exact', 'partial', 'fuzzy')[h[0]], edits=h[1]) for h in hits]

# ============================================================ مقاييس ReID
def eval_reid(dist, qp, qc, gp, gc):
    """بروتوكول VeRi/Market: يُستبعد من المعرض ما يطابق الاستعلام في (الهوية والكاميرا معًا)."""
    qp, qc, gp, gc = map(np.asarray, (qp, qc, gp, gc))
    aps, cmc = [], np.zeros(dist.shape[1]); n_ok = 0
    for i in range(dist.shape[0]):
        order = np.argsort(dist[i]); keep = ~((gp[order] == qp[i]) & (gc[order] == qc[i])); o = order[keep]
        match = (gp[o] == qp[i]).astype(np.int32)
        if match.sum() == 0: continue
        n_ok += 1; hit = np.cumsum(match); prec = hit / (np.arange(len(match)) + 1)
        aps.append((prec * match).sum() / match.sum()); first = np.argmax(match); cmc[first:] += 1
    n = max(n_ok, 1)
    return {'mAP': float(np.mean(aps)) if aps else float('nan'), 'rank1': float(cmc[0] / n), 'rank5': float(cmc[min(4, len(cmc) - 1)] / n),
            'rank10': float(cmc[min(9, len(cmc) - 1)] / n), 'n_queries': n_ok}

def boot_ci_map(dist, qp, qc, gp, gc, B=200, seed=0):
    rng = np.random.default_rng(seed); qp, qc = np.asarray(qp), np.asarray(qc); vals = []
    for _ in range(B):
        sel = rng.integers(0, dist.shape[0], dist.shape[0]); vals.append(eval_reid(dist[sel], qp[sel], qc[sel], gp, gc)['mAP'])
    vals = [v for v in vals if not math.isnan(v)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float('nan'), float('nan'))

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)

def re_ranking(q_g, q_q, g_g, k1=20, k2=6, lam=0.3):
    """k-reciprocal re-ranking (Zhong et al. 2017). المدخلات مصفوفات مسافة."""
    od = np.concatenate([np.concatenate([q_q, q_g], 1), np.concatenate([q_g.T, g_g], 1)], 0)
    od = np.power(od, 2).astype(np.float32)
    od = np.transpose(1. * od / np.max(od, axis=0))
    V = np.zeros_like(od, dtype=np.float32)
    rank = np.argsort(od).astype(np.int32)
    qn, n = q_g.shape[0], od.shape[0]
    for i in range(n):
        fw = rank[i, :k1 + 1]; bw = rank[fw, :k1 + 1]
        kr = fw[np.where(bw == i)[0]]; kre = kr
        for c in kr:
            cf = rank[c, :int(np.around(k1 / 2)) + 1]; cb = rank[cf, :int(np.around(k1 / 2)) + 1]
            ckr = cf[np.where(cb == c)[0]]
            if len(np.intersect1d(ckr, kr)) > 2 / 3 * len(ckr): kre = np.append(kre, ckr)
        kre = np.unique(kre); w = np.exp(-od[i, kre]); V[i, kre] = w / w.sum()
    od = od[:qn]
    if k2 != 1:
        Vq = np.zeros_like(V)
        for i in range(n): Vq[i] = np.mean(V[rank[i, :k2]], axis=0)
        V = Vq
    inv = [np.where(V[:, i] != 0)[0] for i in range(n)]
    jd = np.zeros_like(od, dtype=np.float32)
    for i in range(qn):
        tm = np.zeros((1, n), np.float32); nz = np.where(V[i] != 0)[0]
        for j in nz: tm[0, inv[j]] += np.minimum(V[i, j], V[inv[j], j])
        jd[i] = 1 - tm / (2. - tm)
    fd = jd * (1 - lam) + od * lam
    return fd[:, qn:]

# ============================================================ الربط بين الكاميرات
def tracklet_pair_cost(a, b, cfg, topology):
    """a,b: dict(cam,t0,t1,emb(L2),coarse,fine,cls_conf,plate,plate_conf). None = ممنوع الدمج."""
    if a['cam'] == b['cam']:
        if not (a['t1'] < b['t0'] or b['t1'] < a['t0']): return None
    else:
        first, second = (a, b) if a['t0'] <= b['t0'] else (b, a)
        gap = second['t0'] - first['t1']
        rule = topology.get((first['cam'], second['cam'])) or topology.get((second['cam'], first['cam']))
        if rule is not None and not (rule[0] <= gap <= rule[1]): return None
        if rule is None and gap > cfg['max_gap_s_default']: return None
    d_app = 1.0 - float(np.dot(a['emb'], b['emb']))
    terms, weights = [d_app], [cfg['w_app']]
    exact = False
    if a.get('plate') and b.get('plate') and a.get('plate_conf', 0) >= 0.5 and b.get('plate_conf', 0) >= 0.5:
        s = text_sim(a['plate'], b['plate']); terms.append(1.0 - s); weights.append(cfg['w_plate']); exact = s >= 0.99
    if a.get('coarse') and b.get('coarse'):
        mc = min(a.get('cls_conf', 0), b.get('cls_conf', 0))
        if a['coarse'] != b['coarse'] and mc >= 0.6: d_c = 1.0
        elif a.get('fine') != b.get('fine') and mc >= 0.7: d_c = 0.6
        elif a.get('fine') == b.get('fine'): d_c = 0.0
        else: d_c = 0.3
        terms.append(d_c); weights.append(cfg['w_cls'])
    cost = sum(w * t for w, t in zip(weights, terms)) / sum(weights)
    if exact: cost -= cfg['plate_exact_bonus']
    return float(cost)

def associate_tracklets(trk, cfg, topology=None):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    topology = topology or {}; n = len(trk)
    if n == 0: return []
    if n == 1: return [0]
    D = np.full((n, n), 10.0, np.float64); np.fill_diagonal(D, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            c = tracklet_pair_cost(trk[i], trk[j], cfg, topology)
            if c is not None: D[i, j] = D[j, i] = max(c, 0.0)
    Z = linkage(squareform(D, checks=False), method='average')
    lab = fcluster(Z, t=cfg['assoc_thr'], criterion='distance')
    out = np.zeros(n, int); nxt = 0
    for cl in np.unique(lab):
        members = sorted(np.nonzero(lab == cl)[0], key=lambda k: trk[k]['t0']); groups = []
        for k in members:
            for g in groups:
                if all(trk[m]['cam'] != trk[k]['cam'] or trk[m]['t1'] < trk[k]['t0'] or trk[k]['t1'] < trk[m]['t0'] for m in g): g.append(k); break
            else: groups.append([k])
        for g in groups:
            for k in g: out[k] = nxt
            nxt += 1
    return out.tolist()

def quality_weighted_mean(embs, quals):
    e = np.asarray(embs, np.float32); q = np.asarray(quals, np.float32).clip(1e-3)
    m = (e * q[:, None]).sum(0) / q.sum(); return m / (np.linalg.norm(m) + 1e-9)

def pairwise_f1(labels, pids, cams):
    tp = fp = fn = 0; n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            if cams[i] == cams[j]: continue
            same_t, same_p = pids[i] == pids[j], labels[i] == labels[j]
            tp += same_t and same_p; fp += (not same_t) and same_p; fn += same_t and (not same_p)
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return (2 * pr * rc / max(1e-9, pr + rc)), pr, rc

def search_by_embedding(q, gallery, topk=10):
    """بحث بالمثال: بصمة مركبة ← أقرب المسارات في كل الكاميرات (cosine)."""
    G = np.asarray(gallery, np.float32); q = np.asarray(q, np.float32)
    s = G @ (q / (np.linalg.norm(q) + 1e-9)); idx = np.argsort(-s)[:topk]
    return [(int(i), float(s[i])) for i in idx]

# ============================================================ تقسيمات بلا تسرب
_POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)

def hamming_groups(H, thr=6):
    """H: (n, 8) uint8 بصمات dHash (مرتبة بحيث تتجاور الإطارات المتشابهة). يجمّع شبه المكررات عبر union-find."""
    n = len(H); par = list(range(n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(n - 1):
        d = _POP[np.bitwise_xor(H[i], H[i + 1:])].sum(1)
        for j in np.nonzero(d <= thr)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b: par[a] = b
    return np.array([find(i) for i in range(n)])

def split_groups(group_ids, fracs=(0.7, 0.15, 0.15), seed=0):
    """يقسّم المجموعات كاملة (لا تُفصل صور المجموعة الواحدة) إلى train/val/test."""
    rng = np.random.default_rng(seed); ug = np.unique(group_ids); rng.shuffle(ug)
    n = len(ug); n_te = int(round(n * fracs[2])); n_va = int(round(n * fracs[1]))
    if n >= 3: n_te, n_va = max(1, n_te), max(1, n_va)
    te, va = set(ug[:n_te]), set(ug[n_te:n_te + n_va])
    return np.array(['test' if g in te else 'val' if g in va else 'train' for g in group_ids])

def split_identities(pids, fracs=(0.8, 0.0, 0.2), seed=0):
    """تقسيم بالهوية (لا هوية تظهر في جزأين) — شرط ReID النزيه."""
    rng = np.random.default_rng(seed); u = np.array(sorted(set(pids))); rng.shuffle(u)
    n_te = max(1, int(round(len(u) * fracs[2]))) if len(u) > 1 else 0; n_va = int(round(len(u) * fracs[1]))
    te, va = set(u[:n_te]), set(u[n_te:n_te + n_va])
    return np.array(['test' if p in te else 'val' if p in va else 'train' for p in pids])

# ============================================================ تصنيف أسماء الفئات (توحيد التسميات)
EXCLUDED_PERSON_NAMES = {'person', 'pedestrian', 'people', 'human', 'rider', 'cyclist', 'driver', 'face', 'man', 'woman', 'child', 'pedestrian_group'}
UNIFIED_DET_CLASSES = ['car', 'pickup', 'van', 'minibus', 'bus', 'truck', 'motorcycle', 'bicycle', 'three_wheeler']
_SYN = {
    'car': ['car', 'sedan', 'hatchback', 'coupe', 'suv', 'jeep', 'taxi', 'policecar', 'police car', 'wagon', 'stationwagon', 'crossover', 'cab', 'passengercar', 'smallcar', 'bigcar', 'cars'],
    'pickup': ['pickup', 'pick-up', 'pickup truck', 'pickuptruck', 'pick up', 'ute'],
    'van': ['van', 'minivan', 'ambulance', 'cargovan', 'delivery van', 'panelvan', 'mpv'],
    'minibus': ['minibus', 'mini bus', 'microbus', 'mini-bus', 'shuttle'],
    'bus': ['bus', 'coach', 'schoolbus', 'school bus', 'largebus', 'citybus', 'buses'],
    'truck': ['truck', 'lorry', 'trailer', 'garbagevan', 'dump truck', 'heavy truck', 'semi', 'tractor', 'truckbox', 'trucks', 'cargotruck', 'tanker', 'fire truck', 'firetruck'],
    'motorcycle': ['motorcycle', 'motorbike', 'scooter', 'moped', 'motor', 'motorcyle', 'motorcycles', 'bike_motor'],
    'bicycle': ['bicycle', 'bike', 'bicycles'],
    'three_wheeler': ['auto rickshaw', 'autorickshaw', 'rickshaw', 'tuk tuk', 'tuktuk', 'three wheelers -cng-', 'three wheelers', 'cng', 'tricycle', 'three wheeler', 'threewheeler', 'auto-rickshaw', 'tuk-tuk'],
}
_NAME2UNI = {}
for _u, _names in _SYN.items():
    for _n in _names: _NAME2UNI[re.sub(r'[^a-z0-9]', '', _n.lower())] = _u

def unify_class(name, extra=None):
    """اسم فئة من أي مصدر ← فئة موحّدة، أو None (يُهمل). الأشخاص دائمًا None."""
    k = re.sub(r'[^a-z0-9]', '', str(name).lower())
    if str(name).strip().lower() in EXCLUDED_PERSON_NAMES or k in EXCLUDED_PERSON_NAMES: return None
    if extra and (name in extra or k in extra): return extra.get(name, extra.get(k))
    return _NAME2UNI.get(k)

# ============================================================ إعادة القياس (معايرة الاحتمالات ورفض المجهول)
def reject_threshold(conf, correct, target_precision=0.97):
    """أصغر عتبة ثقة تضمن الدقة المطلوبة عند الإجابة على مجموعة التحقق. تعيد (thr, coverage, achieved)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    if len(conf) == 0: return 1.01, 0.0, float('nan')
    order = np.argsort(-conf); c, ok = conf[order], correct[order]
    prec = np.cumsum(ok) / (np.arange(len(ok)) + 1)
    good = np.nonzero(prec >= target_precision)[0]
    if len(good) == 0: return 1.01, 0.0, float(prec.max())
    k = good.max(); return float(c[k]), float((k + 1) / len(c)), float(prec[k])

def expected_calibration_error(conf, correct, bins=15):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)

# ============================================================ اختبار بديل للربط: مسارات مصطنعة من هويات ReID متعددة الكاميرات
def make_pseudo_tracklets(emb, pids, cams, per=4, seed=0):
    """كل مسار = متوسط ≤per صور من (هوية,كاميرا). أزمنة وهمية متتابعة بين الكاميرات (للضبط فقط، ليست قياس MTMC حقيقيًا)."""
    rng = np.random.default_rng(seed); emb = np.asarray(emb, np.float32); groups = collections.defaultdict(list)
    for i, (p, c) in enumerate(zip(pids, cams)): groups[(p, c)].append(i)
    out, t = [], collections.defaultdict(float)
    for (p, c), idx in groups.items():
        rng.shuffle(idx)
        for k in range(0, len(idx), per):
            sel = idx[k:k + per]; m = emb[sel].mean(0); m = m / (np.linalg.norm(m) + 1e-9)
            t0 = t[c]; t[c] += 12.0
            out.append({'cam': c, 't0': t0, 't1': t0 + 8.0, 'emb': m, 'pid': p, 'plate': None, 'plate_conf': 0.0, 'fine': None, 'coarse': None, 'cls_conf': 0.0})
    return out

def tune_assoc_threshold(trk, cfg, grid=None):
    """يضبط عتبة الربط على نصف الهويات ويحكم على النصف الآخر (لا ضبط على بيانات الحكم)."""
    pids = sorted({t['pid'] for t in trk}); rng = np.random.default_rng(0); rng.shuffle(pids); half = set(pids[:len(pids) // 2])
    A = [t for t in trk if t['pid'] in half]; B = [t for t in trk if t['pid'] not in half]
    best = (-1, cfg['assoc_thr'])
    for thr in (grid or np.arange(0.15, 0.75, 0.03)):
        c = dict(cfg, assoc_thr=float(thr)); lab = associate_tracklets(A, c, {}); f, _, _ = pairwise_f1(lab, [t['pid'] for t in A], [t['cam'] for t in A])
        if f > best[0]: best = (f, float(thr))
    c = dict(cfg, assoc_thr=best[1]); lab = associate_tracklets(B, c, {}); fB, pB, rB = pairwise_f1(lab, [t['pid'] for t in B], [t['cam'] for t in B])
    return {'assoc_thr': best[1], 'tune_f1': best[0], 'heldout_f1': fB, 'heldout_precision': pB, 'heldout_recall': rB, 'n_tracklets': len(trk)}


def merge_groups(group_ids, keys):
    """يدمج المجموعات التي تتشارك نفس المفتاح (مثل: قصاصات من الصورة الأصلية نفسها) فلا تنفصل بين train/test."""
    g = np.asarray(group_ids); par = {int(x): int(x) for x in np.unique(g)}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    first = {}
    for gi, k in zip(g, keys):
        gi = int(gi)
        if k in first:
            a, b = find(first[k]), find(gi)
            if a != b: par[a] = b
        else: first[k] = gi
    return np.array([find(int(x)) for x in g])

def cap_reid_eval_ids(pids, n_ids, seed=0):
    """للتشغيل المصغّر: يختار n_ids هوية كاملة (query+gallery معًا) بدل قصّ الصفوف الأولى (الذي يكسر المطابقات)."""
    u = sorted(set(pids)); rng = np.random.default_rng(seed); rng.shuffle(u); return set(u[:n_ids])
