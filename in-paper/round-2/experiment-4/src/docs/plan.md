# Artifact plan (copied verbatim from the planning step)

## title

Does the end-of-word marker change the winner?

## summary

CPU-only confirmation on never-used WikiText-103 and Project Gutenberg text. SentencePiece BPE and unigram tokenizers feed order 1-3 n-gram models of isolated English words under three end-of-word encodings (optional, separate, fused), compared at matched order and matched stored n-grams with frozen predictions. Adds a lone-marker ban on a fixed unigram vocabulary, greedy longest match, never-seen words, correlations, and character and word-list baselines. No LLM calls.

## runpod_compute_profile

cpu_basic

## builds_on

Continues the line of the three round-1 experiments (art_3dSlOu08n6UU, art__i1s12n-0anw, art_Ur3aYadEQSTV). None is a declared dependency, so no file of theirs is staged for the executor: do not rely on reading round-1 code or data from the run tree, even where the direction mentions paths. This plan carries over what is needed: (1) the tested smoother of the first experiment, transcribed in the pseudocode (exact reproduction matters for the code check); (2) its cleaning, pilot exclusion and replicate-cut protocol, so the reserved articles and books can be regenerated; (3) its SentencePiece settings and separate-marker variant; (4) its interpolation, interval, Holm and word-list definitions; (5) the Viterbi and greedy longest-match segmentation of the third experiment, rewritten in plain Python. Check anchors read from those workspaces are included: round-1 WikiText replicate 0 counts and SHA-256, Witten-Bell reference cells at vocabulary 1000, and reserved-id counts and end values. All three experiments used the same replicate splits (per-replicate training type counts match) and none loaded Gutenberg shard 00004 or later, so the reserved text is unused. Findings built past: the context-truncation account was dropped; the order-2 sign depends on model size, so compare at matched order and size; round-1 interpolation error reached 0.055 bits, so midpoints are built into the grid; the separate-marker effect rests on one replicate; scoring all segmentations moved the gap by at most 0.034 bits, so it is not repeated.

## domain_practice

Field: count-based subword n-gram language modelling and tokenizer evaluation. (1) Baselines: a character n-gram model at the same model size (the no-subword reference); BPE (Sennrich et al. 2016) against the Unigram LM tokenizer (Kudo 2018), built with one library and identical settings; for word frequency, a word list with character back-off. A reviewer first asks whether smoothing is equal and tuned: interpolated modified Kneser-Ney (Chen & Goodman 1999) with discounts tuned on held-out data is standard, and the smoother alone can move cross-entropy as much as the tokenizer. (2) Measure: held-out cross-entropy normalised by a unit that does not depend on segmentation (per word here, per byte in Yavuz et al.), never per piece. A word probability needs a defined end-of-word event (Pimentel & Meister 2024). Word-form studies also report correlation of log-probability with log frequency. (3) Data: WikiText-103 and Project Gutenberg are standard public running text with document boundaries. Penn Treebank is tiny with masked rare words and text8 has no document boundaries, so neither is used. (4) Held constant: training counts, normalisation, vocabulary or model size, smoothing and tuning. Known confounds: equal vocabulary size gives unequal model sizes, and the best order can change with the encoding. Yavuz, Meister & Pimentel (arXiv:2609.19145, EMNLP 2026) hold one pretokeniser (NFC, GPT-2 regex, byte level) fixed for all four tokenisers, with 8k/32k/128k vocabularies, so boundary convention is not varied there. Jacobs & Pinter (arXiv:2208.01561) vary word-initial against word-final marking for the Unigram LM tokenizer only, with an add-epsilon bigram model, no BPE comparison and no intervals. Smit, Virpioja & Kurimo (Interspeech 2017) report that boundary-marker style changes subword n-gram results in Finnish and Estonian speech recognition. (5) How much is enough: documents or document samples as the unit of inference, paired contrasts, about 5 replicates or a document bootstrap of at least 1,000 resamples, two corpora of different register, predictions and decision rules written before test scoring, multiplicity reported. Read for this plan: the computational-linguistics handbook; the Jacobs & Pinter PDF; the setup part of the Yavuz et al. HTML; SentencePiece options and trainer sources; round-1 code, README and reference cells. Smit et al. and Pimentel & Meister were seen only as search summaries.

## practice_alignment

MEETS: normalised smoothed models scored by held-out cross-entropy per word; modified Kneser-Ney tuned on development text for every condition alike, with Witten-Bell as check; one library and identical settings for both tokenizers; character baselines for both alphabets; word-list baseline (added here, because round-1 found it beats both tokenizers at some budgets and a reviewer would ask); paired within-replicate contrasts with t intervals and a paired document bootstrap; two corpora never pooled; unused text; hashed predictions; an intervention with the vocabulary held fixed; Holm-adjusted p values; an independent re-computation of headline numbers.
DEPARTS: (1) Matched stored n-grams by interpolation instead of the usual equal vocabulary size. Justified because memory is the resource of an n-gram model and the round-1 sign depended on it. Cost: not directly comparable with equal-vocabulary studies, plus interpolation error. Mitigation: an equal-vocabulary table from the same models and a midpoint check. (2) At most 5 replicates, possibly 3 on Gutenberg if cut. With 3, the 95% t multiplier is 4.30, so equivalence and small effects are weakly testable there; the cut order protects 5 replicates for the fixed cells first. (3) The frozen decision rule uses per-cell 95% intervals replicated on both corpora, not a family-wise corrected test. Cost: family-wise error is not controlled by the rule itself, so Holm survival is reported beside each verdict. (4) Isolated words, one canonical segmentation, count-based models only: claims do not extend to neural language models or running text, and probability lost to non-canonical segmentations (0.01-0.04 bits for unigram in round-1) stays inside the measure. (5) SentencePiece only; the fused encoding copies the subword-nmt boundary convention, not its implementation. (6) The lone-marker ban acts on the unigram tokenizer only (BPE leaves under 0.5% lone markers) and in one direction; it isolates the segmentation rule, not what a lone marker does to vocabulary learning. (7) English, lowercase a-z only. (8) The Gutenberg confirmation pool mixes held-back books of shards 0-3 with books from later shards; the register is the same but the catalogue slice is not identical to round-1's.

## sizing_assumptions

Slot: cpu_basic (2 shared vCPUs, 16 GB, 40 GB disk), 6 h hard limit including code writing. Data: up to 10 replicates of 5M training, 0.5M development and 1M test words, handled as tables of distinct words with counts (about 150k distinct words per replicate). Per replicate: 120 tokenizer trainings (20 sizes x 3 encodings x 2 tokenizers; Unigram LM 9-45 s each, BPE about 1.5 s in round-1), 38 fixed-vocabulary segmentations, about 160 n-gram models at orders 1-3, and character models at orders 1-8 for two alphabets: about 40-50 CPU-minutes for WikiText and 30-40 for Gutenberg, i.e. 3-4 h wall with 2 workers. Round-1 timings are from Linux x86 and the guest is Apple silicon, so time three sizes first. The grid must be launched by 2 h elapsed. Memory under 4 GB per worker and under 6 GB in data preparation. Downloads about 2.5-2.9 GB (WikiText train about 0.3 GB, Gutenberg shards 00000-00006 about 2.2 GB) over a home link: start them first. Scratch per-model arrays about 2 GB. LLM API cost 0 USD. Cut order if the projected grid end is later than 4 h 30 min elapsed: (a) run Gutenberg replicates 3-4 only on the vocabulary sizes that bracket the fixed cells; (b) drop Gutenberg replicates 3-4 (keep at least 3); (c) drop size 32000 on Gutenberg (keep 24000, which the order-1 cell at 20,000 needs); (d) drop greedy longest match on Gutenberg. Never cut the fused encoding, a WikiText replicate or a fixed-order cell.

## implementation_pseudocode

=== 0. SCHEDULE (elapsed from your start; 6 h is hard) ===
0:00 environment; start all downloads in the background. 0:15-1:30 write code and toy tests. 1:30-2:00 data, code check, smoke run, freeze predictions, timing. By 2:00 launch the grid with nohup (resumable). 4:45 stop the grid whatever its state and analyse completed replicates. 4:45-5:30 analysis, outputs, re-computation. 5:30-6:00 README, reproducibility.md, manifest.

=== 1. SETUP ===
Read skills aii-python, aii-long-running-tasks, aii-json. uv venv .venv --python 3.12; uv pip install numpy scipy pandas pyarrow huggingface_hub sentencepiece==0.2.3 loguru jsonschema. No torch. Before any numeric import set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, MKL_NUM_THREADS to 1; HF_HOME=scratch/hf inside the workspace. Workers: ProcessPoolExecutor(max_workers=2, spawn), main guard required on macOS.

=== 2. prep.py ===
clean(t): t = t.lower().replace('@-@',' ').replace('@,@',' ').replace('@.@',' '); words = [w for w in re.findall('[a-z]+', t) if len(w) <= 30].
WikiText: HF dataset Salesforce/wikitext, revision b08601e04326c79dfdd32d625aee71d232d685c3, files wikitext-103-raw-v1/train-00000-of-00002.parquet then train-00001-of-00002.parquet, column text. A new article starts at each row with re.match('^= ([^=]+) =$', row.strip()); the heading belongs to it; rows before the first heading and None rows are skipped. Assert 29,443 articles and 83,681,267 words.
cut(seq of (id, n_words), targets=(5_000_000, 500_000, 1_000_000), reps): walk seq once; for each replicate, for train, dev, test take whole documents until the running total >= target; the unused tail is returned.
ids = list(range(29443)); random.Random(0).shuffle(ids); pilot = ids[0::3][:2103] + ids[1::3][:2179] + ids[2::3][:2127]; rest = sorted(set(range(29443)) - set(pilot))  # 23,034
random.Random(1).shuffle(rest); round1, reserved = cut(rest, 5 reps); reserved = sorted(reserved)
ASSERT len(reserved) == 11665; reserved[:10] == [1,3,4,8,13,16,19,20,22,24]; reserved[-5:] == [29430,29433,29434,29438,29442].
ASSERT round1[0] (articles, words, types): train (1743, 5003582, 107799), dev (173, 502725, 30919), test (360, 1002101, 44426); sha256 of ''.join(f'{w}\t{c}\n' for w, c in sorted(train_counter.items())) == 09680be70dca1c8830fce5119e009dc2ecb77a3e3e5c5f1434447c18a7a490cb. Save round1[0] tables for the code check and smoke run only.
Confirmation WikiText: seq = sorted reserved; random.Random(2).shuffle(seq); cut into replicates 0-4. The margin is small (about 33M reserved words for 32.5M needed): if it runs out, lower the test target equally for all five (not below 600,000) and record it.
Gutenberg: sedthh/gutenberg_english, revision 28973b04f28fd7be4a6186a042bc26159d4366ca, files data/train-000NN-of-00037-HASH.parquet with (NN, HASH): 00 f5fce855b93d2d02, 01 9f227d74fc154ce9, 02 bea1b37be317e1da, 03 04e66b9f8137658b, 04 f6c07110175b63c4, 05 ba4d58fedca00030, 06 7b789f01c0c22b60, 07 6bbe2fa08aa33167, 08 033888fa3848dd16, 09 8b793451f276e572, 10 316f04ddc46599fe. Read with iter_batches(batch_size=8, columns=['TEXT','METADATA']); md = json.loads(METADATA); title = str(md['title']); text_id = int(md['text_id']). For shards 00-03 record EVERY text_id and title.lower() (eligible or not). Eligible: n = len(clean(TEXT)) >= 20000; document = words[(n-10000)//2 : (n-10000)//2 + 10000]. Among equal title.lower() keep the lowest text_id.
pool = shards 00-03 eligible, deduplicated, sorted by text_id (assert 3944); random.Random(1).shuffle(pool); cut 5 reps (each 500/50/100 books); reserved = sorted ids of the tail. ASSERT len 694; first ten [18,20,46,62,72,76,81,84,85,94]; last five [9371,9376,9415,9455,9460].
New books: shards 04, 05, ...: eligible, text_id and title.lower() absent from shards 00-03, lowest id per repeated title; stop after the shard that brings the total to >= 2556 (or after shard 10). conf = reserved books + new books; sort by text_id; random.Random(2).shuffle; cut as many replicates as possible (max 5).
Per corpus and replicate write counts parquet (word,count) for train/dev/test, test document table (doc_id,word,count), document ids, train SHA-256, into data/ and results/data_manifest.json. Assert all splits disjoint and no confirmation document is a pilot or round-1 document. Run WikiText preparation first so its grid can start while Gutenberg is scanned.

=== 3. ngram.py (the tested round-1 smoother; keep the arithmetic unchanged) ===
from itertools import chain
import numpy as np
from scipy.optimize import minimize
LN2=np.log(2.0); BOUNDS=((1e-6,1.0),(1e-6,2.0),(1e-6,3.0)); FALLBACK=(0.5,1.0,1.5)
class NGram:
    def __init__(self, seqs, V, train_counts, K):
        # seqs: list of symbol ids 0..V-1 (no <s>) per word of U = train|dev|test; train_counts per word of U (zeros allowed)
        self.V, self.K = int(V), int(K)
        W = self.n_words = len(seqs)
        self.train_counts = np.asarray(train_counts, dtype=np.int64)
        lens = np.fromiter(map(len, seqs), dtype=np.int64, count=W)
        total = int(lens.sum()) + W
        starts = np.zeros(W, dtype=np.int64); np.cumsum(lens[:-1] + 1, out=starts[1:])
        x = np.full(total, self.V, dtype=np.int64)  # <s> has id V
        is_event = np.ones(total, dtype=bool); is_event[starts] = False
        x[is_event] = np.fromiter(chain.from_iterable(seqs), dtype=np.int64, count=total - W)
        word = np.repeat(np.arange(W, dtype=np.int32), lens + 1)
        i = np.arange(total, dtype=np.int64) - np.repeat(starts, lens + 1)
        self.ev_pos = np.flatnonzero(is_event)
        self.ev_i = i[self.ev_pos].astype(np.int32)
        self.ev_word = word[self.ev_pos]
        weight = self.train_counts[word].astype(np.float64)
        self.g, self.ctx, self.suf, self.last, self.raw = ([None]*(K+1) for _ in range(5))
        self.n_ctx = [0]*(K+1); starts_bos = [None]*(K+1); g_prev = None
        for k in range(1, K+1):
            valid = np.flatnonzero(i >= max(k-1, 1))
            g = np.full(total, -1, dtype=np.int64)
            if k == 1:
                g[:] = x; G = self.V + 1
                self.ctx[k] = np.zeros(G, np.int64); self.suf[k] = np.zeros(G, np.int64)
                self.last[k] = np.arange(G, dtype=np.int64); self.n_ctx[k] = 1
            else:
                key = g_prev[valid-1]*(self.V+1) + x[valid]
                uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
                G = len(uniq); g[valid] = inv; occ = valid[first]
                self.ctx[k] = g_prev[occ-1]; self.suf[k] = g_prev[occ]; self.last[k] = x[occ]
                self.n_ctx[k] = len(self.last[k-1])
            self.raw[k] = np.bincount(g[valid], weights=weight[valid], minlength=G)
            sb = np.zeros(G, dtype=bool); sb[g[(i == k-1) & (g >= 0)]] = True; starts_bos[k] = sb
            self.g[k] = g.astype(np.int32); g_prev = g
        self.cont = [None]*(K+1)
        for k in range(1, K):
            G = len(self.raw[k])
            cc = np.bincount(self.suf[k+1][self.raw[k+1] > 0], minlength=G).astype(np.float64)
            self.cont[k] = np.where(starts_bos[k], self.raw[k], cc)
        self._cache = {}
    def _table(self, k, top): return self.raw[k] if top else self.cont[k]
    def _stats(self, k, top):  # per context: c(h), N1, N2, N3+
        if (k, top) not in self._cache:
            t, h, m = self._table(k, top), self.ctx[k], self.n_ctx[k]
            self._cache[(k, top)] = (np.bincount(h, weights=t, minlength=m),
                np.bincount(h[t == 1], minlength=m).astype(np.float64),
                np.bincount(h[t == 2], minlength=m).astype(np.float64),
                np.bincount(h[t >= 3], minlength=m).astype(np.float64))
        return self._cache[(k, top)]
    def _word_logprobs(self, n, P):
        lp = np.empty(len(self.ev_pos)); level = np.minimum(self.ev_i + 1, n)
        with np.errstate(divide='ignore', invalid='ignore'):
            for m in range(1, n+1):
                sel = level == m
                lp[sel] = np.log2(P[m][self.g[m][self.ev_pos[sel]]])
        return np.bincount(self.ev_word, weights=lp, minlength=self.n_words)
    def wb_logprobs(self, orders):
        top = max(orders); P = [None]*(top+1); prev = np.array([1.0/self.V])
        for k in range(1, top+1):
            h = self.ctx[k]; c, N1, N2, N3 = self._stats(k, True)
            c, T = c[h], (N1+N2+N3)[h]; pp = prev[self.suf[k]]; den = c + T
            P[k] = np.where(den > 0, (self.raw[k] + T*pp)/np.where(den > 0, den, 1.0), pp); prev = P[k]
        return {n: self._word_logprobs(n, P) for n in orders}
    def kn_logprobs(self, n, D):
        D = np.asarray(D, dtype=np.float64).reshape(n, 3); P = [None]*(n+1); prev = np.array([1.0/self.V])
        for k in range(1, n+1):
            top = k == n; t, h = self._table(k, top), self.ctx[k]
            c, N1, N2, N3 = self._stats(k, top); d = D[k-1]; cg = c[h]
            safe = np.where(cg > 0, cg, 1.0)
            disc = np.concatenate(([0.0], d))[np.minimum(t, 3).astype(np.int64)]
            pp = prev[self.suf[k]]; gamma = (d[0]*N1 + d[1]*N2 + d[2]*N3)[h]
            P[k] = np.where(cg > 0, (t - disc)/safe + gamma/safe*pp, pp); prev = P[k]
        return self._word_logprobs(n, P)
    def closed_form_discounts(self, n):
        D = np.empty((n, 3))
        for k in range(1, n+1):
            t = self._table(k, k == n)
            n1, n2, n3, n4 = (float(np.count_nonzero(t == j)) for j in (1,2,3,4))
            d = list(FALLBACK)
            if n1 > 0 and n2 > 0:
                Y = n1/(n1 + 2*n2); d[0] = 1 - 2*Y*n2/n1
                if n3 > 0:
                    d[1] = 2 - 3*Y*n3/n2
                    if n4 > 0: d[2] = 3 - 4*Y*n4/n3
            D[k-1] = [np.clip(v, lo, hi) for v, (lo, hi) in zip(d, BOUNDS)]
        return D
    def _dev_problem(self, n, dev_counts):
        w = np.asarray(dev_counts, dtype=np.float64); ew = w[self.ev_word]
        level = np.minimum(self.ev_i + 1, n); weights = [None]*(n+1)
        for m in range(1, n+1):
            sel = (level == m) & (ew > 0)
            weights[m] = np.bincount(self.g[m][self.ev_pos[sel]], weights=ew[sel], minlength=len(self.raw[m]))
        ids = [None]*(n+1); need = weights[n] > 0
        for k in range(n, 0, -1):
            ids[k] = np.flatnonzero(need)
            if k > 1:
                need = weights[k-1] > 0; need[self.suf[k][ids[k]]] = True
        total = w.sum(); levels = []
        for k in range(1, n+1):
            j = ids[k]; top = k == n; h = self.ctx[k][j]
            c, N1, N2, N3 = self._stats(k, top); t = self._table(k, top)[j]; c = c[h]
            has = c > 0; inv_c = np.where(has, 1.0/np.where(has, c, 1.0), 0.0)
            suf = np.zeros(len(j), np.int64) if k == 1 else np.searchsorted(ids[k-1], self.suf[k][j])
            levels.append(dict(base=t*inv_c, cls=np.minimum(t, 3).astype(np.int8), inv_c=inv_c, has=has,
                r=np.stack([N1[h]*inv_c, N2[h]*inv_c, N3[h]*inv_c]), suf=suf, w=weights[k][j]/total))
        return levels
    def _dev_eval(self, levels, D):  # dev CE (bits) and analytic gradient
        n = len(levels); prev = np.array([1.0/self.V]); fwd = []; ce = 0.0
        for k, L in enumerate(levels):
            d = D[k]; dv = np.array([0.0, d[0], d[1], d[2]])[L['cls']]
            gamma = d[0]*L['r'][0] + d[1]*L['r'][1] + d[2]*L['r'][2]
            gamma = np.where(L['has'], gamma, 1.0); pp = prev[L['suf']]
            P = L['base'] - dv*L['inv_c'] + gamma*pp
            used = L['w'] > 0; ce -= np.dot(L['w'][used], np.log2(P[used]))
            fwd.append((P, pp, gamma)); prev = P
        grad = np.zeros((n, 3)); adj = np.zeros(len(levels[-1]['w']))
        for k in range(n-1, -1, -1):
            L = levels[k]; P, pp, gamma = fwd[k]; used = L['w'] > 0
            adj[used] -= L['w'][used]/(P[used]*LN2)
            a_pp = adj*pp; a_c = np.bincount(L['cls'], weights=adj*L['inv_c'], minlength=4)
            for j in range(3): grad[k, j] = np.dot(a_pp, L['r'][j]) - a_c[j+1]
            if k > 0: adj = np.bincount(L['suf'], weights=adj*gamma, minlength=len(levels[k-1]['w']))
        return float(ce), grad
    def tune_kn(self, n, dev_counts, maxfun=150):
        levels = self._dev_problem(n, dev_counts); bounds = list(BOUNDS)*n
        D_init = self.closed_form_discounts(n)
        def fun(v):
            ce, grad = self._dev_eval(levels, v.reshape(n, 3)); return ce, grad.ravel()
        def attempt(x0, start_ce):
            res = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=bounds, options={'maxfun': maxfun})
            return res, (not np.isfinite(res.fun)) or 'ABNORMAL' in str(res.message) or res.fun > start_ce + 1e-12
        ce_init = fun(D_init.ravel())[0]
        res, failed = attempt(D_init.ravel(), ce_init)
        if failed:
            x0 = np.tile(FALLBACK, n); res, failed = attempt(x0, fun(x0)[0])
            if failed:
                res = minimize(lambda v: fun(v)[0], x0, method='Powell', bounds=bounds, options={'maxfev': 4000, 'xtol': 1e-6, 'ftol': 1e-10})
        return dict(D=np.asarray(res.x).reshape(n, 3), ce_dev=float(res.fun), ce_dev_init=float(ce_init))
    def S(self, n): return int(sum(np.count_nonzero(self.raw[k] > 0) for k in range(1, n+1)))

=== 4. tok.py ===
Encoded word: optional and separate: w+'$'; fused: w[:-1]+w[-1].upper().
Training rows 'encoded<TAB>count' ORDERED BY THE BARE WORD (order matters). spm.SentencePieceTrainer.train(input=tsv, input_format='tsv', model_prefix=..., model_type='bpe'|'unigram', vocab_size=V+1, character_coverage=1.0, normalization_rule_name='identity', add_dummy_prefix=False, split_by_unicode_script=False, bos_id=-1, eos_id=-1, pad_id=-1, unk_id=0, num_threads=1, minloglevel=2). Separate: add user_defined_symbols='$'. Fused: if any of the 52 symbols a-z, A-Z is absent from the encoded training words (likely for rare final Q or J), add required_chars=<all 52> (required characters are always kept in the vocabulary by both trainers). On RuntimeError containing 'Vocabulary size too high' retry with hard_vocab_limit=False and use V_actual. pieces = [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]; scores likewise with sp.get_score; symbol id = SentencePiece id - 1.
Assert per distinct word: no id < 0; pieces concatenate to the encoded word; separate: last piece is '$' and '$' is in no other piece (if this fails, train on bare words and append a '$' symbol, the round-1 fallback); fused: an uppercase letter occurs only as the last character of a piece.
Character symbol sets: 27 (a-z, $) and 52 (a-z, A-Z).
def viterbi(s, pid, score, maxlen, ban=None):  # pid: piece string -> id
    m=len(s); best=[-inf]*(m+1); best[0]=0.0; bp=[None]*(m+1)
    for a in range(m):
        if best[a]==-inf: continue
        for e in range(a+1, min(m, a+maxlen)+1):
            p=pid.get(s[a:e])
            if p is None or p==ban: continue
            v=best[a]+score[p]
            if v>best[e]: best[e]=v; bp[e]=(a,p)   # ascending a + strict > : ties go to the longer last piece
    if bp[m] is None: return None
    backtrack bp from m and reverse
def longest(s, pid, maxlen): left to right, at i try e from min(len(s), i+maxlen) down to i+1, take the first s[i:e] in pid.

=== 5. run_units.py ===
GRID = [150,220,269,330,406,500,612,750,866,1000,1225,1500,2200,3300,5000,7500,11000,20000,24000,32000] (same for all encodings and tokenizers within a corpus). Fixed-vocabulary sizes: GRID up to 11000 plus 20000, 24000.
Unit = (corpus, rep, encoding, tokenizer, V). For (optional, unigram, V in fixed sizes) the same unit also evaluates two conditions on the same vocabulary: 'unigram without lone markers' = viterbi(ban=id of piece '$'), keeping the SentencePiece segmentation for words that return None (report that share); 'unigram with greedy longest match' = longest(). Verify first that viterbi without ban equals sp.encode on >= 99.5% of distinct words and record the share.
For each condition: U = sorted(train|dev|test words); seqs; m = NGram(seqs, V_actual, train_arr, 3); wb = m.wb_logprobs([1,2,3]); for n in 1,2,3: D = m.tune_kn(n, dev_arr)['D']; kn = m.kn_logprobs(n, D); S = m.S(n). Assert finite test log2 P. One row per smoother and order: ce_test (= -sum(test_count*lp)/sum(test_count)), ce_dev, ce_seen, ce_unseen (token-weighted), ce_unseen_type and ce_type (means over test types), lone-marker share (word has a piece equal to '$'; token- and type-weighted), single-piece share, pieces per word, Pearson and Spearman of lp against log2 test count over types with count >= 5 (seen, unseen), S, V_actual, D, seconds.
Save scratch/units/<uid>.npz: per-test-word lp (KN, orders 1-3, float32), per-test-document loss = docmatrix @ (-lp) (KN and WB), lone flags, pieces per word; rows to results/rows/<uid>.jsonl; atomic writes; skip finished units (resume). Character units: orders 1-8 for both alphabets. Queue order: WikiText rep 0, midpoint check, reps 1-4; Gutenberg rep 0, midpoint check, reps 1-2, then 3-4. After each replicate write its gap rows.

=== 6. CODE CHECK (before any reserved test score) ===
Optional encoding, round-1 WikiText rep 0, V=1000, WITTEN-BELL, orders 1-3. Expected CE and S: BPE 17.559973/1000, 13.424113/53443, 11.630798/216733; unigram 16.873137/1000, 13.511086/47744, 11.708061/210046. BPE must match to 1e-6 bits with identical S. Unigram training is floating point and round-1 ran on Linux x86: if only unigram differs, accept |diff| <= 0.01 bits and S within 1%, report it; anything larger is a bug.

=== 7. FREEZE, then TIME ===
Write results/predictions_frozen.md (dated) and record its SHA-256 before any reserved test score; never edit it. Content: G = CE(BPE) - CE(unigram), positive = unigram better. Fixed cells (order, stored n-grams): (1,20000), (2,20000), (2,50000), (3,150000), (3,200000). P1 optional: order 2, G<0 at 20,000 on WikiText and G<=0 on Gutenberg; G>0 at 50,000 on both; order 3 at 200,000 G<0 on WikiText. P2 separate vs optional: order 2 at 20,000, dG_separate >= +0.15 and G_separate > 0 on both; order 3 dG_separate < 0 (150,000 both corpora, 200,000 WikiText). P3 fused: order 1 at 20,000 G_fused < 0 and dG_fused >= +0.15 on WikiText; order 2 at 20,000 dG_fused > 0. P4 ban: dG_nolone > 0 at orders 1 and 2 at 20,000 on both, and |G_nolone - G_fused| < |G_optional - G_fused| there. P5: order 2 at 50,000, longest match has lower CE than native unigram and BPE on both, and the ban obtains at least half of longest match's gain over native unigram. Also write the decision rule and Holm families of section 9. Then time WikiText rep 0 at V=150, 1000, 11000 (all encodings), extrapolate, apply the cut order, launch.

=== 8. MATCHED-SIZE INTERPOLATION AND MIDPOINT CHECK ===
For one (corpus, rep, condition, n, smoother), points ordered by V: every neighbouring grid pair (no grid V missing between them) with (S_lo-B)*(S_hi-B) <= 0 gives a = (ln B - ln S_lo)/(ln S_hi - ln S_lo); CE_n(B) = (1-a)*CE_lo + a*CE_hi. Several pairs: take the lowest interpolated DEV CE, list the others. None: 'unattainable' (never extrapolate). If a fixed-vocabulary condition cannot bracket a cell, run it at 32000 too.
Midpoint check on rep 0 of each corpus before reps 1+: at each fixed cell and condition train at V_mid = round(sqrt(V_lo*V_hi)); d = direct dev CE - interpolated dev CE at the direct model's S. If |d| > 0.01 add V_mid for every encoding and tokenizer of that corpus (one round only). Use dev CE for this decision; report the test difference too.

=== 9. analyze.py ===
Per replicate and fixed cell: G per encoding; dG_separate = G_separate - G_optional; dG_fused = G_fused - G_optional; split each dG into its BPE bracket and unigram bracket (CE(encoding) - CE(optional)). G_nolone = CE_BPE(optional) - CE_nolone; dG_nolone = G_nolone - G_optional. CE_longest - CE_unigram and CE_longest - CE_BPE.
Per corpus: mean, sd, 95% and 90% t intervals (df = reps-1), replicates with the majority sign, paired document bootstrap (1,000 multinomial document draws per replicate, rng seeded [0, corpus, rep], same draws for all conditions; interpolated document loss = (1-a)*loss_lo + a*loss_hi; ratio to weighted document tokens; average over reps; 2.5/97.5 percentiles). G verdict: equivalent if 90% interval inside +/-0.02; else BPE or unigram better if 95% excludes 0; else undecided; under 3 replicates incomplete. Encoding rule: 'changes the gap' if |mean dG| > 0.1 and 95% excludes 0 on BOTH corpora at the same cell; 'matches optional' if 90% interval of dG inside +/-0.1; else undecided. Reversal = opposite directional G verdicts under two encodings at one cell. Holm-adjusted two-sided one-sample t-test p over the dG family per corpus (two encodings x attainable fixed cells); state whether each verdict survives. All contrasts for KN and WB; list verdicts that change.
Best within budget (20k, 50k, 150k, 200k): per condition choose (V, n in 1..3) with S <= B and lowest dev CE; report test G with chosen V and n; repeat restricted to n in {2,3}. Equal-vocabulary table: G at each grid V, order and encoding.
Accounting (optional encoding only; separate has a lone marker on every word and fused on none): split G at each fixed cell into test tokens where only unigram, only BPE, both, or neither has a lone marker, taking each tokenizer's flag from its bracketing model with the larger weight; parts must sum to G.
Never-seen words: token- and type-weighted CE and G per encoding at fixed cells. Correlations beside CE; list cells where they favour different tokenizers.
Character baseline per budget and alphabet: largest order with S <= B, and interpolated in ln S between orders; each gap as a share of (CE_char - best tokenizer CE). Word-list baseline per budget: K = max(0, min(B - S3_char27, training types)); the K most frequent words (ties alphabetical) get c(w)/(N+K); the rest of the mass, 1 - sum(top c)/(N+K), goes to the Witten-Bell character trigram renormalised over words outside the list.

=== 10. OUTPUTS ===
method_out.json (exp_gen_sol_out): datasets = one entry per corpus; one example per corpus, replicate, encoding, condition, V, order and smoother: input = 'corpus=..|rep=..|encoding=..|condition=..|V=..|order=..|smoother=..', output = test CE as string, metadata_ce_dev, metadata_ce_seen, metadata_ce_unseen, metadata_S, metadata_V_actual, metadata_lone_share, metadata_single_piece_share, metadata_pieces_per_word, metadata_pearson/spearman; contrasts, prediction outcomes, code check and data hashes go in top-level metadata. Validate with aii-json, write full/mini/preview. Also results/contrasts.csv, cells.csv, best_within.csv, equal_vocab.csv, accounting.csv, unseen.csv, correlations.csv, baselines.csv, predictions_check.csv, checks.json, per_word/<corpus>_r<rep>.parquet (word, test count, seen, log2 P at both bracketing models of every fixed cell, with weights), README.md, reproducibility.md. results/audit.py, sharing no analysis code, recomputes one G and one dG per corpus from the per-word files. State plainly any cut, deviation, unattainable cell and failed check, and make every sentence of the write-up agree with the tables. Optional, only if all else is finished: WikiText with add_dummy_prefix=True plus an unmergeable final '$' as end event.

## fallback_plan

Downloads slow or failing: resume hf_hub_download; run WikiText as soon as it is ready. If Gutenberg shards 04+ cannot be fetched, only one Gutenberg replicate is possible (694 books): report it descriptively, without intervals, and mark every two-corpus verdict undecided. sentencepiece 0.2.3 unavailable: use the closest version and report the code-check deviations. BPE reference cells differ: check in order the training SHA-256, row order by bare word, trainer arguments, then ngram.py against a brute-force dictionary implementation on toy data; do not start the grid until resolved. required_chars rejected by the trainer: append the missing symbol to the piece list and, for a word whose encoding yields unk, segment w[:-1] and append the final symbol; count such words. Separate-marker assertion fails: the bare-words-plus-'$' fallback. Vocabulary size not reachable: hard_vocab_limit=False and use V_actual. A cell unattainable (order 3 at 200,000 on Gutenberg is expected): report it as such, keep the 150,000 cell, never extrapolate. Interpolation error still above 0.01 bits after one midpoint round: keep the values, report the maximum and treat gaps smaller than it as undecided in the text. Time overrun: apply the cut order in sizing_assumptions; if at 4 h 45 min elapsed the grid is unfinished, stop it and analyse only replicates that are complete for all encodings, saying how many; with under 3 complete replicates in a corpus report it as incomplete. Memory trouble: one worker, or process Gutenberg shards one at a time. Unfavourable results are findings: if the fused encoding matches the optional one within 0.1 bits, or the separate-marker shift does not replicate, report that plainly against the frozen predictions.

## testing_plan

1) Toy tests on a few hundred synthetic words: for every seen context the KN and WB probabilities over V symbols sum to 1 (to 1e-10); WB word probabilities equal a brute-force dictionary implementation; analytic KN gradient matches finite differences (relative error under 1e-4); S equals a set-based count; interpolation returns endpoint values at S=B and refuses to extrapolate; viterbi and longest match give hand-computed results. Also check that SentencePiece uses the tsv count column as frequency (with one merge available, BPE must merge the pair from the row with the large count).
2) Encoding assertions on a 100k-word sample for all three encodings and both tokenizers at V=220 and 3300, including a fused run where a final letter is missing from training.
3) Code check against the reference cells (section 6).
4) End-to-end smoke run on round-1 WikiText rep 0 only (first 100k training words, V in {60,100,220,500}, budgets 1,500/4,000/12,000): units, analysis, per-word files, schema validation and audit.py must all run; confirm viterbi agreement >= 99.5%, lone share 1.0 for separate and 0 for fused, and near 0 under the ban except for fallback words.
5) Freeze predictions, then time three sizes on reserved WikiText rep 0 and extrapolate before launching.
6) After WikiText rep 0 finishes, inspect before continuing: S increases with V, every fixed cell is bracketed (except known unattainable ones), CE values are of the round-1 order (about 11-18 bits), no worker errors, per-replicate time as projected. Determinism: recompute one unit in a fresh process and compare exactly. Do not change predictions or grid in response to gap signs.

