# Code layout and file formats (all scripts must follow this; the method itself is in docs/plan.md)

Workspace root = the folder that holds this `docs/` folder. All paths below are relative to it.
Python: `.venv/bin/python` (numpy, scipy, pandas, pyarrow, huggingface_hub, sentencepiece 0.2.3, loguru, jsonschema, psutil, matplotlib are installed). No torch. Machine: Linux x86_64, **2 CPUs**, 16 GB RAM (cgroup).
Do NOT override HF_HOME (the datasets are already in the HF cache; `download.py` shows repo ids / revisions / file names; use `hf_hub_download(..., local_files_only=True)` to get local paths). Put temporary files in `scratch/`.
Every script that imports numpy sets, before the import, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, MKL_NUM_THREADS = "1".
Never kill processes by name; only by PID. Do not write outside the workspace.

## Files
- `prep.py`     data preparation (plan section 2)
- `ngram.py`    NGram class (plan section 3, arithmetic verbatim)
- `tok.py`      encodings, SentencePiece training, segmentation (plan section 4)
- `interp.py`   matched-size interpolation (plan section 8), used by run_units.py and analyze.py
- `run_units.py`  grid driver + midpoint check (plan sections 5, 8)
- `code_check.py` reference cells (plan section 6)
- `analyze.py`    contrasts, tables, per-word files, full_method_out.json (plan sections 9, 10)
- `results/audit.py` independent recomputation (imports NO project module)
- `tests/test_toy.py`  toy tests (plan testing_plan 1-2), runnable with `.venv/bin/python tests/test_toy.py`
- `configs/full.json`, `configs/smoke.json`

## Data tables (written by prep.py)
`<data_dir>/<corpus>/rep<r>/` with corpus in {wikitext, gutenberg}:
- `train_counts.parquet`, `dev_counts.parquet`, `test_counts.parquet`: columns `word` (str), `count` (int64), **sorted by word**
- `test_docs.parquet`: columns `doc_id` (int64), `word` (str), `count` (int64), sorted by (doc_id, word)
- `doc_ids.json`: {"train":[...],"dev":[...],"test":[...]}
Data dirs: full = `data/`; smoke = `data/smoke/` (holds `wikitext/rep0/`: round-1 WikiText replicate 0 with train cut to the FIRST 100,000 training words in document order, dev and test unchanged); code check = `data/codecheck/` (holds `wikitext/rep0/`: round-1 WikiText replicate 0, complete).
`results/data_manifest.json`: per corpus and replicate: documents, words, types per split, train_sha256; test target used; number of replicates; every assertion checked with value, expected, pass.

## Names
encodings: `optional`, `separate`, `fused`; tokenizers: `bpe`, `unigram`; conditions: `bpe`, `unigram`, `unigram_nolone` (lone-marker ban), `unigram_longest` (greedy longest match) - the last two exist only for encoding `optional`; character models: encoding `char27` / `char52`, condition `char`. smoothers: `KN`, `WB`.
Corpus seed index: wikitext=0, gutenberg=1.

## Config JSON (both configs have the same keys)
{"name","data_dir","rows_dir","units_dir","out_dir","corpora":[..],"reps":{corpus:[..]},"grid":[..],"fixed_sizes":[..],"cells":[[order,B],..],"budgets":[..],"encodings":[..],"tokenizers":[..],"char_orders":8,"workers":2}
full: data_dir "data", rows_dir "results/rows", units_dir "scratch/units", out_dir "results", grid/cells/budgets as in the plan, fixed_sizes = grid up to 11000 plus 20000, 24000, reps 0-4 for both.
smoke: data_dir "data/smoke", rows_dir "results_smoke/rows", units_dir "scratch/units_smoke", out_dir "results_smoke", corpora ["wikitext"], reps [0], grid [60,100,220,500], fixed_sizes same, cells [[1,1500],[2,1500],[2,4000],[3,12000]], budgets [1500,4000,12000].

## Units (written by run_units.py)
uid = `{corpus}_r{rep}_{encoding}_{tokenizer}_V{V}` (tokenizer unit) or `{corpus}_r{rep}_{char27|char52}` (character unit, orders 1..char_orders).
`<rows_dir>/<uid>.jsonl`: one JSON object per (condition, order, smoother). Keys: corpus, rep, encoding, condition, V, V_actual, order, smoother, S, ce_test, ce_dev, ce_seen, ce_unseen, ce_unseen_type, ce_type, lone_share_token, lone_share_type, single_piece_share_token, single_piece_share_type, pieces_per_word_token, pieces_per_word_type, pearson_seen, spearman_seen, pearson_unseen, spearman_unseen (NaN -> null), D (nested list or null for WB), seconds, flags (object).
 CE is in bits per word: ce = -sum(count*log2P)/sum(count) over that split. "seen" = test word that occurs in training. *_type = unweighted mean over test types. Correlations: log2P against log2(test count) over test types with test count >= 5, separately seen / unseen.
 flags holds e.g. required_chars_used, hard_vocab_limit_false, separate_fallback, viterbi_agreement (share of distinct words where viterbi == sp.encode, unigram conditions), ban_none_share.
`<units_dir>/<uid>.npz` (written atomically BEFORE the jsonl; a unit is done iff its jsonl exists). For each condition c in the unit:
 `c__lp_kn` float32 [n_orders, N_test_types] (log2 P, order 1 first; test types in test_counts.parquet order),
 `c__doc_kn`, `c__doc_wb` float64 [n_orders, N_docs] = per-test-document sum of count*(-log2 P), documents in ascending doc_id,
 `c__lone` bool [N_test_types], `c__npieces` int16 [N_test_types].
 char27 units additionally: `char__lp_wb` float32 [n_orders, N_test_types], and `char__lp_wb_train` float32 [n_orders, N_train_types] (train_counts.parquet order; needed to renormalise the word-list baseline).
`results/midpoint_<corpus>.json` (smoke: `results_smoke/...`, i.e. `<out_dir>/midpoint_<corpus>.json`):
 {"corpus", "rep":0, "checks":[{"order","B","encoding","condition","V_lo","V_hi","V_mid","S_mid","ce_dev_direct","ce_dev_interp","d_dev","d_test","within_0.01"}], "max_abs_d_dev", "added_V":[...], "extra_fixed_V":[...]}
 The grid of a corpus = config grid + added_V. The vocabulary sizes of unigram_nolone / unigram_longest = fixed_sizes + added_V + extra_fixed_V.

## interp.py
`interpolate(points, B, grid) -> dict | None` where points = {V: (S, ce_dev, ce_test)} of ONE (corpus, rep, encoding, condition, order, smoother) and grid = sorted grid V list of that condition. Candidate pairs = neighbouring grid values (V_lo, V_hi), both present in points, with (S_lo-B)*(S_hi-B) <= 0; a = (ln B - ln S_lo)/(ln S_hi - ln S_lo) (a=0 if S_lo==S_hi); ce = (1-a)*ce_lo + a*ce_hi. Several pairs: take the lowest interpolated DEV CE and list the others. None = unattainable (never extrapolate). Returns {V_lo,V_hi,a,S_lo,S_hi,ce_dev,ce_test,others:[...]}.
