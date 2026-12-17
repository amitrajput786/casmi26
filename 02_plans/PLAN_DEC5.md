# CASMI26 — reset plan (5 Dec, 18:45 IST)

## Facts (checked live, 18:40 IST)
- Deadline: 14 Dec 23:59 UTC (15 Dec 05:29 IST). ~9.5 days, 5 subs/day -> ~45 submissions left.
- Our best: C = 0.522 (B also 0.522). Rank 642 / 6867. Leader 0.575, #10 ~0.547.
- 0.69 is +0.115 ABOVE the #1 team. Not a realistic target. Working targets: 0.530 (safe), 0.550 (stretch, top ~10).
- S1 submitted 12:44, score PENDING. S2 (robust W=5.6) commit RUNNING in window 4.
- Public notebooks now claim 0.522-0.530 (Apex 530, 0524 strat, E015 0.522b) -> our 0.521 base may be stale.

## What failed and why (rules from now on)
| Sub | LB | Lesson |
| own v1/v4/v5 | 0.20/0.20/0.18 | candidate bank too small; own pipeline can't compete -> drop it |
| A public fork | 0.521 | the base everything rests on |
| B, C small fusion edits | 0.522 | small, local, rank-1-safe edits transfer (+0.001) |
| v8c inserts | 0.518 | inserts near the top cost more than they gain |
| v9.1 learned ranker | 0.397 | trained on a fake stack (100% fork evidence vs 20% real) -> collapse |
| VAL-R | MRR 0.93 | public pretrained models saw our VAL molecules -> leaked |
R1 No model learned on a simulated stack.  R2 No tuning on any bench that runs public pretrained models.
R3 LB is the only trustworthy bench: single-factor A/B vs current best, one change per submission.
R4 No single run gates the work: tracks run in parallel.  R5 Pre-register predictions as ranges.

## Tracks
A. RE-BASE (top priority, tonight/6 Dec): verify the newest public notebooks' real scores; fork the best one unchanged and submit.
   If >= 0.526 it becomes the base, then port C's v7 fusion on top (1 sub).
B. LB DECOMPOSITION PROBE (1 sub): C with ranks 2-25 blanked -> top-1 accuracy. Tells whether headroom is reordering (top-1) or coverage.
C. PLAUSIBILITY: S2 only if S1 >= 0.524.
D. TAIL-ONLY COVERAGE: insert our extra candidates (v7/analog/isomer generator) ONLY at ranks 16-25. Displacing a rank-20 stack
   candidate costs ~0.002 max per molecule; a hit adds 1/r. Safe by construction (v8c lost by inserting at rank 2-3).
E. LIST ENSEMBLE: rank fusion of 2-3 strong public final lists + C, rank 1 locked to the strongest list's top-1 unless all others agree.

## Daily cadence (5 subs)
05:30 reset | 2 subs: base/ensemble | 2 subs: single-factor edits on best | 1 sub: probe or retry
Finals (pick 2): best LB + best structurally different submission.

## 19:00 update — what's running, what was learned
RUNNING: win 12 C524 commit (0.524 base + C v7 fusion) | win 4 S2 commit | win 13 loop_lb.py (scores -> runs/LB_LEDGER.csv, auto-submit by rules)
Pre-registered: C524 expected 0.523-0.526 (C added +0.001 on 0.521). S2 only if S1 >= 0.524.
Learned (public, free):
- Best public notebook = 0.524 (omerfarukmerey). Gold line ~0.537, leader 0.575, #10 0.547.
- alexchilton 222 subs: 79 one-knob arms on a fixed base -> max +0.006, 42 lost (worst -0.047). Board moved by NEW SIGNALS, not tuning.
  => 0.55 needs one new strong signal (~+0.02) on top of 0.524. Tuning alone tops out ~0.53.
- Weak group (no lib match >= 0.825, pos mode): answer at rank 1 or MISSING; ranks 2-25 hold ~0.001 -> coverage + top-1, not reordering.
- Candidate recall caps class 2/3. Popularity priors / forward re-scoring often fail to transfer (dev biased to documented cpds).
- Private split 69% may be class-3 heavy (speculation) -> prefer class-3-robust picks for finals.
- RISK: forks inherit dataset eligibility (NIST-derived weights banned; build path needed for prizes). Affects prize eligibility.
BOTTLENECK: GPU, not submissions (2 concurrent batch GPU sessions + weekly quota). Every probe = one full GPU run.
NEW-SIGNAL CANDIDATES (queue after C524 lands):
 N1 C524 + tail-only coverage: v7/Hermes class-3 generated candidates at ranks 16-25 only.
 N2 C524 + weak-group swap: for weak molecules where v7 top-1 is a generated analog with high margin -> rank 2 (answer is rank 1 or missing there).
 N3 final-list ensemble of 0.524 + v214(0.522) + C (rank-1 lock to 0.524).

## 20:45 capacity finding
GPU is the hard limit: pending submissions' scoring reruns appear to occupy the 2 batch-GPU slots (~8h each). S4 queued 90 min with
none of our kernels running. => about 1 new arm per 8h, ~25 arms max to the deadline. Every arm must be high-value and single-factor.
Check the Kaggle GPU quota page (Settings -> quota) to confirm hours left this week.

## 6 Dec 04:16 — C524 = 0.525 (NEW BEST, rank-1-safe v7 fusion transfers twice). Base for all arms = C524.
Blocker: GPU quota. S4 queued. Finals so far: C524 (0.525) + C (0.522, different base) as fallback pair.

## 6 Dec 08:50 — ROUND 2: improve the C524 approach (LB bandit, one knob per arm, pre-registered)
Why S1 failed (0.510): prior-based reorder of ranks 2-25 pushed real answers at ranks 2-5 down -> CLOSED.
Why C524 worked (0.525): guarded, rank-1-safe fusion of OUR v7 list, applied only where the stack has no library hit
  (lib_cos < 0.95; on the commit set only 12/400 qualify, on the hidden test far more).
Arms on C524 (loop_lb2.py, window 13 pushes -> verifies log -> submits):
  S4c swap? no | weak-group coverage, weak ids frozen before v7 | expect 0.525-0.528 | require "[s4c] weak ids frozen: N>0"
  F1  rank-1/2 swap margin 1.5 -> 1.0                           | expect 0.522-0.528 | require swap_margin 1.0
  F2  gen-only insert rank 3 -> 2                                | expect 0.524-0.527 | require ins_rank 2 (pushed when a slot frees)
Bandit rule (next arm follows the winner, never the loser):
  F1 > 0.525 -> try swap 0.75 | F1 < 0.525 -> swap stays 1.5
  S4c > 0.525 -> R2 margin 1.0, tail 10 | S4c <= 0.525 -> weak coverage closed
  F2 > 0.525 -> insert margin 0.25 | else insert stays at rank 3
  Combine all winners into one final candidate (C524 + winners) for the final pick.
Disk: 14G -> 27G free (unused fwsim/venv312 + 5 re-downloadable Kaggle output dumps + pip cache). Conda envs of other projects untouched.

## 6 Dec 10:25 — ROUND 2 evidence (exp_claude_r2/, all on the REAL VAL-R stack; Hermes H9/H10 had run on a fake world)
| test | result | verdict |
| C knob grid (29) | all within 1 molecule of C (swap 1.0 = C, swap 2.0 +0.002 = 1 mol, insert knobs 0) | fusion knobs exhausted |
| v7 promotion events | v7 top-1 at stack rank 3-10 right 2/40; outside the stack right 0/36 | extensions rejected |
| stage rollback x group | all lose on VAL-R, incl. the LB-winning weak rollback | VAL-R biased; LB-only direction |
Arms now: S4c, F1 (running, expect ~0.525) -> R1 (weak incl. neg mode), R2 (lib_tau 0.9) (queued). F2 dropped.
Honest limit: no local bench can certify +0.004 (1 molecule = 0.002-0.004 on 250 mols; bench wrong on 2 of 5 known LB results).

## 6 Dec 11:05 — RESEARCH RESULT -> new arms G1/G2 (full write-up: project doc casmi26-research-dec6.md)
Our edge = v7 (C524 0.525 > all public <= 0.524; STRAT tuning saturated publicly).
v7 precision by margin (VAL-C/VAL-B/VAL-B3): 1.5-2: .28/.50/.26 | 2.5-3: .75/.89/.44 | >=3: .82/.97/.56 -> C's 1.5 swap admits coin flips.
G2 (pushed 10:26): swap 2.5 + rank-2 insert at v7 margin>=3 (rank 1 locked; VAL-R cost 0.0000). G1 (pushed): swap 2.5 only.
Withdrawn: S4c, R1 (weak evidence; Kaggle runs ~1 job at a time). Held: F1. Dropped: F2, R2.

## 6 Dec 11:05 — HARD TEST (LB-calibrated worlds, exp_claude_r2/05b) -> G3
Worlds = real VAL-R stack degraded to LB level + v7 degraded to its VAL-B3 (novel) reliability; kept only if they reproduce
LB facts (C gain 0..+0.006 over stack; v8c-like < C). 26/108 pass.
worst/mean vs C524: F1 -0.008/-0.002 | G1 -0.004/+0.001 | G2 -0.002/+0.012 | G3 (s2.0 + hc>=2.25 @2) +0.0055/+0.016 | v8c -0.068/-0.028
G3 pushed 11:03 (QUEUED - Kaggle runs ~1 job; quota unknown). G2b behind it. G1b dropped.
