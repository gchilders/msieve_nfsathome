# Polynomial selection: working notes

Notes distilled from the 2026 rework of NFS polynomial selection: GPU
stage 1 in `^/branches/stage1opt`, and stage 2 size optimization in
`^/branches/polysize`, merged to trunk in r1131. Root optimization
work continues in `^/branches/rootopt`. These notes record what was
measured and why the code looks the way it does, so that later work
doesn't have to rediscover it. Numbers are from a Quadro P1000
(Pascal, sm_61, 5 SMs) and an i9-12900K unless stated otherwise.

## How to measure

- **Inputs:** `rsa100` ... `rsa896` (one directory above the checkout).
  The most useful are rsa155 and rsa200 (degree 5), and rsa250 and
  rsa768 (degree 6).
- **Reproducible stage 1:** `-R seed1,seed2` fixes the random seeds,
  which fix the random special-q start for each coefficient. This is
  only reproducible with one stage 1 thread (`stage1_threads=1`).
  Two seeded runs of the same build give identical hit sets.
- **Run from the checkout directory:** the GPU kernels (`*.ptx`) are
  loaded from the current directory. Put output elsewhere with
  `-s <dir>/name -l <dir>/name.log`.
- **stdout is block-buffered** when redirected. Use `stdbuf -oL` when
  watching progress lines, or the tail of the output is lost when a
  run is killed.
- **Compare hits on equal work:** a hit count only means something
  per special-q root searched, or per batch. Runs that got further
  have seen different special-q. Duplicate `.m` lines are normal: one
  leading coefficient P can factor as p1*p2*q in several ways.
- **Profiling on Pascal under WSL2:** `nvprof` timing and traces work.
  `nvprof --metrics`, `ncu` and `nsys` don't. Use kernel durations,
  the `GPU_DEBUG` event timers, or ablation runs instead.
- **Time limits:** `-d N` is in minutes. `poly_deadline=X` is in
  CPU-seconds summed over stage 1 threads, and counts GPU time too
  (see below).
- **Stage 2 yardstick:** a fixed corpus of stage 1 hits (`.m` files)
  run through `-nps`. Compare the distribution of the final score and
  the time per hit, not single polynomials. The size score ranks size
  optimizers, not finished polynomials; only `-npr` (Murphy E) does.

## Stage 1 (collision search)

### What determines a hit

Kleinjung's bound: the third-highest algebraic coefficient is about
(correction to m0) * m0 / P^2, where P = p1*p2*q is the leading
rational coefficient. A collision at sieve offset res (measured from
the middle of the sieve) gives a correction of about res*q^2, so
`handle_collision` accepts it only when

	|res| <= (coeff_max / m0) * (p1*p2)^2

**q cancels.** The acceptance window depends only on the p pair. This
one fact explains most of what follows.

### The special-q / p trade-off

- `min_specialq=X` caps p_max at sqrt(p_size_max / X). The p arrays
  get smaller and there are more of them.
- With a sieve of the old size p_max^2, raw GPU collisions rose 38x
  going from the default to 1e11 on rsa200, but `handle_collision`
  rejected 51% of them at 1e9, 94% at 1e10 and 99% at 1e11: the sieve
  was far wider than the acceptance window.
- **Window sieve** (`stage1_sieve_size()`): the sieve size is
  min(p_max^2, 2*(coeff_max/m0)*(p_min*p_max)^2). That window is
  sized for the middle of the range of pair products. At default
  settings it is larger than p_max^2, so nothing changes; it only
  takes effect when `min_specialq` shrinks p.
  - The transform kernel emits zero entries for a root whose first
    offset lies past the end of the sieve. It must, now that the
    sieve can be smaller than p^2.
  - The array size is 1.1 * sum(sieve_size / p^2) over the roots,
    plus 1000, instead of the old 3 * (number of p roots).
  - 32-bit p always use 64-bit keys.
- **Window scale** (multiplying the p_min^4 window): rsa200 peaks at
  3 to 5 (flat within 3%) and rsa250 at 5.76 = 2.4^2, the current
  default. Below about 2.5 hits fall steeply, because windows lose
  acceptable collisions; above about 6 they fall gently. It isn't
  worth tuning per input until more sizes are measured.
- **Accepted hits per minute** (P1000, seeded 1-minute runs):

  | input  | default | best `min_specialq` | best, plus window sieve |
  |--------|---------|---------------------|-------------------------|
  | rsa200 | 873     | 1626 at 1e9         | about 2200-2400         |
  | rsa250 | 338     | 589 at 1e11         | about 1040              |

  The CPU build with 24 threads gets 1.3-2x the P1000's rate. The
  CPU gains about as much from `min_specialq`, but almost nothing
  from the window sieve (0 to +13%), because its per-root arithmetic
  dominates, not sorting.
- **Hit quality and smaller p.** In the earlier p_max scaling runs,
  with the old p_max^2 sieve and the old size optimizer, the fraction
  of hits under a fixed size-norm cutoff fell about 2x per halving of
  p_max. With the window sieve and the joint size optimizer, the
  share of good polynomials drops once, when the window sieve takes
  effect, and then stays flat (see the section on the automatic
  choice of special-q below). So raw hits are a usable objective,
  with ties broken toward larger special-q.
- `P_SCALE` (p_max / p_min = 2.4) has no special justification. It
  interacts with the window scale and has never been swept.

### Batch work and the GPU kernels

- The rsa768 baseline before this work: bucket sort pass 1 was 74% of
  GPU time. After the cached pass 1 (each subarray sorted in shared
  memory, then written out linearly) it is 11-25% cheaper, and pass 2
  now dominates at 9 or more bucket bits.
- **Bucket bits:** use the fewest bits (5 to 11) such that each bin
  holds at most 2560 keys. Pass 2 has one kernel,
  `BucketSortPass2<256, 15, 9, 1000>`. It loses nothing at 5300 keys
  per bin and a lot at 8700; `MAX_BUCKET_KEYS` is 5632. Dropped
  entries are reported in `found[0].p2` and logged once per
  coefficient.
- **Small arrays:** the 32-bit small kernel (full-key unsorted search)
  beats the buckets up to about 7000 keys per array. Trunk r1106's
  32-bit bucket path reported the key prefix as the offset, so every
  hit printed `crap`; don't use that version as a reference.
- GPU cost per key is flat at about 0.8 ns down to 10k-key arrays, so
  small arrays carry no hidden overhead. Below about 2^14 entries per
  array the transform dominates and the hit rate collapses, e.g. rsa200
  at 1e12 got 60 hits per minute with 1000-key arrays.
- Batch sizing uses the real scratch size (`plan_collision_search`).
  Host generation of special-q was always under 0.3% of the time.
- **Host thread spinning (fixed):** the found array was pageable
  memory, so `cuMemcpyDtoHAsync` waited for the whole stream and the
  driver spun while it did. Under WSL2 both `cuStreamSynchronize` and
  `cuEventSynchronize` also spin, whatever the `BLOCKING_SYNC` flags
  say. The found array is now pinned (`cuMemAllocHost`), and
  `wait_for_event()` polls `cuEventQuery` every 50 us and sleeps in
  between. That took the host thread from 100% of a core to 4%, with
  the same throughput. Native Windows still uses
  `cuEventSynchronize` and has not been checked.

### Time limits and dividing work

- **Accounting:** `stage1_add_elapsed()` adds every thread's host CPU
  time plus its GPU time (`gpu_elapsed`, summed from each batch's
  events and ignoring batches longer than a minute, as after a
  suspend) to a shared total. Threads stop when the total passes the
  deadline. Batches take milliseconds up to a few seconds for the
  largest inputs.
- **Per-coefficient budget:** deadline / (stage 1 threads *
  `coeffs_per_thread`), default 10. Before this was added, a
  hard-coded 100 days let large inputs spend the whole search on one
  coefficient.
- **Random start instead of random pieces:** each coefficient starts
  at a random special-q, works upward and wraps around to the bottom
  of the range, until the range is finished or the budget runs out.
  `job=I/N` restricts each coefficient to the I-th of N equal parts of
  the special-q range, for runs that coordinate without talking to
  each other.
- **Which inputs finish a coefficient's whole range** (estimates; one
  GPU thread, default ranges):

  | input      | special-q range | full range  |
  |------------|-----------------|-------------|
  | up to rsa180 | up to about 2e7 | minutes   |
  | rsa200     | 1 - 5.9e8       | about 12 hours |
  | rsa768 (degree 6) | 1 - 1.6e9 | about 17 days |
  | rsa250     | 1 - 3.6e10      | about 2 years |

  Up to rsa180 the random start only changes the order of the hits.
  From rsa250 up it decides what gets searched, and independent runs
  rarely overlap.
- **Parsing `min_specialq`:** keep `strtod`. Exactness above 2^53
  doesn't matter for a bound that only feeds floating-point
  arithmetic, and `strtoull("1e10")` would silently return 1.

### Automatic choice of special-q

Unless `min_specialq=` is given, a tuner task submitted ahead of the
first coefficient chooses the scale applied to the default p_max
(`choose_p_scale` in `stage1.c`). The pool runs tasks in order, so
the tuner starts first; any other threads search at the default size
until it finishes, then end that search after the current batch and
restart the coefficient at the chosen scale. The per-coefficient
budget covers all passes over a coefficient (`coeff_used`).

- **Candidates:** p_max steps down by sqrt(2), up to 12 steps. For
  each one a trial search of about 1 s (at least 2 batches) measures
  the time per special-q root, and the yield model
  (`stage1_yield_finish`) predicts hits per root. The steps stop
  once the predicted rate falls below 70% of the best, or the arrays
  fall below 256 expected entries. The chooser takes the smallest p
  whose rate is within 10% of the best. Hits found by trials are
  kept.
- **The yield model:**

	Y = (1/S) * sum over pairs of p roots of n1*n2*min(1, 2W/S)

  with n = S/p^2 offsets per root, S the sieve size and W the
  acceptance window above. It is evaluated over 256 bins of log p.
- **Choices made** (P1000, one thread):

  | input   | scale | p range        | tuning time | hits/s vs default |
  |---------|-------|----------------|-------------|-------------------|
  | rsa100  | 0.5   | 2.7k - 6.4k    | seconds     | about 1.6x (predicted) |
  | rsa130  | 0.5   | 2.2k - 5.3k    | seconds     | 1.57x measured    |
  | rsa155  | 0.25  | 17k - 40k      | seconds     | 4.3x measured     |
  | rsa200  | 0.177 | 335k - 805k    | 7 s         | about 3x          |
  | rsa250  | 0.177 | 677k - 1.6M    | 32 s        | about 3x          |
  | rsa768  | 0.177 | 294k - 706k    | under 1 min | about 3x (predicted) |

  rsa155 gains the most because its arrays drop below about 7000
  keys, where the small-array GPU kernel is much cheaper.
- **Checking the model** on rsa200 (default, then 1e9 to 3e10) and
  rsa250 (default, then 3e10 to 1e12), one coefficient each:
  - Measured `.m` lines per special-q root are 0.90-1.10 of Y.
  - The GPU's raw collision count matches the model's count before
    the acceptance window to within 11%, and the fraction
    `handle_collision` accepts matches the model to within 2%.
  - Predicted and measured best are 2e9 for rsa200 and 1e11 for
    rsa250. The rate is flat near the optimum, with the top two
    settings within about 4%.
- **Duplicates:** distinct hits are 3-17% fewer than lines, and the
  share grows as p shrinks.
- **What doesn't cause errors:** gcd(p, q) > 1, p1 = p2 and
  gcd(p1, p2) > 1 had no effect. The special-q factory builds q
  almost entirely from primes below 100, raised to powers (for
  example 17^3 * 29^3 * 31^2), and p's factors start at 100. So p
  and q are already disjoint in practice, and a residue-class split
  of the primes would gain nothing.
- **Quality:** size-optimizing the sweep hits shows the share of
  top-10% polynomials drops from about 19% at the default to about
  9% once the window sieve applies, then stays flat as p shrinks.
  Good polynomials per second still peak with the raw rate, or
  slightly beyond it at larger special-q, at about twice the
  default rate (rsa200 4e9, rsa250 1e11-3e11). That is why the
  chooser breaks ties toward larger special-q.

### Roots per special-q

Special-q are required to have at least `q_min_roots` roots: the
degree d, or 1 for inputs that are small for their degree (degree 4
below 100 digits, degree 5 below 110). Both drivers use the same
value.

- **History:** the GPU's minimum of d came from r647 (2011, the
  experiment that enabled the large GPU collision search for all
  degree 5 and 6 inputs) and stayed. The CPU always used 1.
- **Why d is better for larger inputs:**
  - On rsa200, a minimum of 1 gives 3.2-3.6x as many special-q per
    stretch of the range, but only 1.3x as many special-q roots. The
    extra q are mostly products of single-root primes.
  - It also raises the cost per root by 3-19% on both GPU and CPU,
    because each special-q's inverses mod every p are shared by
    fewer roots.
  - With the window sieve the yield per root doesn't depend on q, so
    extra special-q only help when the range runs out, which happens
    for small inputs.
- **Degree 6 is unaffected:** at the tuned sizes (q near 1e11 for
  rsa250) every usable q already has at least 6 roots.
- **The trivial lattice** q = 1 is no longer searched by either
  driver. The CPU used to search it when the range started at 1, and
  trunk's GPU driver did before r1100; it is one root among
  thousands. The special-q generator never produces q = 1, since it
  only returns products of at least one factor-base prime.

### Batch modular inverse

Both drivers compute q^-2 mod p^2 for every (p, special-q) pair of a
batch with Montgomery's batch inversion: a chain of products of the
q, one modular inverse per p, then a pass back through the chain.

- **Coprimality is checked once per chain.** The product of all the
  q of the batch is built without any gcds, and one binary gcd of
  the product against p confirms that every q is coprime to p (p is
  odd, so the power-of-2 Montgomery scaling doesn't matter). Only if
  that fails is the chain rebuilt with a gcd per pair, leaving out
  the q that share a factor with p. That is rare, since the
  special-q are almost always disjoint from p (see above).
  - GPU, rsa200 at the tuned scale: `batch_invert_p32_q64` dropped
    from 14.9 to 7.3 ms per call (10.6% to 5.5% of GPU time),
    exactly what a build without any gcd gave. The per-pair gcd was
    a binary gcd in emulated 64-bit arithmetic on q and p.
  - CPU, rsa200: time per special-q root fell 26-39% at every
    scale, and the best expected rate rose from 2.5 to 3.6 hits/s
    on one thread. The per-pair q mod p (`mp_mod64`) and Euclid gcd
    (`mp_gcd_1`) both used divisions.
- **Only the first q of a chain is reduced mod p^2.** Montgomery
  multiplication needs only a*b < n * 2^64, so once the product is
  below p^2 the later q can go in unreduced, and so can the q used
  by the pass back. But the first q starts the product, and
  `mp_modinv_1` and `mp_modinv_2` require their input to be less
  than the modulus. With small p the special-q can exceed p^2.
  - The CPU reduces it with one Montgomery multiply by 2^64 mod p^2
    (`reduce_pp`, using the `mont_r1` field of `p_packed_t`). The
    GPU's `Arith::mod` already did this whenever q fits in the type
    of p^2, and uses Mayer's division only for 64-bit q with 16-bit
    p.
  - The CPU's coprimality test is `gcd64_odd`, a binary gcd without
    divisions, built on a portable `ctz64` in `cpu_intrinsics.h`.
- **Hensel lifting** (doing the chain and the inverse mod p, then
  lifting each inverse to p^2) would work, since the pass back only
  uses products of q from the same chain. But it saves only one of
  the four 64-bit multiplies per pair, for about 1% of GPU time.
- **Where the GPU time goes now:** `transform_p32_q64` is about 58%
  at the tuned rsa200 scale, so that is the kernel to work on next.
- **Nondeterminism:** repeated GPU runs with the same seed find about
  0.2% different hits, with no drop warnings, both before and after
  this change. Trunk was deterministic in October 2026, so something
  in the newer collision search depends on thread timing. This makes
  hit-set comparisons between GPU builds noisy; compare against a
  second run of the reference build.

### Open work in stage 1

1. **The window scale** (5.76) was tuned on raw hits. A narrower
   window trades raw hits for a higher share of good ones, so it is
   worth sweeping on good polynomials per second.
2. Sweep `P_SCALE`.
3. Find the source of the GPU run-to-run nondeterminism.
4. Find out whether native Windows also needs the polling wait.
5. Speed up `transform_p32_q64`, now most of the GPU time.

## Stage 2 (size optimization)

### The search (`optimize_joint.c`, `optimize_cvp.c`)

- **The joint search is used for all degrees.** The old size
  optimizers (`optimize_init.c`, `multi_poly.c`, the multi-precision
  Newton code, `ode.c`, `minimize_hom.c`) were removed. The
  double-precision Newton code in `common/minimize.c` was kept.
- **What stage 1 leaves:** the top three coefficients are small; the
  rest are random. For degree 5 a large skew hides the middle
  coefficient. For degree 6 the norm is dominated by the square of
  the middle coefficient, so its top bits must be cancelled by
  rotation and translation together.
- **Candidates:** q = c_{d-3} = n/d, applied by rotating d*f. The
  resultant of coefficients d-2 and d-3 in u gives the target q*
  (usually a close pair of roots). The candidates are small Farey
  fractions, numerators near d*q* for each d, and the continued
  fraction convergents of q*. Degree 4 uses denominators of at most
  3, since larger ones change the leading coefficient's scale for no
  gain.
  - For each n/d the translation u is solved for again: it is a real
    root of the quartic that cancels coefficient d-3, including the
    carry from reducing coefficient d-4 mod g0.
  - Integer translations near each root are scored after greedy
    reduction of the low coefficients. The best `JOINT_HEAP_SIZE`
    (50) go to the CVP pass. A heap of 1000 gave the same outputs as
    50 on 3500 hits.
- **CVP pass:** the remaining rotations by lattice reduction (Babai)
  in the skew-scaled norm. Rounding each rotation separately after a
  continuous optimum was the weak point of all the older code; the
  variables are strongly coupled.
- **Why not continuous minimization:** F has deep valleys reachable
  only with non-integer t and c. Trust-region Newton on F reaches much
  lower continuous minima than Newton on |grad F|^2 (which converges
  to saddles: 89% of Hessians were indefinite), but rounding afterwards
  throws away about 95% of the gain. Discrete search over (u, n/d)
  plus lattice reduction avoids both problems. At a near-double root
  of the resultant the Jacobian is nearly singular by construction.
- **Norm:** the radial (integrated L2) norm everywhere, with weights
  proportional to (i+j-1)!! (2d-i-j-1)!!. The rectangular norm is
  what older optimizers used; the radial one is more robust and
  should be used exclusively. The root optimizer still uses the
  rectangular norm, with `size_weight` as the single point to switch.
- **Best skew:** it is the positive root of the stationary polynomial
  p(w) = sum (m - d/2) e_m w^m. It is found by recursive sign-change
  bracketing with safeguarded Newton, bisecting in log w between
  Cauchy bounds.
  - If there is exactly one sign change, Descartes' rule gives a
    unique positive root and a single search. The minimum was unique
    in all but 3 of 8 million calls.
  - `cvp_best_skew_fast` searches only from a warm start (the
    previous candidate's skew). The final candidate always gets the
    exhaustive search.
  - Derivatives with a zero constant term (degree 6) must take the
    sign from the lowest nonzero coefficient. Arithmetic halving
    from a Cauchy bound near 1e25 ran out of iterations; bisect in
    log w instead.

### The score

- **The smallest norm is the wrong target.** Cancelling coefficients
  at a small skew gives the smallest norm, but then every rotation is
  expensive and the root sieve finds little. Candidates are ranked by

	J = ln(norm) - 0.22 * ln(room) + 2.0 * alpha_proj

  and the effective norm exp(J/2) is what the stage 2 bound and the
  `.ms` line use. The weights were fitted for degree 6 only.
- **The bounds** (`stage2_norm` defaults in `poly_param.c`) were
  recalibrated to J, as fits in ln k.
- **Several outputs per hit:** up to `JOINT_NUM_OUTPUTS` (2) outputs,
  distinct by fraction n/d and within `JOINT_OUTPUT_MARGIN` (0.5) of
  the best score. Candidates with the same fraction differ only by a
  translation plus rotations of degree at most d-4, which the root
  sieve covers anyway.

### Projective alpha

- At y = 0 mod p, only the top K coefficients matter mod p^K.
  Translation fixes the point at infinity, so projective alpha is
  exactly invariant under translation. Rotations within one fraction
  only change a_{d-3} and below.
- **Identity used:** sum over i of (roots mod p^i)/p^i = sum over
  y = 0 mod p, y mod p^K, of min(v_p(r(y)), K) / p^K.
- `analyze_poly_roots_projective_approx` evaluates the reversed
  polynomial at every y = 0 mod p, modulo 2^8, 3^5, 5^3 and 7^2, and
  looks up tabulated min(v_p, K). The coefficients are reduced once
  mod 256*243*125*49, and only the top few coefficients are needed
  for each prime. The p = 2 loop runs in uint32 with no reductions
  and auto-vectorizes. Horner's rule beat forward differences here.
  The heap score uses this approximation; the final score uses the
  exact `analyze_poly_roots_projective`. The correlation with the
  exact value is 0.93, with a +0.11 bias.
- `get_root_freq` could drop high coefficients for the projective
  levels i <= d, but it is only 0.7% of the time. Lifting suits deep
  exact powers (2^15 would need 16384 evaluations with the identity);
  the identity suits fixed shallow depths.

### Speed

- About 30 ms per hit at rsa155 before the speed work, about 11 ms
  after. On the test sets against r1129: rsa110 11.7 to 6.6 s, rsa155
  10.1 to 5.5 s, rsa768 13.9 to 7.3 s, with outputs nearly unchanged.
- Remaining costs, in order:
  - the translation roots (a complex Jenkins-Traub solver, 21-26%);
  - the skew Newton searches;
  - the projective alpha approximation (11-18%);
  - the CVP lattice work.
- **Next target:** real translation roots without complex arithmetic,
  by bracketing plus a test for near-real pairs. For degree 4, stage 1
  finds hits so fast that size optimization throughput is the
  limiting factor.

## Root optimization (`^/branches/rootopt`)

- The root sieve has a generic size model (`size_min`), with
  `size_point_t` and `size_model_t`; it replaces `optimize_basic`.
  Once trunk is merged there, the `optimize.c` dependencies can be
  removed.
- **From Shi Bai's root sieve work** (degree 6):
  - simple roots need no lifting;
  - multiple roots lift all or nothing;
  - only 1 in p of the slopes gives a multiple root;
  - a p^2-ary tree per prime power, combined by CRT, with sieving on
    the sublattice.

  These are the candidates if the root sieve's exact alpha becomes a
  bottleneck.
- **Deferred:** global best-N selection before the root sieve. Users
  already root-sieve only the best size-optimized hits from a whole
  search, but one msieve run can't see other processes. Proposed: an
  `-npr` mode that ranks all `.ms` lines by J (removing hits that are
  duplicates across runs) and root-sieves only the best N, then later
  an in-run bounded heap in place of the per-hit `stage2_norm` test.

## Conventions

- **Indentation is tabs only:** no tab-plus-space alignment, and
  continuation lines are two tabs deeper.
- Keep experiments out of the tree. Working directories used so far
  live in `../polysize-work`.
