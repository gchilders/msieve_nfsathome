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
  should be used exclusively. The root sieve now uses it too
  (`size_weight` calls `cvp_radial_weight`). Before that, it was
  handed the radial size as `initial_norm` but measured rotations
  in the rectangular norm. Radial sizes are about 14x (degree 4),
  18x (degree 5) and 33-44x (degree 6) larger, so its bounds reached
  far beyond their nominal multiples. Scaling the bounds by that
  ratio for each polynomial reproduced the old results to within
  about 2%. With the radial norm and the bounds at their nominal
  multiples (cap `ROOT_NORM_CAP` = 100), the rootsize corpus gave
  Murphy E of 1.09 (degree 4), 1.05 (rsa110), 0.99 (rsa155/190)
  and 1.05 (rsa768) times the old, at 4-13x less time on the large
  inputs. A cap of 30 or less lost on large degree 5 inputs. 1000
  was no better than 100 and cost several times more. Two degree 4
  inputs whose old result was found only far out (alpha -4.65)
  now give no polynomial.
- **Projective alpha in the root sieve:** rotation changes a_3 and
  below, which enter the projective roots mod p^4 and higher, so
  projective alpha is not fixed under rotation. On 3 of 13 RSA-768
  inputs the old winners' projective alpha differed from the input,
  by up to 0.18 at cap 100 and 0.46 at cap 1000, in both directions.
  `root_sieve_line` now adds each candidate's change in
  `analyze_poly_roots_projective_approx` (p up to 7) to its alpha,
  before the coarse cut. The sieve itself still scores affine roots
  only. On the rootsize corpus this costs no time, never loses, and
  gained 6.1% on one RSA-768 input, whose old winner had silently
  lost 0.18 of projective alpha; all other inputs were within 0.4%.
- **Heap rescoring:** the sieve's alpha only covers primes up to 100,
  and primes 100-500 add roughly 0.2 sd of alpha it cannot see. The
  root heap holds `ROOT_HEAP_WIDEN` (10) times the 200 candidates
  that get `optimize_final`. Those are the best by log(size) plus
  the exact alpha to `ROOT_RESCORE_BOUND` (500). Against the
  previous build on the rootsize corpus: rsa155/190 1.019 (6 of 10
  better, up to 6.8%), rsa768 1.003 (3 of 13 better, up to 3.0%),
  never worse, and 3-5% more time. Degree 4 and rsa110 do not
  change. Exact alpha to 100 changes nothing, so the gain comes
  from primes 101-500. Alpha to 2000 adds about 0.2% on degree 5
  at twice the extra time, and widening only 3x keeps most of the
  degree 5 gain but little of the degree 6 one.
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
- **The room budget** (`joint_room_budget`) multiplies the norm,
  which is the square of the size, while `ROOT_NORM_CAP` multiplies
  the size. Degree 6 uses 10^4, matching the root sieve's cap of 100.
  Refit against the radial sieve's `-npr` results, room at 10^4 to
  3*10^4 ranks best (Spearman 0.935 against 0.906 at 100, in-hit
  pairs 0.897 against 0.881), and the implied weight is 0.24, so 0.22 is kept.
  The room grows by about 19.8 against budget 100, so that offset is
  subtracted to keep J on the scale of the `stage2_norm` defaults.
  Degrees 4 and 5 keep 100: at degree 5 an A/B over budgets 9,
  900 and 10000 moves E by at most 0.6% (below).
- **What room cannot see.** Union over skew adds a nearly constant
  0.33 (degree 6) or 0.44 (degree 5) to the room, and translation
  hardly matters, so neither changes the ranking. After room and
  alpha_proj, the realized alpha left unexplained has an sd of 0.44
  within a hit on degree 6. Close to half of that is root sieve
  sampling noise: the sieve scores about 2^33 of 2^97 rotations at
  cap 100, and changing the cap by 3x moves a polynomial's alpha by
  sd 0.25-0.5.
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
- **Degree 5 lattice corpus** (`root_lattice_deg5.c`; `-npr
  "lattice_corpus ..."`): the front half of a lattice root sieve,
  with no sieve yet. For each `.ms` line it writes one JSON record
  to `<dat>.lat` instead of root sieving. The record holds the true
  per-c1-line c0 bounds of the rotation region at each cap, the
  condition sets considered, and the best cosets with their line
  structure, Gauss-reduced basis, exact point counts and predicted
  mean and best alpha. Options: `lattice_caps=10:30:100` (colons,
  because a comma selects the old-style coefficient range),
  `lattice_points=29` (log2 of the points per coset) and
  `lattice_cosets=20`. It ports `latsieve/d5bounds.py` and
  `d5select.py`. At equal caps it matches them on extents, branches,
  areas and chosen sets, at about 1 s per input against minutes.
  - Caps multiply the input's own size, as `ROOT_NORM_CAP` does. The
    prototypes used the size after their own re-optimization. On
    rsa110_l107729 that moved to another local minimum (skew 1373
    against 2104, 0.81x the size), so their caps there are 1.24x
    smaller.
  - Minimizing over the rotations and the skew together finds
    spurious minima at skew far below 1, so the optimum fixes the
    input's skew and translation and fits c* there.
  - If enumerating many lines gets expensive, an alternative is to
    detect when the size is in another minimum's basin, find that
    minimum once by Newton in (skew, translation) (`minimize.c`),
    recenter there, and size c0/c1 outward. Not needed yet.
- **Degree 5 lattice sieve** (`-npr "lattice_sieve ..."`, in
  `root_lattice_deg5.c`): in place of the line sieve, the first
  `lattice_mix=7:7:6` cosets of each cap's corpus (caps 10:30:100) are
  sieved over the cap's whole region, and the best 2000 by log size +
  sieve alpha fill the root heap, which then goes through the usual
  rescoring and `optimize_final` (or `RS_DUMP`). It ports
  `latcorpus/lsieve.py`. Each prime's roots become one periodic
  pattern along a coset line. The pattern is rotated per interval into
  a wheel of 16-byte words added with SSE2, and the top 25 per
  interval are ranked by interpolated log size minus score; words that
  can't beat the 25th best are skipped.
  - On the 20 inputs of the corpus, against the line sieve (log size
    + alpha to 500, smaller is better): best -0.013, top 10 +0.010,
    top 200 +0.045. The best is better on 8 inputs and equal on 6. It
    matches the Python prototype on the best and top 10 on 19 of 20
    inputs.
  - No Nelder-Mead in the sieve. Each interval gets a size model
    from the bound table. The floor is computed at the interval's
    skew and translation, and the squared size rises quadratically
    on each side to the bound at the interval's ends. The model ranks
    the points within an interval (from 33 samples) and ranks the
    survivors in the lattice heap (4000, `LAT_HEAP_SIZE`); `size_min`
    is computed only for those, on the way to the root heap.
    - Quality (best/top10/top200 vs the line sieve), against exact
      Nelder-Mead throughout (-0.013/+0.010/+0.045): -0.013/+0.011
      with heaps from 2000 to 16000, top 200 +0.056 to +0.053.
    - Sizing went from 5.8 s to 0.2 s on rsa110_l107729.
  - About 7.5 s per input against 2.1 s for the line sieve (6 inputs
    run one at a time: 45 s against 12.4 s). Sieving 6.8e9 points
    is about 85% of it and coset selection (mostly the bound table)
    about 10%.
  - Fewer points per coset (`lattice_points=`) loses quality steadily.
    Best/top10/top200: 2^28 +0.021/+0.038/+0.089, 2^27
    +0.057/+0.093/+0.137, against -0.013/+0.011/+0.052 at 2^29.
  - Overlapping cosets of different caps find the same points, so
    the heap drops duplicates on insert (the Python mix had about 40%
    duplicates).
  - Islands are rare, but the region fills its bounding box poorly
    (`latcorpus/hull.py`, from the bound tables of all 20 inputs).
    Line hulls run from the first interval start to the last interval
    end; region area as a fraction of:

    | cap | line hulls | bounding box | lines crossing 2+ islands |
    |---|---|---|---|
    | 10 | 1.000 (min 1.000) | 0.73 | 0.0% |
    | 30 | 1.000 (min 0.994) | 0.63 | 0.1% |
    | 100 | 0.992 (min 0.909) | 0.56 (0.33-0.82) | 0.8% |

    So filling the gaps between islands would add under 1% of points
    (9% and 7% on two inputs at cap 100). But sieving every line over
    the region's full c0 range would add 37% (cap 10) to 78% (cap 100)
    more points, since the region narrows toward the valley's ends and
    its center bends. The per-line intervals are worth keeping; their
    cost is building the bound table (0.4-1.1 s per input), not
    sizing.
  - Fewer sieved primes (an experimental `lattice_maxp=`, since
    removed; the others entered each line's alpha as their exact
    mean) loses quality as fast as fewer points do. Best/top10/top200, and user time on 6 inputs:
    all 25 primes -0.013/+0.011/+0.054, 48.0 s; below 60
    -0.004/+0.038/+0.109, 36.9 s; below 40 +0.019/+0.098/+0.213,
    29.6 s; below 30 +0.064/+0.153/+0.309; below 20
    +0.292/+0.349/+0.495. Primes from 61 to 97 still separate the
    candidates, mostly in the top 200.
  - Merging primes into one pattern per pass (`LAT_MERGE_LIMIT`, the
    largest product of periods, default 10000) is lossless: the heaps
    are bit-identical to unmerged. The 14 primes from 37 to 97 pair
    up into 7 passes, and primes with a constant pattern on the coset
    need no pass. User time on 6 inputs: unmerged 44.6 s, 2048 38.3 s,
    4096 34.0 s, 10000 32.8 s, 40000 33.7 s (the wheels get large).
    Against 12.4 s for the line sieve.
  - With merged patterns, UNROLL 4 is still the best choice
    (lattice / line sieve, 6 inputs): UNROLL 1 36.1 / 12.7,
    2 35.1 / 12.7, 4 32.6-32.9 / 12.3-12.5, 8 36.5 / 13.5,
    16 32.4 / 12.6. UNROLL 1 makes each merged wheel just the merged
    pattern, 4x smaller, but loses anyway, so wheel size and copying
    aren't the bottleneck. The likely cost is the unaligned loads and
    stores at arbitrary score offsets. (Superseded: on the 24-input
    set, with the lattice sieve's own `LAT_UNROLL` and aligned hints,
    UNROLL 16 at block 4096 is best, and alignment alone is worth only
    about 1%; see "Word size, compiler hints and merging" below.)
  - Families differ in where the good rotations lie (top 10 of each
    sieve by cap ring <=10 / 10-30 / 30-100). Line sieve: rsa110
    33/63/4%, rsa155 18/40/42%, rsa190 52/32/17%. Lattice: 46/52/2%,
    32/52/15%, 62/38/0%. The line sieve doesn't pay for its coverage:
    1200-1500 lines and 2.4e8-1.1e9 points in 1.4-2.8 s, against
    327-13417 lines and 6.3e9-1.2e10 points for the lattice sieve. On
    rsa190 the lattice sieve has only 327-486 very long lines (c1
    periods in the millions, skew about 1e6).
  - Global coset ranking across caps doesn't beat the fixed 7/7/6 mix
    (`latcorpus/globalrank.py`, `globalrank2.py`, choosing 20 of the
    60 corpus cosets per input, scored from the Python sieve runs).
    Best/top10/top200 against the line sieve: mix -0.012/+0.013/+0.057;
    an oracle picking the 20 best cosets after the fact
    -0.042/-0.019/+0.071, so coset choice leaves little headroom.
    - Ranking by `pred_best` plus a per-cap offset (fitted
      leave-one-out) gave +0.048/+0.049/+0.093. Within a cap,
      `pred_best` ranks cosets moderately well (rank correlation +0.57,
      +0.47, +0.29 at caps 10, 30, 100). But the per-cap offset varies
      across inputs by 0.5-0.8 (sd), against a spread of 0.19 among one
      cap's cosets, so the ranking sends whole budgets to the wrong cap.
    - A joint per-input prediction (alpha distribution convolved with
      the size distribution from the region areas) gave
      +0.040/+0.070/+0.111. It assumes a coset's best point is drawn at
      random from its region, so it overrates cap 10 by 0.3-2.4; the
      sieve's per-line ranking by size reaches the small-size points of
      the outer caps.
    - With a floor of 4-6 cosets per cap the ranking only matches the
      mix. Hedging across caps is what works.
  - More lines in the outer ring doesn't help either. An experimental
    per-cap minimum line count for the c1 period limit (since
    reverted) forced the cap-30 and cap-100 cosets onto up to 70x more
    lines (28901 instead of 408 on rsa190_l2012), but only by giving
    up the classes fixed mod p. Best/top10/top200: 8 lines (current)
    -0.013/+0.011/+0.054; 64 +0.038/+0.051/+0.071; 1024
    +0.042/+0.078/+0.094; 4096 +0.082/+0.106/+0.123; 1024 on all caps
    +0.120/+0.153/+0.163. The outer cosets' alpha weakens, and the top
    10 moves further inward (rsa155 30-100 ring 15% -> 5%). The
    fixed-class conditions that cause the few lines are the lattice
    sieve's advantage.
- **Hybrid root sieve** (the default for `lattice_sieve`; the first
  version, described here, used lattice caps 10 and 30 with 10 cosets
  each and `lattice_ring=10`; the current default, caps 3:10:30 and
  ring 3, is below): the lattice sieve over the inner caps, then the
  line sieve over its usual nested bounds, keeping only the rotations
  whose size is beyond `lattice_ring` times the input's. Bounds
  entirely below that are skipped, and both sieves fill the same root
  heap. `lattice_ring=0` gives the lattice sieve alone (caps
  10:30:100, 7/7/6), bit-identical to before.
  - Best/top10/top200 against the line sieve, 20 inputs: hybrid
    -0.018/-0.037/-0.055, the first configuration better on all
    three. Lattice alone -0.013/+0.011/+0.054. An offline merge of
    the earlier runs (`latcorpus/hybrid.py`) predicted
    -0.018/-0.037/-0.056.
  - Per family: rsa110 -0.057/-0.079/-0.107, rsa155
    -0.055/-0.028/-0.028, rsa190 +0.071/+0.027/+0.014. On rsa190 the
    line sieve still finds better rotations within 10x of the input's
    size.
  - End to end with `optimize_final`, best three E values:
    rsa155_l15492 hybrid 2.120/2.134/2.142e-12 against line sieve
    2.103/2.120/2.142e-12; rsa190_l2012 hybrid 8.197/8.270/8.405e-15,
    line sieve 8.124/8.152/8.405e-15, lattice alone
    7.895/7.991/8.084e-15.
  - Time, 6 inputs run one at a time: hybrid 44.4 s, lattice alone
    37.3 s, line sieve 13.5 s. The ring part of the line sieve takes
    about 1.3 s of the line sieve's 1.9 s on rsa110_l107729.
  - A cap below 10. On rsa190 the line sieve's winners lie on single
    c1 lines near the optimum (c1 = 679 at 7x the size on
    rsa190_l2012, c1 = -104 at 2.7x on rsa190_l3018) with moderate
    alpha. Its smallest bounds visit nearly every c1 line there; a
    lattice coset only visits c1 = o1 mod P. On most inputs the cap-3
    region becomes a single coset with few or no conditions, sieved
    whole, so 7/7/6 sieves about 14 cosets. Best/top10/top200 against
    the line sieve, 20 inputs (rsa190 in parentheses):
    - caps 10:30, ring 10: -0.018/-0.037/-0.055 (+0.071/+0.027/+0.014)
    - caps 5:10:30, ring 10: -0.030/-0.047/-0.060 (+0.031/+0.003/-0.005)
    - caps 3:10:30, ring 10: -0.044/-0.043/-0.052 (-0.015/-0.006/+0.003)
    - caps 2:10:30, ring 10: -0.044/-0.037/-0.048
    - **caps 3:10:30, ring 3 (default)**: -0.059/-0.053/-0.069
      (-0.064/-0.037/-0.035). The best is at least the line sieve's
      on all 20 inputs.
    - caps 3:10:30, ring 1 (both sieves in full): -0.059/-0.055/-0.069.
    - more cosets at caps 10 and 30 (7/10/9, 7/13/12): -0.004 to
      -0.010 better for 22-48% more time.
  - Time for the default, 6 inputs one at a time: 36.9 s against
    12.9 s for the line sieve (2.9x).
  - End to end with `optimize_final`, rsa190_l2012 and rsa190_l3018:
    the same best E as the line sieve (8.405e-15, 9.411e-15). The
    hybrid's better log size + alpha on rsa190_l3018 (59.037 against
    59.279) didn't turn into a better final polynomial.
  - Where the hybrid's gain comes from. In its top 10s the lattice
    sieve supplies 65 of 200 hits, and at a given size their alpha
    matches the line sieve's (rsa110: 11.7x, -6.52 against 11.0x,
    -6.55). So the lattice hits are more samples of the same kind,
    mostly within 30x. But more line sieve points don't buy the same
    gain. Line sieve alone, changing the y lattice its table picks
    (temporary switches, since reverted), best/top10/top200 and time
    for 20 inputs in parallel (baseline 48 s):
    - smaller (line length / 10): +0.026/+0.010/-0.009, 63 s
    - smaller (/ 100): +0.078/+0.043/+0.025, 107 s
    - larger (x 10): +0.031/+0.029/+0.031, 42 s
    - larger (x 100): +0.116/+0.079/+0.076, 27 s
    - deeper powers of 2 and 3 (up to 2^6, 3^4) in place of the
      classes mod 11 and 13, at about the same sizes:
      +0.054/+0.057/+0.047
    The line sieve is near its own optimum, and the hybrid (150 s)
    beats all of these. Two different samplers combine: the line
    sieve's broad coverage with best-scoring classes mod small prime
    powers, and the lattice sieve's strong conditions (classes fixed
    mod primes up to 31, lifts to 2^6), chosen by the dynamic
    program (DP) of coset selection (`lat_dp`) at an index
    the line sieve's machinery doesn't reach.
  - The DP's choice of conditions in a line-sieve-like sampler: the
    lattice sieve alone over 8 nested caps (1.5:3:6:10:20:30:60:100)
    with many small cosets, at about the line sieve's points.
    Best/top10/top200 against the line sieve (rsa110 / rsa190 best):
    - 2^21 points per coset, 20 per cap (2.6e8 points, 58 s):
      +0.050/+0.090/+0.124 (-0.051 / +0.229)
    - 2^23, 20 per cap (8.9e8 points, 70 s): +0.035/+0.058/+0.075
      (-0.038 / +0.165)
    - 2^25, 7 per cap (1.2e9 points, 70 s): +0.021/+0.051/+0.086
      (-0.056 / +0.162)
    The DP's per-coset choice wins on rsa110 and loses badly on
    rsa190. The line sieve's own edge looks like its per-line choice:
    its x lattice picks each y line's best x classes from that line's
    scores. On rsa190 the winners sit on particular c1 lines near the
    optimum with moderate alpha, where a per-line choice beats a
    global one. Both sieves choose roots deliberately, at different
    granularities, which is why their union does best.
  - Line selection by potential (the reverse direction: the line
    sieve's per-line adaptivity in the lattice sieve). On a coset
    line, the c0 residues with a root are c0 = C_r - r*c1 for each
    root r, the union of the one-root cosets, so the line sieve's
    per-line x classes add nothing a coset enumeration doesn't. What
    it does add is choosing lines: it keeps its best x lines and
    drops those below 0.4 of the best. In the lattice sieve each
    line's potential is the best score any of its points can reach
    (each pass's maximum plus the constant primes), and
    `lattice_line_frac` keeps the lines of highest potential holding
    that fraction of the coset's points. Best/top10/top200, time for
    20 inputs in parallel:
    - lattice alone (lattice_ring=0): all lines
      -0.013/+0.011/+0.054, 143 s; best 1/2 -0.013/+0.013/+0.059,
      87 s; best 1/4 +0.015/+0.028/+0.079, 60 s.
    - trading coset conditions for line selection at equal work (1/2
      of the lines at 2^30 points, 1/4 at 2^31, 1/8 at 2^32) is
      worse: best +0.010, +0.004, +0.012.
    - hybrid: all lines -0.059/-0.053/-0.069, 150 s; best 1/2 with
      every cap pruned -0.045/-0.049/-0.067, 110 s (it drops
      rsa190_l3018's cap-3 winner); **best 1/2 with the caps inside
      lattice_ring sieved whole (default)** -0.059/-0.052/-0.067,
      115 s, no input worse than the line sieve; best 1/4
      -0.046/-0.046/-0.061, 93 s.
    - The default hybrid, 6 inputs one at a time: 27.1 s against
      12.2 s for the line sieve (2.2x; 36.9 s unpruned).
    Line potential works as a pruning signal at a fixed coset size,
    but not as a substitute for the cosets' conditions.
  - Skipping the inner part of each line too (an experiment, since
    reverted) saves nothing. The inner range covered about 3e-6 of
    the line sieve's line length on rsa110_l107729 (66 of 896 lines
    touch it), because the cap-10 region is tiny next to the line
    sieve's region (2^43 against 2^69 in area). Skipping the bounds
    below the ring already removes nearly all inner work. The rest
    of the line sieve's time is in the outer ring.
- **Sieve inner loop** (`sieve_add_words` in `stage2.h`, shared by the
  line and lattice sieves): a plain C loop, `UNROLL` 4. It replaced
  the line sieve's MMX asm (and its `emms`). Line sieve heaps are
  bit-identical. User seconds, line sieve on 20 inputs and lattice
  sieve on 6:

  | inner loop | UNROLL 1 | UNROLL 4 | UNROLL 8 |
  |---|---|---|---|
  | plain loop | 43.1 / 60.1 | **40.1 / 56.0** | 42.1 / 57.3 |
  | SSE2 intrinsics | 50.8 / 95.1 | 46.6 / 96.0 | 46.8 / 95.5 |

  The old MMX build was 40.1 on the line sieve. In a generic x86-64
  (SSE2-only) build the plain loop still beat the intrinsics on the
  lattice set, 73 s against 98 s. The compiler unrolls the plain
  loop and checks for aliasing once at runtime, while the intrinsic
  loop is held to one load-add-store per iteration. UNROLL 8 was
  slower because an odd prime power's period becomes 8P scores,
  which doubles the per-line copying and the cache footprint.
- **CPU-only known answers** (November 2026, on an i5-5250U:
  Broadwell, 2 cores, 32 KB L1D, 256 KB L2, 3 MB L3, no GPU). A fixed
  set for checking refactors: 3 inputs each for rsa110, 130, 140, 155,
  170, 180, 190 and 200. Each is a stage 1 run on the CPU for 60-300
  CPU-seconds, then size optimization of the first 1000 hits with
  `stage2_norm=1e40`; the 3 best by effective norm with distinct
  leading coefficients are kept. They are fixed inputs, not good
  polynomials (rsa110's best effective norm is 1.2e14, against the
  default bound of 6.5e13), so `-npr` needs `stage2_norm=1e40
  min_evalue=1e-30` to use them at all. Each input gets the
  `lattice_corpus` record, the `RS_DUMP` heaps of the hybrid and the
  line sieve, and both `.p` files. Scripts and results are in
  `../claude-work` (`corpus/make_corpus.sh`, `pick_inputs.sh`,
  `run_answers.sh`, `compare.sh`; `inputs/<rsaN>_l<a5>/<tag>/`).
  - Each run needs its own `-nf` file. Runs sharing `msieve.fb` in
    the working directory read each other's factor base and skip root
    optimization, with "NFS input not found in factor base file" in
    the log.
  - A bare `-np` turns on all of polynomial selection, so stage 1
    options go after `-np1` (`-np1 "poly_deadline=120"`).
  - Moving the coset construction's mpz temporaries into a `coset_t`
    in the root sieve gave bit-identical results on all 24 inputs.
- **Lattice sieve block size** (`LAT_BLOCK`, the scores per block in
  `lat_sieve_segment`; on the i5-5250U, the hybrid heap dumps of the
  24 known-answer inputs run one at a time). Coset lines are long: a
  coset of 2^29 points has 15 to 625 lines, 1e6 to 4e7 points each,
  so a line is hundreds to thousands of blocks. The block loop
  already does what the old root sieve's blocking did: every pass's
  wheel is added to a block before the next block, and each pass's
  place in its wheel carries over.

  | LAT_BLOCK | block | sieve s | per input vs 8192, median (range) | user s |
  |---|---|---|---|---|
  | 2048 | 4 KB | 140.1 | 1.000 (0.96-1.11) | 264.6 |
  | 4096 | 8 KB | **133.3** | **0.945 (0.93-0.98)** | **256.7** |
  | 8192 | 16 KB | 140.8 | 1 | 265.8 |
  | 16384 | 32 KB | 170.2 | 1.212 (1.14-1.24) | 293.6 |
  | 32768 | 64 KB | 174.3 | 1.236 (1.15-1.34) | 301.0 |
  | 65536 | 128 KB | 173.7 | 1.232 (1.17-1.33) | 296.6 |

  - The heaps are bit-identical at every size: the skip test is
    exact, and a smaller block only tightens its size bound.
  - 4096 was fastest on all 24 inputs. The step of about 22% comes
    when the block alone fills the 32 KB L1D, leaving no room for the
    wheel lines streaming through; beyond that L2 serves everything
    at about the same speed.
  - Each block also reads one block's worth from every pass's wheel,
    about 15-20 passes, so it streams far more wheel than block.
    Most wheels are about 1 KB, but a merged pass's wheel holds
    UNROLL periods of up to 10000 scores (about 80 KB), so the
    wheels together likely exceed this machine's L2.
  - The block is now sized at run time from `obj->cache_size1`: a
    quarter of the L1D in 16-bit scores, rounded down to a multiple
    of 1024 and held to [2048, 4096] (`LAT_BLOCK_MIN`,
    `LAT_BLOCK_MAX`), so a 32 KB L1D or larger gets 4096 and only a
    smaller one gets less. (With the 8-bit prefilter on, the
    default since, the block is counted in byte scores: a quarter
    of the L1D in bytes, held to [2048, 8192], so 8192 here, still
    8 KB.) `-DLAT_BLOCK=n` fixes it, and
    the "lattice sieve:" log line ends with the block used. With the
    new defaults the heaps are bit-identical to r1141 on all 24
    inputs, and run interleaved with the compile-time u16h-4096
    build the times match (rsa200: 11.8/11.4/6.2 s against
    11.9/11.4/6.3 s), so a block size read at run time costs
    nothing.
  - The cap at 8 KB stays until there is feedback from more modern
    CPUs than were available here (only the Broadwell i5-5250U was
    measured). A larger L1D might want a larger block (a quarter of
    48 KB would be 6144), but that is a guess. Hybrid CPUs add a
    second question: `get_cache_sizes` reads the L1 of whichever
    core runs `cpuid` (on the i9-12900K, 48 KB on a P-core and 32 KB
    on an E-core), and threads move between both kinds, so a block
    sized for a P-core can overflow an E-core's L1. Raising
    `LAT_BLOCK_MAX` needs timings on such machines of the 24 inputs
    at 8, 12 and 16 KB blocks (`-DLAT_BLOCK=8192`, 12288 and
    16384 with byte scores), preferably with the process pinned to
    each core type in turn.
- **What the compiler makes of the inner loop** (Apple clang 14,
  `-O3 -march=native`, AVX2). The plain loop in `sieve_add_words`
  becomes, inlined, a run-time overlap check of the two arrays, a
  main loop of 128 scores (8 ymm load-add-stores), then epilogues of
  32 and 8 scores and a scalar tail. That `words * UNROLL` is a
  multiple of 4 is used only to cut the scalar tail to 0 or 4
  scores. Nothing is assumed about alignment, and every access is
  `vmovdqu`. In the lattice sieve a call starts at `blk + done*UNROLL`
  and `wheel + woff*UNROLL`, with 64-byte aligned bases, so with
  UNROLL 4 the starts are only 8-byte aligned and 3 of the 8 possible
  offsets put a 32-byte access across a cache line, on both loads and
  stores. Each wheel wrap is a separate call, so a wheel of about 512
  scores pays the setup every 512 scores.
- **Word size, compiler hints and merging** (same machine and set).
  The lattice sieve has its own `lat_add_words` and `LAT_UNROLL`
  (default `UNROLL`), so the line sieve is untouched. With
  `LAT_HINTS` (default on), the pointers are `restrict`, each is
  assumed aligned to one word (`LAT_UNROLL` 16-bit scores, at most 64
  bytes, which the call sites guarantee from 64-byte aligned bases),
  and the count is `words * LAT_UNROLL`. With LAT_UNROLL 16 that
  removes the overlap check and the scalar tail, and the loads and
  stores become `vmovdqa`. A wheel must wrap at both a word and a
  period, and every period is odd, so its length is a multiple of
  16 M at LAT_UNROLL 16: a merged pass's wheel grows from about 80 KB
  to about 320 KB. Sieve seconds over the 24 inputs, and the median
  (range) per input against the current build (UNROLL 4, block 8192);
  all heaps are bit-identical:

  | LAT_UNROLL, hints | block | merge limit | sieve s | vs current |
  |---|---|---|---|---|
  | 4, no | 8192 | 10000 | 140.2 | 1.000 (0.96-1.03) |
  | 4, yes | 8192 | 10000 | 139.3 | 0.987 (0.95-1.03) |
  | 4, yes | 8192 | none | 173.8 | 1.236 (1.13-1.30) |
  | 16, no | 8192 | 10000 | 143.7 | 1.000 (0.98-1.16) |
  | 16, yes | 8192 | 10000 | 147.2 | 1.019 (0.98-1.27) |
  | 16, yes | 8192 | 2048 | 146.2 | 1.036 (0.96-1.12) |
  | 16, yes | 8192 | none | 152.0 | 1.082 (1.00-1.15) |
  | 4, no | 4096 | 10000 | 133.3 | 0.945 (0.93-0.98) |
  | 4, yes | 4096 | 10000 | 132.6 | 0.937 (0.91-1.02) |
  | **16, yes** | **4096** | **10000** | **130.0** | **0.922 (0.90-0.95)** |
  | 16, yes | 4096 | none | 158.9 | 1.127 (1.02-1.18) |

  - By size (sieve seconds of the 3 inputs at UNROLL 4, block 8192,
    and the others as ratios to it; "h" marks the builds with hints):

    | size | UNROLL 4, 8192 | 4h, 8192 | 16h, 8192 | 4, 4096 | 4h, 4096 | 16h, 4096 |
    |---|---|---|---|---|---|---|
    | rsa110 | 12.7 s | 0.992 | 1.008 | 0.945 | 0.945 | 0.929 |
    | rsa130 | 14.7 s | 1.020 | 1.027 | 0.973 | 0.986 | 0.939 |
    | rsa140 | 17.5 s | 0.983 | 1.017 | 0.937 | 0.931 | 0.931 |
    | rsa155 | 16.4 s | 0.976 | 1.037 | 0.939 | 0.927 | 0.909 |
    | rsa170 | 15.4 s | 0.981 | 1.026 | 0.948 | 0.935 | 0.922 |
    | rsa180 | 14.2 s | 0.986 | 1.014 | 0.944 | 0.930 | 0.915 |
    | rsa190 | 22.5 s | 0.987 | 0.996 | 0.947 | 0.942 | 0.911 |
    | rsa200 | 27.4 s | 0.993 | 1.164 | 0.945 | 0.942 | 0.931 |

    The gain at 4096 doesn't depend on size: each size gains 6-9%.
  - Aligned words pay only with the smaller block. At 8192, UNROLL 16
    loses on the large inputs (rsa200_l56700 13.5 s against 10.6 s),
    where the merged wheels are 4x larger; at 4096 it is fastest on
    every input.
  - The hints alone are worth about 1%. At UNROLL 16 and 8192,
    `vmovdqa` was no faster than `vmovdqu`, so cache traffic, not
    line splits, is what costs.
  - Turning merging off loses everywhere, at either word size: the 7
    extra passes cost more than the smaller wheels save. It does tame
    the worst UNROLL 16 input at 8192 (13.5 s to 11.5 s).
  - Best here: LAT_UNROLL 16, hints, block 4096, at 7.8% less sieve
    time and 4.5% less user time. That is now the default:
    `LAT_UNROLL` 16 and a block of 4096 scores (above). The
    wheels take 4x the memory, about 320 KB for each pass's slot
    at `LAT_MERGE_LIMIT` 10000. UNROLL 16 against 4 also needs
    checking on newer CPUs, with the block.
- **8-bit prefilter** (`LAT_BYTES` in `root_lattice_deg5.c`, and in
  `root_sieve_line.c` per line from `LINE_BYTES_MIN` points, first
  `LINE_BYTES`; both on by default now, after the results below;
  November 2026 on the i5-5250U). The sieve adds byte wheels
  instead of 16-bit ones, to find the few groups of points that
  might qualify, and scores only those groups exactly. It is exact:
  the heaps are the same as without it.
  - Quantizing. Per line, each pass's pattern (a prime's
    contribution array, in the line sieve) has its minimum taken
    out and is rounded to the nearest multiple of a step D. D is
    the smallest that makes the passes' ranges sum to at most
    `LAT_Q_SPAN` / `LINE_Q_SPAN` steps (default 255), so on a line
    the byte sums can reach 255 only at the line's best points.
    The byte wheels are added with saturation (clang turns the
    plain C `x < a ? 0xff : x` into `vpaddusb`), so a sum can only
    be too high, which costs a wasted exact score, never a missed
    point.
  - The bound. Rounding to nearest moves each pass by at most
    floor(D/2), so a point with byte sum Q has exact score at most
    MN + D*Q + H, with MN the sum of the minima and H = passes *
    floor(D/2). A group of 16 points is skipped when no Q can reach
    the threshold the 16-bit sieve skips on. In the lattice sieve
    that is Q <= floor((it - MN - H) / D), with `it` the
    interval's threshold from its K-th best, and in the line sieve
    Q < ceil((worst_score - MN - H) / D). A group that passes is
    scored from the 16-bit patterns, a lookup per pass per point,
    and goes through the unchanged ranking.
  - Everything else is as before: the same wheel words and
    offsets, the same block in scores (4096 in the runs below, 4 KB
    of bytes, unless noted), and the 16-bit patterns, which the
    exact scores need, are still built per line.
  - The test needs care to pay. The first version recomputed the
    threshold (a `floor` and an integer division) for every group
    and tested the bytes with a scalar loop. It halved the time of
    the adds (2579 to 1585 samples on rsa190_l15600, built
    `-fno-inline-functions -g` and run under `sample`) but grew the
    scan by more (1322 to 2169), for no gain. The threshold now
    changes only when the K-th best does, and the test is SSE2: in
    the lattice sieve a saturating subtract of the threshold
    compared with zero, and in the line sieve `max_epu8` compared
    with the bytes.
  - The byte add must assume the byte word's alignment: a word of
    `LAT_UNROLL` bytes is 16-byte aligned, not the 32 bytes of a
    16-bit word. With the 16-bit `LAT_ALIGNED` clang emitted 32-byte
    `vmovdqa` on byte wheels and faulted, hence `LAT_ALIGNED_TO`.
  - First results (heaps bit-identical to r1141): rsa110_l36
    sieve 4.5 s against 4.5 s with 0.65% of groups passing (before
    the threshold caching), and rsa190_l15600 6.8 s to 4.0 s with
    0.08% passing.
  - The line sieve uses the same scheme on its 25 primes below 100,
    one pass each, with no merging. The byte arrays
    (`sieve_prime_t.contrib8`) and block (`root_sieve_t.sieve_block8`)
    are allocated in every build, so the structs don't depend on
    `LINE_BYTES`. Its threshold is the line heap's 25th best
    score over the whole line, with no size model.
  - Lattice sieve on the 24 inputs (hybrid heap dumps, one at a
    time; b0 is the current default, LAT_UNROLL 16 and block 4096).
    All heaps are bit-identical to r1141:

    | variant | sieve s | vs b0, median (range) | user s | groups passing, median (range) |
    |---|---|---|---|---|
    | b0, 16-bit | 143.2 | 1 | 271.1 | |
    | 8-bit, span 255 | 84.2 | 0.600 (0.43-0.78) | 208.6 | 0.16% (0.07-0.74) |
    | 8-bit, block 8192 | **80.9** | **0.566 (0.41-0.78)** | **205.4** | 0.16% (0.07-0.74) |
    | 8-bit, span 128 | 108.2 | 0.737 (0.58-1.17) | 237.8 | 0.67% (0.29-2.70) |
    | 8-bit, span 512 | 136.8 | 0.953 (0.78-1.20) | 261.2 | 2.01% (1.54-3.22) |

    - b0 took 143.2 s here against 130.0 s for the same build in
      the word-size sweep: the machine was running slower by then
      (see the rsa200 rerun above). Ratios within one sweep are
      the measure.
    - The lattice sieve takes about 40% less time, and the whole
      hybrid dump 24% less user time.
    - A span of 255 is right. At 128 the steps are twice as coarse,
      so the slack H doubles and four times as many groups pass.
      At 512 the best points of a line saturate, the threshold
      sits above 255, and every saturated group passes.
    - With bytes, a block of 8192 scores is again 8 KB and slightly
      faster than 4096 (4 KB), which agrees with the 16-bit sweep's
      best block in bytes.
  - Line sieve on the 24 inputs (line heap dumps, user seconds of
    each whole run; all line heaps bit-identical to r1141). The
    sieve now goes through a list of passes, with `LINE_BLOCK`,
    `LINE_MERGE_LIMIT` (merging as in the lattice sieve, on each
    prime's true period) and `LINE_SKIP_CONST` (constant arrays
    get no pass and enter as `line_bias`) all defaulting to the
    old behaviour:

    | variant | user s | vs default, median (range) |
    |---|---|---|
    | default (block 8192, no merging) | 93.3 | 1 |
    | 8-bit | 97.3 | 1.051 (0.96-1.11) |
    | block 4096 | 93.9 | 1.010 (0.96-1.03) |
    | merge 10000, skip constants | 89.8 | 0.971 (0.87-1.03) |
    | merge, block 4096 | 89.3 | 0.963 (0.87-1.03) |
    | merge, block 4096, 8-bit | **88.8** | **0.961 (0.79-1.09)** |

    And the hybrid with both prefilters against the lattice one
    alone: 220.5 s against 208.6 s of user time, the line part
    being the plain 8-bit variant above.
  - The line sieve isn't bound by its sieving. Profiled on
    rsa190_l15600 (`sample`, `-fno-inline-functions -g`), the adds
    and scan are about 470 of 2500 samples. The rest is per line:
    `size_min` on each line's 25 heap entries (626), the lattice
    arithmetic `mp_divrem` and `mp_modmul` (590), `cvp_radial_weight`
    and `size_model_range` (430). The lines are short, about 3e5
    points. With merging, block 4096 and bytes, the adds and scan
    drop from about 450 to 115 samples, but the new per-line work
    costs about as much: `line_quant` 174 (a scalar integer
    division per wheel entry), `line_exact_scores` 102 (each
    line's heap starts empty, so its first groups all pass),
    `line_passes_init` 94 (building merged wheels of up to 40000
    scores) and `line_period` 70.
  - Cheaper per-line work made the 8-bit prefilter pay:
    - Periods. `prepare_sieve_*` records a period of each array as
      it fills it (the largest step it used, or 1 if it added
      nothing). That bound alone lost the merging gain, because the
      true period is often shorter. On rsa155_l1080 the array of 5
      was constant on 1200 lines with 125 recorded, and those of 3
      on 300-600 lines with 81 or 243 recorded. The roots left on a
      lattice can cover every class evenly. So `line_period` still
      searches for the smallest period, but only checks the entries
      below the recorded one, which is 27x fewer compares for the
      primes from 37 up.
    - Quantizing multiplies by 1/D in double instead of dividing.
      A value can then come out one step off at a rounding tie, so
      H has one more per pass.
  - Line lengths (temporary logging; per size, the 3 inputs'
    lines): medians 2.4e5-6.1e5 points, the 90th percentiles
    7.4e5-1.8e6, the longest 1.9e6. They don't grow with the size:
    `find_lattice_size_x` builds the x lattice out of prime powers
    until the line is near 1e5 points (between 1e5 and the next
    factor), so larger jobs get larger lattices, not longer lines.
    So a threshold on the line length (`LINE_MERGE_MIN`,
    `LINE_BYTES_MIN`) doesn't separate large jobs from small here.
  - Run interleaved per input against the old default (l0 94.8 s),
    all line heaps bit-identical: merging and skipping constants
    with the bound-limited period search 0.967 (median); with
    bytes on lines of 2^19 or more points 0.934; with bytes on every
    line **0.905 (0.75-1.04), 85.1 s**. Bytes on every line are now
    the default (`LINE_BYTES_MIN` 0), as are merging and skipping
    constants. `LINE_BLOCK` stays at 8192.
  - Sieving is still under a fifth of a line sieve run. The bigger
    costs are `size_min` on each line's heap entries and the
    lattice setup.
- **The hybrid after the prefilters** (November 2026, the 24 inputs,
  one at a time; `../claude-work/corpus/quality.py`, best/top10/top200
  of log size + alpha against r1141's line sieve heaps, lower is
  better). With both prefilters and merging on by default, the
  hybrid takes 195.7 s of user time against 293.9 s at r1141, with
  the same heaps (-0.087/-0.135/-0.148), and the line sieve 84.8 s
  against 102.8 s. So the hybrid is now 2.3x the line sieve, from
  2.9x. The trades that cost too much time before, priced again:

  | options | best | top10 | top200 | user s |
  |---|---|---|---|---|
  | default (caps 3:10:30, 7/7/6, ring 3, best half of the lines) | -0.087 | -0.135 | -0.148 | 195.7 |
  | `lattice_line_frac=1` (all lines) | -0.095 | -0.138 | -0.153 | 255.7 |
  | `lattice_mix=7:10:9` | -0.087 | -0.137 | -0.154 | 232.5 |
  | `lattice_mix=7:13:12` | -0.089 | -0.139 | -0.159 | 255.6 |
  | `lattice_points=30` | -0.077 | -0.132 | -0.158 | 264.6 |
  | caps 3:10:30:100, 7/7/6/6, `lattice_ring=10` | -0.082 | -0.085 | -0.090 | 255.6 |
  | the same, `lattice_ring=30` | -0.068 | -0.058 | -0.040 | 263.2 |

  - More lattice work in the region it already covers gains at most
    0.01 for 19-35% more time. All lines gives the best best
    (-0.008), more cosets the best top 200 (-0.011). None is worth
    making the default; the prefilter's gain is better taken as
    time.
  - Handing the line sieve's region to the lattice sieve loses,
    although the lattice sieve is now much cheaper per point. With
    caps out to 100 and the line sieve only beyond 10x, the top 10
    is 0.050 worse and rsa155_l1080's best 0.096 worse than the line
    sieve's; beyond 30x, the top 200 is 0.108 worse. The line
    sieve's per-line choice near the optimum (the rsa190 finding
    above) is what the lattice sieve can't replace, so the ring
    stays at 3.
- **Sharing the pass merges between the sieves.** The grouping into
  passes depends only on the primes' periods, by the same greedy
  rule in both sieves, so it could be a ranked list built once from
  each prime's full period (its largest power below 1000) and
  filtered per run. A run's period is a divisor of the full one, so
  a group from the list always still fits. But the list would only
  hold the merges possible at full periods. Counted per coset
  (lattice) and per line (line sieve), with temporary logging over
  the 24 inputs:
  - Lattice sieve: 14.3-15.8 passes per coset, 9.2-10.7 of them
    merged, of which 2.8-4.5 fit only because a member's period is
    shorter than its full one (93-100% of cosets have one or more).
    No coset had a constant prime.
  - Line sieve: 11.4-12.2 passes per line, after 2.5-3.8 constant
    primes, 9.7-10.3 merged, of which 3.7-4.5 need a shorter period
    (99-100% of lines).
  - So a list from full periods misses about 40% of the merges and
    would add about 4 passes to every coset and line. The grouping
    itself costs next to nothing, a sort of at most 25 periods. What
    costs is building the merged wheels, which is per line in both
    sieves because the patterns are. So the grouping stays per run;
    what can be shared is the code, one grouping function used by
    both sieves.
  - That function is `group_sieve_passes` in root_sieve.c. It takes
    the periods of the primes to merge (all of them above 1), a
    limit and the most members per group, and returns the groups:
    their members, sizes and products. The sort is stable, so the
    groups are the ones the two loops made before. Each sieve
    still decides what it passes in: the lattice sieve passes every
    nonconstant prime, and the line sieve only those with periods
    up to half the limit, since a larger period can't merge. Each
    still builds its own wheels. The heaps are identical on all 24
    inputs, hybrid to def2 and line to def3 (the defaults that came
    before it).

- **A smaller x lattice for longer degree 5 lines.** The line
  sieve's run time is mostly per-line overhead (size_min and the
  lattice arithmetic; sieving is under 20%), so longer lines from
  a smaller x lattice L should cost less than their length.
  find_lattice_size_x picks L for about 1e5 points per line; a
  temporary XLINE_PTS override (now removed) swept that target
  over the 24 inputs. Quality is against r1141's line sieve heaps,
  lower is better:

  | target | sieve | best | top10 | top200 | user s |
  |---|---|---|---|---|---|
  | 1e5 (default) | line | 0 | 0 | 0 | 84.7 |
  | 3e5 | line | -0.007 | +0.009 | +0.010 | 92.8 |
  | 1e6 | line | -0.021 | -0.015 | -0.011 | 131.1 |
  | 1e5 (default) | hybrid | -0.087 | -0.135 | -0.148 | 198.0 |
  | 3e5 | hybrid | -0.090 | -0.138 | -0.150 | 207.6 |
  | 1e6 | hybrid | -0.093 | -0.144 | -0.155 | 244.3 |

  - At 1e6 the median L drops by about 3x at rsa110 to 15x at
    rsa200 (180562 -> 12288), and the median line grows from 3-7e5
    points to 2-7e6. The time grows 1.5x for the line sieve and
    1.2x for the hybrid, for 7-10x the points, which confirms the
    overhead.
  - The gain is concentrated at the large sizes. Hybrid at 1e6,
    rsa170-200: -0.011 best, -0.016 top10, -0.010 top200, for 26%
    more time. rsa110 is worse (+0.014 top10); rsa130-155 are
    mixed.
  - Single inputs swing by up to 0.3 either way (rsa140_l240 at 3e5:
    +0.318 top10), because a different L picks different x-lines
    among the at most 300 sieved. So with 3 inputs per size the
    per-size means are only indicative.
  - Per unit of time, this is about as good as the other ways
    tried to spend the hybrid's time (more cosets: -0.006 top200
    for 19%), and no better. A fixed 1e6 is not worth it; a
    size-dependent target, below, puts the cost only where the gain
    is.
  - Size-dependent target: find_lattice_size_x takes the points per
    line as a parameter. The degree 5 line sieve passes
    XLINE_BIG_POINTS (1e6) from XLINE_BIG_DIGITS (165) digits up and
    XLINE_POINTS (1e5) below; degree 4 keeps 1e5. Over the 24 inputs
    its heaps are byte-identical to the 1e5 runs below 165 digits
    and to the 1e6 runs from rsa170 up, in both modes:

    | sizes | sieve | target | best | top10 | top200 | user s |
    |---|---|---|---|---|---|---|
    | rsa110-155 | line | 1e5 | 0 | 0 | 0 | 38.8 |
    | rsa170-200 | line | 1e5 | 0 | 0 | 0 | 47.5 |
    | rsa170-200 | line | 1e6 | -0.041 | -0.032 | -0.022 | 72.4 |
    | rsa110-155 | hybrid | 1e5 | -0.063 | -0.141 | -0.174 | 97.9 |
    | rsa170-200 | hybrid | 1e5 | -0.112 | -0.128 | -0.122 | 102.3 |
    | rsa170-200 | hybrid | 1e6 | -0.123 | -0.145 | -0.133 | 128.2 |

    Over all 24 inputs: line sieve -0.020 / -0.016 / -0.011 for
    111.2 s against 84.7 s; hybrid -0.093 / -0.143 / -0.153 for
    226.1 s against 198.0 s, still well under r1141's 293.9 s. At
    the large sizes the hybrid gains 0.011-0.017 for 25% more time,
    and the line sieve 0.022-0.041 for 52%. That is 12 inputs, and
    single inputs swing by up to 0.1 (rsa190_l118560 is +0.024 best
    with 1e6), so the gain is suggestive, not settled. It is the
    current default pending a larger corpus at rsa170 and up; to
    undo it, set XLINE_BIG_DIGITS above any input size.
  - Profile with the longer lines. Whole line sieve runs of
    rsa190_l15600 (`sample`, `-fno-inline-functions -g`), at 1e5
    and 1e6 points per line, each heap identical to its sweep run:

    | samples | 1e5 | 1e6 |
    |---|---|---|
    | sieve: adds (`line_add_bytes`, `sieve_one_block8`, bzero) | 123 (3%) | 2011 (32%) |
    | sieve: scan (the SSE2 test in `root_sieve_line`) | 40 (1%) | 518 (8%) |
    | sieve: exact rescoring (`line_exact_scores`) | 119 (3%) | 219 (3%) |
    | per line: passes, periods, quantization | 199 (5%) | 217 (3%) |
    | per line: contrib arrays (`fill_contrib_array*`) | 178 (5%) | 189 (3%) |
    | per line: lattice arithmetic (`mp_*`) | 959 (25%) | 921 (15%) |
    | per line: size optimization, size model (`size_*`, `cvp_radial_weight`) | 2032 (52%) | 1988 (32%) |
    | heap: alpha | 144 (4%) | 111 (2%) |
    | total | 3883 (6 s) | 6270 (9 s) |

    The per-line work is unchanged, since about 300 lines are
    sieved either way, and the sieving grows with the points, from
    7% of the run to 43%. So 10x the points costs 1.6x the time,
    and at large sizes the adds are now worth tuning; the block and
    merge settings were chosen on 3e5-point lines where they were
    3% of the time.
  - Retuning for the longer lines found nothing. Line sieve runs of
    the 12 inputs from rsa170 up, interleaved by input, every heap
    identical to the default's; user seconds against the default's
    72.7 (median ratio per input):

    | variant | user s | ratio |
    |---|---|---|
    | LINE_BLOCK8 4096 | 77.0 | 1.020 |
    | LINE_BLOCK8 16384 | 76.5 | 1.023 |
    | LINE_BLOCK8 32768 | 84.0 | 1.145 |
    | LINE_MERGE_LIMIT 30000 | 73.0 | 1.005 |
    | LINE_MERGE_LIMIT 100000 | 75.4 | 1.037 |
    | LINE_PASS_MAX 6 | 72.7 | 1.001 |
    | LINE_MERGE_LIMIT 100000, LINE_PASS_MAX 6 | 75.3 | 1.037 |

    The 8 KB byte block, the 10000 limit and 4 primes per pass stay.
    LINE_BLOCK8 (the byte block, up to LINE_BLOCK8_MAX = 64 KB, the
    last block not scanned past the line) and LINE_PASS_MAX stay as
    knobs.

- **Against r1124, the trunk before this branch.** An overall gauge
  of the degree 5 root sieve work, on the heaps handed to
  optimize_final. r1124 has no RS_DUMP, so a temporary dump in a
  checkout of it (not in any tree) writes each of its 200 heap
  entries as the rotated polynomial, and a small harness linked
  with this branch's library scores them as RS_DUMP does: log of
  size_min plus alpha to ROOT_RESCORE_BOUND (500). The harness
  reproduces this branch's own dump values exactly, so both sides
  are scored alike. Change from r1124, lower is better, user
  seconds without optimize_final:

  | rsa170-200 (12 inputs) | best | top10 | top200 | user s |
  |---|---|---|---|---|
  | r1124 | 0 | 0 | 0 | 58.8 |
  | r1141 line sieve | -0.024 | -0.035 | -0.214 | 58.3 |
  | line sieve now | -0.065 | -0.067 | -0.236 | 72.4 |
  | hybrid now | -0.147 | -0.179 | -0.346 | 128.2 |

  | hybrid now, by size | best | top10 | top200 | user s (r1124) |
  |---|---|---|---|---|
  | rsa170 | -0.328 | -0.383 | -0.486 | 24.6 (11.4) |
  | rsa180 | -0.094 | -0.092 | -0.343 | 28.1 (10.9) |
  | rsa190 | -0.078 | -0.084 | -0.285 | 34.1 (13.7) |
  | rsa200 | -0.088 | -0.158 | -0.272 | 41.5 (22.8) |

  - Most of the top-200 gain was in place by r1141: the 2000-entry
    heap ranked by exact alpha, where r1124 keeps 200 by its
    approximate score. r1141 gained little in best and top10.
  - The longer lines at large sizes (XLINE_BIG_POINTS) about double
    the line sieve's best and top10 gains, at 1.23x r1124's time.
  - The hybrid adds the most. It is ahead of r1124 at every size
    and on every measure (rsa130 ties on best), over all 24 inputs
    -0.106 / -0.171 / -0.374. It takes 2.2x r1124's time at the
    large sizes (2.3x over all 24, 226.1 s against 98.6 s), still
    less than r1141's hybrid (293.9 s).
  - Caveats: three inputs per size, and rsa170's gain is mostly one
    input; the line sieve now is 0.004 worse than r1124 on top10 at
    rsa190. This is the heap, not the final Murphy E; both versions
    run optimize_final on it afterwards, which was not compared.

- **The switches that won are now permanent.** Switches whose
  alternative lost everywhere it was measured were removed, along
  with the losing code (about 340 lines). The entries above still
  name them as they were when measured:
  - `LAT_BYTES`: the lattice sieve always uses the 8-bit
    prefilter. The 16-bit block sieve (`lat_add_words`,
    `lat_sieve_block`, the 16-bit block and the `LAT_SCAN` skip
    test) is gone; `LAT_BLOCK_MAX` is 8192.
  - `LAT_HINTS`: the restrict and alignment hints are always on,
    for each compiler that has them.
  - `LAT_Q_SPAN` and `LINE_Q_SPAN` are fixed at 255, the byte range;
    `LAT_SCAN8` is fixed at 16, which the SSE2 test needs.
  - `LINE_BYTES_MIN`: the line sieve always uses its 8-bit
    prefilter. The plain 16-bit sieve (`sieve_one_block`, and
    `sieve_add_words` in stage2.h) is gone, and with it
    `LINE_BLOCK`. A line is a whole number of `DEFAULT_BLOCK_SIZE`
    points, sieved in blocks of `LINE_BLOCK8` bytes.
  - `LINE_SKIP_CONST`: constant primes always get no pass.
  - `LINE_MERGE_MIN`: every line gets merged passes.
  - Still knobs, as tuning values with no alternative code path:
    `LAT_UNROLL`, `LAT_BLOCK`, `LAT_MERGE_LIMIT`, `LAT_HEAP_SIZE`,
    `LINE_MERGE_LIMIT` (0 still disables merging), `LINE_PASS_MAX`,
    `LINE_BLOCK8`, `XLINE_BIG_DIGITS` and `XLINE_BIG_POINTS`
    (pending a larger corpus), `ROOT_NORM_CAP`, `ROOT_HEAP_WIDEN`
    and `ROOT_RESCORE_BOUND`.
  - The heaps are byte-identical to the runs before the change on
    all 24 inputs, in both line and hybrid modes.
  - The JSON corpus output (`-npr "lattice_corpus ..."`:
    `lattice_corpus_run`, its record writers and string helpers,
    the `.lat` file and its callback in poly_skew.c) is only built
    with `ROOT_LATTICE_DEBUG` defined, e.g. `make all
    OPT_FLAGS="... -DROOT_LATTICE_DEBUG"`. Without it,
    `lattice_corpus` stops with an error rather than falling
    through to the lattice sieve. The `lattice_callback` field
    stays in `poly_rootopt_t`, NULL. A debug build writes the same
    record as before (rsa110_l36, all but the timing fields), and
    the default build's heaps are unchanged.

- **One sieve core for both sieves.** From the per-prime patterns
  down, the line and lattice sieves did the same thing with their
  own copies: constant primes to a bias, merged passes, byte
  quantization, wheels, saturating block adds, the SSE2 skip test
  and exact rescoring. That is now the pass sieve, declared in
  stage2.h and implemented in root_sieve_line.c (no new source
  file for the Makefile and project lists): `pass_sieve_add`,
  `pass_sieve_add_sum`, `pass_sieve_quant`, `pass_sieve_start`,
  `pass_sieve_block`, `pass_sieve_exact`, `pass_sieve_qmin` and
  `pass_group_any`. Each sieve keeps what is its own: where the
  per-prime patterns come from (`fill_contrib_array*` and
  `line_period` for the line sieve; the coset's roots, with
  periods and grouping once per coset, for the lattice sieve),
  and what a qualifying point becomes (the 25-entry line heap
  ranked by score; the size-interpolated top K of each interval).
  Both thresholds only rise along a line, which is what the
  shared test assumes. The engine lives in `root_sieve_t`, shared
  by the two sieves, which never run at once: its buffers are
  allocated on first use per worker thread, grow as needed and
  are freed with the root sieve. 3757 + 797 + 693 + 703 lines
  became 3476 + 825 + 687 + 787.
  - Unifying the details changed no heap: the line sieve now uses
    the lattice sieve's integer rounding (H = passes * floor(D/2),
    one less per pass than the float version needed), and the
    lattice sieve's "any byte > qt" test is "any byte >= qt + 1".
  - The first version was slower: line sieve 117-126 s against
    110, hybrid 225-233 against 224. Two causes were in the shared
    code: a 64-bit `%` per pass in each exact rescoring (the old
    code used 32 bits), and an integer division per pattern entry
    in quantization (now a multiply by a 40-bit fixed-point
    reciprocal, exact for these ranges). The third was the wheel
    layout. A wheel of whole words and whole periods is 16M bytes
    for 16-byte words and an odd period M, up to 160 KB a pass,
    several of them past the 256 KB L2 and rebuilt every line; 4-
    and 8-byte words were no faster.
  - Overhang wheels fixed it: one period of the byte pattern plus
    a block's worth of overhang, at most about 18 KB, built once
    per line in `pass_sieve_quant`. Each block adds a wheel in one
    run from the pass's place in [0, M), with unaligned loads. A
    lattice interval only sets the places (`pass_sieve_start`);
    it no longer rebuilds wheels. PASS_UNROLL 32 (the add length
    rounding and the block alignment hint); 8 and 16 were no
    faster. Interleaved over the 24 inputs, all heaps identical:

    | build | line s | rsa170-200 | hybrid s | rsa170-200 |
    |---|---|---|---|---|
    | before the shared core | 109.0 | 71.6 | 223.2 | 129.1 |
    | shared core, whole-word wheels (16 bytes) | 117.1 | 78.2 | 224.8 | 133.0 |
    | shared core, overhang wheels | 106.2 | 69.2 | 202.8 | 117.2 |

  - Gone with the old wheels: `LAT_UNROLL`, `LAT_BLOCK`,
    `LINE_BLOCK8`, `LINE_PASS_MAX` and `LAT_SLOT_MAX`. Their
    places are `PASS_UNROLL`, `PASS_BLOCK` and `PASS_MEMBERS_MAX`
    (4); `LAT_MERGE_LIMIT` and `LINE_MERGE_LIMIT` stay per sieve.
  - The overhang means every pass covers the whole block, so the
    block no longer needs clearing: the first pass can be copied
    in, or the first two summed straight into it (one store and
    no read of the block). Interleaved, all heaps identical:

    | block fill | line s | rsa170-200 | hybrid s | rsa170-200 |
    |---|---|---|---|---|
    | memset, then add every pass | 107.4 | 70.1 | 208.8 | 121.9 |
    | copy the first pass | 104.4 | 67.2 | 207.7 | 121.3 |
    | sum the first two passes into it | 104.0 | 67.0 | 205.5 | 119.7 |

    The two-pass sum is kept (about 3% for the line sieve, 1.5%
    for the hybrid).
  - The line sieve now runs a whole number of blocks (its length
    rounded up to a multiple of the block size rather than of
    DEFAULT_BLOCK_SIZE; past the size bound it costs nothing), and
    every pass moves on by a precomputed `block_size % M` with
    `mp_modadd_1` instead of `(r + len) % M`. In the lattice sieve
    only an interval's last block is short, and the next
    `pass_sieve_start` resets the places. No measurable time change
    (line 104.8 s against 103.9, hybrid 198.3 against 198.3, all
    heaps identical; the block size here is 8192, so the line
    lengths are unchanged). Always filling a whole block, to drop
    the length rounding, was no faster (104.4, 199.2) and is not
    kept.

- **The shared sieve core at degree 6** (November 2026, on an
  i9-12900K under WSL2: 48 KB L1D and 1.25 MB L2 per P-core; the
  13 RSA-768 inputs of `../polysize-work/rootsize/in`, line sieve
  heap dumps run one at a time, interleaved by input; scripts in
  `../polysize-work/deg6core`). The degree 6 x lines
  (`sieve_x_run_deg6`) already go through `root_sieve_line`, so
  r1142-r1144 apply to them unchanged; the 24-input corpus above
  is all degree 5.
  - r1141 against r1144: 148.8 s against 87.5 s of user time, a
    median of 0.577 per input, with the heaps identical on all 13.
    That is far more than degree 5's line sieve gained, because
    degree 6 lines are long: find_lattice_primes sizes the x
    lattice for about 1e6 points per line (lines under 1e4 are
    skipped), and on rsa768_cado_h226 the 4373 lines sieved
    averaged about 4.5e6 points.
  - Profile of r1144 on rsa768_cado_h226 (gprof, `-pg
    -fno-inline-functions`, heap unchanged): `pass_sieve_block`
    (the adds) 47%, `root_sieve_line` (scan and exact rescoring)
    12%, the size work (`size_norm2`, `cvp_radial_weight`,
    `size_powers`, `size_weight`, `size_point`, `size_translate`,
    `size_layer`) about 32%, the lattice arithmetic 3%. So degree 6
    is where the adds matter most, unlike degree 5's 1e5-point
    lines; the upper levels (choosing the y and z lines) don't show.
  - `LINE_MERGE_LIMIT` 30000: median 0.994; 100000: 1.050; heaps
    identical. The 10000 default stays.
  - Unlike degree 5, the block size changes degree 6 heaps a
    little. Against the 8192 default, 4096 swaps 18 entries over
    the 13 inputs, 16384 swaps 22 and 32768 swaps 86: 1-6 per input
    out of 2000, all 0.5-1.7 nats behind the best, with best, top10
    and top200 within 1e-4. The likely cause (not checked point by
    point) is the whole-block line length: a larger block runs a
    line further past its size bound, which changes which points
    reach the 25-entry line heap. So bit-identical heaps across
    block sizes are not a degree 6 refactoring check; compare at
    one block size.
  - Block size on this machine (`-DPASS_BLOCK`; `sweep2.sh`,
    `blocks.py`): degree 6 and the 20-input degree 5 corpus of
    `../polysize-work/latcorpus` (rsa110/155/190), line and hybrid.
    Median user time per input against 8192:

    | block | deg 6 line | deg 5 line | deg 5 hybrid |
    |---|---|---|---|
    | 4096 | 1.000 | 0.965 | 0.982 |
    | 8192 | 1 | 1 | 1 |
    | 12288 | 0.988 | 0.966 | 0.972 |
    | 16384 | 0.995 | 0.966 | 0.972 |
    | 24576 | 1.004 | 0.968 | 0.980 |
    | 32768 | 1.034 | 0.974 | 1.000 |
    | 49152 | 1.043 | 0.986 | 1.009 |
    | 65536 | 1.040 | 0.994 | 1.019 |

    - The 8192 runs went first for every input, and at degree 5
      every other block, 4096 included, comes out 2-3% faster,
      so that is most likely the position, not the block. Degree
      6 is flat up to 24576 and slower from 32768. The larger
      L1D and L2 buy nothing measurable, so the 8 KB cap stays.
    - Since r1144 the block also changes degree 5 heaps (the line
      length is now a whole number of blocks): 18-20 of 20 inputs
      differ at any other block, with best, top10 and top200
      within 7e-4.
    - Runs are unpinned: WSL2 shows a synthetic 12x2 topology, not
      the 8 P-cores and 8 E-cores, so the per-core-type timings
      asked for above can't be taken here.

- **Unrolled size forms** (November 2026, same machine and
  inputs; `../polysize-work/deg6core`). Every size routine of the
  root sieve (`size_norm2`, `size_point`, `size_derivs` in
  root_sieve_util.c) looped over the (d+1)^2/2 nonzero weights,
  fetching each through `size_weight` and `cvp_radial_weight` in
  optimize_cvp.c, a call per term that could not be inlined. They
  now evaluate x'Wy forms (one for `size_norm2`, six for
  `size_point`, three to eight for `size_derivs`) unrolled per
  degree with the weights folded in as constants, as
  `ifs_radial` does; other degrees keep the loop over the
  rectangular weights.
  - First version, the form in optimize_cvp.c
    (`cvp_radial_form`), called once per form. Against r1144,
    interleaved by input (r1144 first each time), user seconds
    and median ratio per input:

    | set | r1144 | unrolled | median |
    |---|---|---|---|
    | deg 6 line, 13 inputs | 87.6 | 67.5 | 0.760 |
    | deg 5 line, 20 inputs | 47.2 | 31.5 | 0.620 |
    | deg 5 hybrid, 20 inputs | 99.9 | 81.2 | 0.812 |

    The heaps are identical as dumped (6 decimals) on all 53
    runs, although grouping terms under a common constant changes
    the rounding. That is far more than the 10% the gprof self
    times suggested (`cvp_radial_weight` 7%, `size_weight` 3%);
    the calls also kept the compiler from optimizing the loops
    around them.
  - Second version, the form as a static INLINE `size_form` in
    root_sieve_util.c (optimize_cvp.c only uses the weight
    tables, for its Cholesky factor), so the forms of one call
    can share loads and products. Three-way, the order rotated
    per input (`three.sh`), user seconds and median ratio to
    r1144:

    | set | r1144 | cross-file | static |
    |---|---|---|---|
    | deg 6 line | 88.5 | 68.1 (0.777) | 67.1 (0.752) |
    | deg 5 line | 47.5 | 31.9 (0.612) | 32.2 (0.612) |
    | deg 5 hybrid | 100.2 | 81.9 (0.816) | 82.2 (0.824) |

    All heaps are identical to r1144's. Inlining gains nothing
    measurable over one call per form; the gain is all in the
    unrolling. The static version is kept because the form now
    sits next to its only callers.
  - Next, if the size code still dominates a profile: the u
    derivatives come from `cu = k*c` and `cuu = k^2*c`, so
    `form(c, cu)` and `form(cu, cu) + form(c, cuu)` are `form(c,
    c)` with the weights W_ij (k_i + k_j) / 2 and W_ij (k_i +
    k_j)^2 / 2, and the same for t through `ct`. Folding those into
    per-degree constants would replace the eight forms of
    `size_derivs` with three or four sums.

- **Degree 6 lattice sieve: choosing the conditions**
  (`../polysize-work/latsieve/d6select.py`, the degree 6 analogue
  of `d5select.py`; 13 RSA-768 inputs of `rootsize/in`, December
  2026). Rotations are (c0 + c1*x + c2*x^2) * g.
  - Region. At fixed skew and translation the squared size is a
    quadratic in c, so the extent of the region along one
    coordinate (others fixed or minimized out) is closed form, and
    the region's extent is its envelope over (skew, translation):
    a grid and Nelder-Mead on a closed form, with no nested
    bisection. Checked against the true size (minimized over skew
    and translation) at caps 10, 30 and 100: the size at every c0
    interval end is the cap to 3 decimals. It fills the gap
    between islands, which degree 5 showed to be rare.
  - The c2 extent is small at small caps: 1-8 planes at cap 3,
    2-94 at cap 10, 12-2593 at cap 30, 76-9429 at cap 100. Region
    volumes at cap 30 run from 2^64 to 2^97.
  - Conditions mod p: one root mod p^k (index p^k); two roots mod
    p, which fix (c0, c1) mod p as functions of c2 (index p^2, c1
    period p); three roots, which fix the class of c mod p (index
    p^3, c2 period p). The classes with three roots chosen for the
    most roots have 3-6 (at 13, a class with 5 roots gains 0.62
    over random, against 0.18 for two roots).
  - A 3D coset's score distribution must be the one on the planes
    it visits. Averaged over all residues of c2 it is badly biased
    when a coset visits one or two planes, which is the usual case
    (the DP pushes the c2 period up to about the number of
    planes). At cap 3 the 3D set predicted -6.00, but -5.48 over
    its one plane, worse than single roots.
  - Per plane is the better formulation: on the plane c2 = z, f +
    z*x^2*g with the two rotations of degree 5, so the bound
    table, the conditions (the class of (c0, c1) mod p being the
    3D class with c2 = z mod p) and the cosets are degree 5's.
    Predicted best alpha of a 2^29-point coset (primes below 100,
    lower is better), mean over the 13 inputs:

    | cap | best plane | median plane | single roots, median | multi - single, median per plane |
    |---|---|---|---|---|
    | 3 | -6.23 | -5.85 | -5.39 | -0.48 |
    | 10 | -7.09 | -6.46 | -5.65 | -0.81 |
    | 30 | -7.46 | -6.84 | -5.86 | -0.98 |
    | 100 | -8.08 | -7.32 | -5.91 | -1.28 |

  - The score tables are m^3 per prime (O(m^4) to build; 13^2
    is the largest at 8e8 steps). In Python that is seconds; per
    plane in C they are m^2, as at degree 5.

- **Where the degree 6 line sieve's winners lie**
  (`../polysize-work/deg6core/winners.py`; RS_DUMP heaps of the 13
  RSA-768 inputs and of 25 rsa240 hits). The dump's log size is
  exactly log of the radial size. No entry of any heap is within
  10x of the input's size; the top 10 are 13% (rsa240 9%) at
  10-30x, 51% (23%) at 30-60x and 36% (68%) beyond 60x, and 12 of
  the 25 rsa240 heaps have their whole top 200 at 60-100x. This is
  where the line sieve looks, not where the good rotations are:
  the lattice sieve below finds better log size + alpha within
  3x on every input.

- **Degree 6 lattice sieve** (`lattice_sieve_run_deg6` in
  `root_lattice_deg5.c`, the same `-npr "lattice_sieve ..."`
  options). The size model (`lat_size_t`) and the root tables
  (`lat_prime_t`) take the degree at run time, so each plane runs
  the degree 5 machinery on f + z*x^2*g. For each cap:
  - the planes whose floor (the size minimized over both rotations,
    skew and translation; `lat_plane_opt`, from a grid that starts
    at the input's skew, since far planes want many times that
    skew) is within the cap, by doubling and bisection from c2 = 0
    (matching `d6select.py`);
  - up to `LAT6_PLANE_CANDS` (24) of them, evenly spaced, each with
    its bound table, root tables and best cosets (`lat_run_cap`),
    ranked by log(floor / input size) plus the predicted best of
    the plane's best coset;
  - the cap's cosets split evenly over the best `lattice_planes`
    (default 4).
  (This first version is described as measured. Since then every
  plane is ranked, the region is a union of ellipsoids instead of
  bound tables, and the defaults changed; see "Degree 6: plane
  selection" and "Degree 6: the region as a union of ellipsoids"
  below.)
  The sieve uses the root sieve's roots of f: a root r's class c0 =
  start - r*(c1 + r*c2) is the plane's c0 = start' - r*c1 with
  start' = start - r^2*z (`lat_sieve_plane`). Hits carry c2, and
  the heap's duplicate check includes it. The hits-to-heap step is
  now `lat_sieve_finish`, shared with degree 5. Degree 5 heaps
  (line and hybrid, 20 inputs) and degree 6 line heaps (13 inputs)
  are byte-identical to r1145. Plane setup is most of the time (12
  of 17 s on rsa768_cado_h1 at cap 30).
  - Heaps against the line sieve, log size + alpha (best / top 10
    / top 200, lower is better), 13 RSA-768 inputs:

    | configuration | log size + alpha | 0.66 * log size + alpha |
    |---|---|---|
    | cap 30 alone, 20 cosets over 4 planes | -0.12 / -0.13 / -0.15 | +0.23 / +0.28 / +0.28 |
    | caps 10:30:100 alone, 7:7:6 | -0.47 / -0.49 / -0.45 | +0.11 / +0.14 / +0.19 |
    | caps 3:10:30 alone, 7:7:6 | -0.76 / -0.79 / -0.77 | +0.08 / +0.09 / +0.15 |
    | caps 3:10:30 + the full line sieve | -0.76 / -0.79 / -0.77 | -0.04 / -0.03 / +0.06 |

    (The cap 30 row sieves every line; the others, and all the end
    to end runs below, the default half, `lattice_line_frac`.) In
    the 3:10:30 heaps 85% of the best entries are within 3x of the
    input's size.
  - But the best Murphy E after `optimize_final` (caps 3:10:30
    alone) is worse on 9 of 13 RSA-768 inputs (median x0.974),
    and better on 14 of 25 rsa240 hits (median x1.027).

- **Murphy E weights size less than alpha at degree 6**
  (`../polysize-work/deg6core/efit.py`, `efit_fit.py`). Over the
  final polynomials of those runs (each sieve's 200 per hit), with
  a per-hit effect, ln E = b * ln(size / input) + c * alpha:

  | set | polynomials (hits) | b/c |
  |---|---|---|
  | RSA-768, both sieves | 5200 (13) | 0.66 |
  | RSA-768, line / lattice | 2600 / 2600 | 0.72 / 0.63 |
  | rsa240, both sieves | 25000 (100) | 0.69 |
  | rsa240, line / lattice | 20000 / 5000 | 0.76 / 0.64 |
  | pooled | 30200 (113) | 0.68 |

  The rms residual is about 0.04 in ln E. On rsa240 the weight is
  flat by size band (0.65 below 3x to 0.72 at 30-60x); RSA-768's
  bands are noisier (0.45-0.77). Across hits, scorefit's degree 6
  set gives 0.72 against final alpha too. So every ranking in the
  root sieve, at weight 1, overrates small rotations: the lattice
  sieve's polynomials (median 2.5x the input's size, alpha -9.0)
  beat the line sieve's (62x, -11.4) on log size + alpha but lose
  about 6% in E.
  - `rank_size_weight=` (default 1, so all heaps are unchanged)
    scales log(size) wherever a score is formed: `save_rotation`
    in both sieves, `rescore_heap`, the lattice sieve's per-interval
    ranking and heap, and the degree 6 plane ranking.
  - Best E against the line sieve at weight 1 (13 RSA-768 inputs /
    25 rsa240 hits; geometric mean, and worse / equal / better):

    | configuration | RSA-768 | rsa240 | user time |
    |---|---|---|---|
    | line sieve, weight 0.7 | 1.000, unchanged | 1.001, 1 better | 1.0x |
    | caps 3:10:30 alone, weight 1 | 0.974, 9 / 0 / 4 | 1.042, 11 / 0 / 14 | 2.0x |
    | caps 3:10:30 alone, weight 0.7 | 0.977, 9 / 0 / 4 | 1.049, 10 / 0 / 15 | 2.0x |
    | **caps 3:10:30 + line sieve, weight 0.7** | **1.016, 0 / 9 / 4** | **1.086, 1 / 8 / 16** | 2.4x |
    | caps 10:30:100 + line sieve, weight 0.7 | 1.010, 0 / 8 / 5 | 1.079, 1 / 10 / 14 | 3.1x |

    The hybrid is `lattice_sieve lattice_ring=1
    lattice_caps=3:10:30 lattice_mix=7:7:6 rank_size_weight=0.7`.
    Its one worse hit is x0.997; its best gains are x1.115 and
    x1.386, and the best E over the 25 rsa240 hits goes from
    1.491e-17 to 1.567e-17. The lattice sieve alone loses where
    the line sieve's strong-alpha rotations far out win (down to
    x0.82). Presumably at weight 1 the lattice sieve's small
    rotations push the line sieve's out of the heap, and at 0.7
    both reach optimize_final; the weight 1 hybrid wasn't run end
    to end.
  - Weight 0.7 is now the degree 6 default (below). Still open:
    degree 5's own weight, from a within-hit fit of its end-to-end
    runs (scorefit's degree 5 sets mix hits without a per-hit
    effect and can't say); it waits for the 24-input corpus.
  - Size optimization's J weighs ln(size) and alpha_proj 1:1, and
    only the room weight was fitted. J should be refit (all three
    weights and the room budget) against E from the settled root
    sieve, which keeps larger rotations at weight 0.7, and the
    `stage2_norm` bounds recalibrated after it, rather than
    rescaled by hand. At degree 5 the room weight and budget are now
    bounded at about half a percent of E (below), so a refit there
    has to come from the other two weights or from admitting more
    candidates.

- **The shape of the degree 6 region** (`../polysize-work/latsieve/
  d6select/plot_cap3` and `walls`, rsa768_cado_h151 and the 13
  RSA-768 inputs, caps 3, 10 and 30).
  - The region is connected: with c2 free, the set of (skew,
    translation) where some rotation is within the cap is one
    component, so the c2 range is an interval, and no plane beyond
    the extent found (out to 3 times its width) comes back under
    the cap. The bound tables' and line sieve's searches are not
    hemmed in.
  - Some planes have a narrow trough: a separate translation basin
    (best translation about -1e6, sharply, about 2e5 wide; skew
    about a third of the body's), a strip from inside the body to a
    little past its edge, at 0.8-1.0 times the cap. It covers about
    1e-4 to 1.4e-3 of a plane, on about a sixth of the planes, at
    both caps. Not worth a search of its own: alpha does not depend
    on position, and the trough's sizes are those of the plane's
    outer ring.
  - Over 181 planes of the 13 inputs, 1-2% of a plane's area has
    its best (skew, translation) outside the body's basin (cado_h376
    up to 19%, slide9 up to 15%), none better than the body near it.
  - Searches over (skew, translation) must stay near the input:
    beyond |t/s| of about 3 lie other local minima of size
    optimization (on cado_h226 a rotation (7.0e19, 2.3e12, 21911) at
    translation -1.0e8 is 3.1 times the input's size but has alpha
    -1.56; optimize_final rejects it), a separate stage 2 output,
    and below skew 1 the degenerate minima.
  - msieve's size_min agrees with a wide multi-start search on all
    of the top 100 entries of 8 heaps (line and lattice, 4 inputs),
    to 5e-7; it misjudged only the tip of a trough (0.10 nats).

- **The wcnt 2011 slides' RSA-768 hit** (`../polysize-work/latsieve/
  rsa768_slide13.ms`) is slide 9's input (`rootsize/in/
  rsa768_slide9`, in the corpus) translated by 1549380 and rotated
  by (c0, c1, c2) = (4715847154164, -20795345, 16): 5.84 times the
  input's size on plane 16, with most-rooted classes almost
  everywhere (6 roots mod 13 and 19, 5 mod 7, 4 mod 5, 17, 29).
  Today's code scores it E = 6.596e-17 (slide 13's E in 2011 came
  from code without rational alpha, so it is not comparable). The
  line sieve and the first lattice sieve reach 5.188e-17 from slide
  9: with 70 planes at cap 10, the 24 evenly spaced candidates
  skipped plane 16. An experiment-only build (`../polysize-work/
  deg6core/v_cands`: RS_CANDS without RS_DUMP sends the listed
  rotations through optimize_final) scores given rotations.

- **Degree 6: plane selection** (`../polysize-work/deg6core/
  planes_summary.py`; hybrid at weight 0.7, best Murphy E against
  the line sieve at weight 1; 13 RSA-768 inputs / 25 rsa240 hits).
  23 of the 38 inputs have more than 24 planes at cap 10.

  | configuration | RSA-768 geomean, worse/equal/better | rsa240 median, geomean, worse/better | user s |
  |---|---|---|---|
  | caps 3:10:30, 24 candidates (r1146) | 1.016, 0/9/4 | 1.061, 1.086, 1/16 | 398 / 915 |
  | caps 3:10, 24 candidates | 1.012, 0/10/3 | 1.026, 1.076, 0/14 | 270 / 649 |
  | caps 3:10, all planes | 1.021, 0/9/4 | 1.026, 1.076, 0/14 | 354 / 791 |
  | caps 3:10, 24 candidates, 12 planes, 12:36 cosets | 1.012, 0/10/3 | 1.026, 1.078, 0/14 | 304 / 714 |
  | caps 3:10, all planes, 12 planes, 12:36 cosets | 1.024, 1/7/5 | 1.055, 1.087, 0/14 | 386 / 864 |
  | line sieve, weight 1 | | | 165 / 375 |

  - Ranking every plane alone helps on a few inputs and hurts on
    others (slide9 +11.8%, r016 +10.3%, r014 -12.2%): the ranking
    (weighted log floor plus predicted best) is a weak predictor,
    and the 4 planes chosen change on every input with more than 24
    planes while E changes on 5. Sieving 12 of them (hedging) keeps
    the gains and removes the losses. Hedging over 24 candidates
    alone gains nothing: the good planes are not among them.
  - Dropping cap 30 costs 0.01 on rsa240 (median 1.061 to 1.026)
    and saves 30% of the time.

- **Degree 6 setup profile** (gprof, all planes, caps 3:10, slide9
  and cado_h151). With bound tables, about 60% of the lattice time
  was their size work: the c0 bisection at each line end (50 steps,
  each a Nelder-Mead over skew and translation; 250 million size
  evaluations on slide9) and each line's grid of floor seeds.
  Choosing conditions was about 1 s, root tables 1.5 s, sieving
  4.4 s. A closed-form envelope (each interval end one Nelder-Mead
  over (skew, translation) on the interval at fixed (skew,
  translation)) gave identical heaps and saved about 30%; the
  ellipsoids below replaced both.

- **Degree 6: the region as a union of ellipsoids**
  (`lat_ellreg_t`, `lat_table_from_ell` in `root_lattice_deg5.c`;
  Python check `../polysize-work/latsieve/d6select/walls/
  ellipsoids.py`, `ell_gaps.py`). At fixed (skew, translation) the
  squared size is a quadratic in (c0, c1, c2), so the rotations
  within the bound form an exact ellipsoid inside the region, and
  the region is the union of these over all (skew, translation).
  - Coverage (Python, cado_h151): one ellipsoid per plane at its
    optimum covers 74-76% of the region's line length; adding the
    floors of 6 lines per plane 93-94%; added greedily (only where
    the point is not yet covered) 88-90% with 21-33 ellipsoids.
    Everything missed lies above 0.98 times the cap (length-weighted
    0.995-0.998), the edge that holds the least.
  - In C: per cap, an ellipsoid at each plane's optimum (at most
    `LAT6_ELL_PLANES`, 256, planes) and at the floors of 6 lines
    across it, added greedily: 7 ellipsoids at cap 3 and 15-16 at
    cap 10 on 70-94 planes. A plane's table in ellipsoid mode keeps
    5 numbers per ellipsoid (the c0 interval's center is linear in
    c1 and its squared half width a parabola, formed from residual
    vectors), so a line's spans cost a few operations per
    ellipsoid; the sieve, coset counting and areas use them through
    the bound table's interface. Every plane (`LAT6_PLANE_CANDS`,
    512) is ranked from its ellipsoid area and extent, and only the
    best `lattice_planes` get cosets. Degree 5 keeps its bound
    tables; its heaps are byte-identical.
  - Heaps match the all-planes bound tables (same best and top 10,
    top 200 within 0.002), at 10.5-12 s against about 30 s.
  - End to end (caps 3:10, 12 planes, 12:36 cosets, weight 0.7):
    RSA-768 geomean 1.025 (0 worse, 8 equal, 5 better), rsa240
    median 1.078, geomean 1.091 (0 worse, 14 better), best E over
    the rsa240 hits 1.626e-17 (line sieve 1.491e-17, r1146's
    hybrid 1.567e-17), slide9 5.800e-17. Against the all-planes
    bound tables, geomean 1.000 and 1.004. Time 265 s / 576 s
    against the line sieve's 165 s / 375 s (1.6x and 1.5x, from
    2.3x); what remains of the setup is root tables (about 19 ms
    per plane) and the condition choice.
  - This is now the degree 6 default: `-npr "lattice_sieve"` means
    caps 3:10, `lattice_mix=12:36`, `lattice_planes=12` and
    `lattice_ring=1` (the whole line sieve), and every degree 6
    root sieve ranks by 0.7 * log(size) + alpha (`rank_size_weight`,
    1 for other degrees). Whether degree 6 should use the lattice
    sieve without being asked is open.
  - Degree 5 is the 2D case (a union of ellipses along the valley,
    one region per cap); there it would mostly simplify the code
    and improve the size model, since its setup is a small share of
    its run time. It waits for the 24-input corpus.
  - The degree 6 line sieve already used the same quadratics: its
    size model is a grid of exact quadratics in (skew, translation)
    whose intervals it takes the hull of, rebuilt by
    `compute_line_size` (a 301-point skew scan, then the grid, then
    a pattern search at each end) for each plane, y line and x line
    it sieves: about 4900 calls on ours_h226, a few percent of the
    run. (An earlier estimate here of 14-17%, from 59 million
    `size_norm2` calls, was wrong: those come from `size_min`,
    about 120000 calls, once per candidate the line sieve saves,
    each starting from a 490-point grid scan; about 8% of the line
    sieve.)
  - The degree 6 line sieve now takes its bounds from the same
    union of ellipsoids (`line_size_deg6`; the region in
    `root_sieve_t`, grown by `ell_region_grow` when the bound has
    risen 1.5 times, `LINE_ELL_GROW`, seeding at most 32 planes,
    `LINE_ELL_PLANES`). The queries keep their old meaning (c1 range
    at c0 = 0 per plane, c0 range per line on the z block's base
    plane); x lines use cached per-plane forms. Region growing was
    not needed: at the line sieve's largest bound (cap 100) greedy
    seeding gives 9-16 ellipsoids (33 on slide9), grown once per
    input, in 0.02-0.41 s.
  - Line sieve alone, 13 RSA-768 inputs one at a time, against the
    same build with the old per-line model: best and top 10
    unchanged or within 0.01 on 12 inputs, top 200 within 0.009;
    ours_h376 much better (best -0.865, top 10 -0.666, top 200
    -0.464), where the old model missed part of the region. Time
    65.5 s to 63.6 s (median per input x0.90, from x0.62 to x1.37):
    the ranges differ, longer on some inputs (ours_h226: 63% more
    sieve blocks), so the bounds' small saving is spent sieving.
    The lattice sieve, now built on the same `ell_region_grow`, is
    byte-identical.
  - End to end, best Murphy E, ellipsoid bounds against the old
    model (13 RSA-768 inputs / 25 rsa240 hits): line sieve alone
    geomean 1.015 / 0.996 (RSA-768 12 equal, ours_h376 +21.7%;
    rsa240 20 equal, 1 better, 4 worse, down to x0.909); default
    hybrid 1.012 / 0.996 (ours_h376 +17.2%; one rsa240 hit x0.909,
    the rest equal). Time 164 to 163 s and 385 to 370 s (line), 265
    to 260 s and 576 to 551 s (hybrid).
  - The swings are the line sieve's sensitivity to its ranges, not
    a systematic gain or loss: with 128 seed planes instead of 32
    the worst hit recovers half its loss (x0.958) and ours_h376
    falls back to the old value; the other hits do not move. The
    line sieve keeps only its best lines and each line's best
    points, so a small change in a range can change which of a few
    near-equal candidates reach optimize_final. Net, the ellipsoid
    bounds are about neutral in E, a few percent faster and shared
    with the lattice sieve. The larger cost left in the line sieve
    is size_min on its saved candidates (about 8%).
  - Screening the line sieve's candidates with the region
    (`LINE_SCREEN`, `LINE_SCREEN_MARGIN` in root_sieve_line.c): the
    smallest value at the ellipsoids' (skew, translation) is an upper
    bound on a candidate's size (`ell_region_size`). Against
    size_min on 26000-107000 candidates per input (4 RSA-768
    inputs): median 0.02-0.03 nats above, 99% within 0.09-0.19, at
    most 0.95. When the root heap is full, a candidate whose score
    with the bound exceeds the heap's worst by more than 0.5 is
    skipped (44-76% of candidates, no heap entry lost at 0.5;
    margin 0.3 screened 57-87% and lost up to 5 entries); the rest
    start size_min's Newton steps from that skew and translation
    (`size_min_from`) in place of its 490-point coarse scan, giving
    the same size on 99.1-100% of candidates (otherwise at most 0.09
    nats worse). Line sieve alone, 13 inputs one at a time against
    `-DLINE_SCREEN=0`: median x0.83 per input, 63.6 s to 53.5 s;
    best identical on all 13, top 10 on 12 (ours_h376 +0.004),
    1996-2000 of 2000 entries in common. Degree 5 is unchanged.
    End to end (the default hybrid, 13 RSA-768 inputs / 25 rsa240
    hits): best E identical on all 13 and on 24 of 25 (one x0.999);
    user time 260 s to 248 s and 551 s to 528 s.
- **r1147 degree 6 profile** (gprof, full `-npr`, slide9, cado_h226,
  cado_h151, rsa240 hits r001 and r016): line sieve alone 8-13.5 s
  per input, hybrid 14-22 s. In line mode optimize_final on the 200
  survivors is 45-70% of the run (Murphy E integration, then
  find_poly_roots); the line sieve is 1-5.5 s. In the hybrid the
  largest setup cost was `lat_roots_init`, 2.1-2.7 s per input:
  about 25 ms per plane, run for every ranked plane and again for
  each chosen one.
- **Root tables built from lines, cached per residue.** A prime's
  grid counted roots by brute force over (c0, c1, x) mod m, m^3
  steps (about 14 million per plane). Whether p^j divides
  (f + (c0 + c1 x) g)(x) depends only on x, c0, c1 mod q = p^j,
  and for each x mod q the classes that meet it form a line
  c0 = t - c1 x mod q/p^v(g(x)) (every class when g(x) and f(x) are
  both 0 mod q), so the grid is the sum over j of m/q times a q x q
  count of lines: O(k m^2). The counts are the same integers, so
  the scores are bit-identical. A plane's tables depend on c2 only
  through c2 mod m (f + c2 x^2 g), and moving to the next plane is
  not a translation of the grid (each root's line moves by -x^2), so
  the degree 6 driver keeps a per-polynomial cache
  (`lat_rcache_t`, keyed by c2 mod m for each prime) that the
  ranking, the chosen planes and both caps share; the grids are
  freed once the options are built. Heaps byte-identical on 13
  RSA-768 (hybrid) and 20 degree-5 lattice inputs; `.p` files
  identical on the 5 profiled inputs. Root tables on slide9 2.42 s
  to 0.12 s, cap 10 setup 5.6 to 2.8 s; full hybrid runs 19.4 to
  16.1, 14.4 to 13.6, 20.3 to 16.7, 22.3 to 18.6, 13.9 to 12.3 s.
  What remains of the setup is the condition choice (lat_choose_sets,
  about 1 s on slide9).
  - Scratch for the build (counts, line counts, score grid, cell
    values, histogram bins, option candidates; each sized for the
    largest m^2) is one `lat_scratch_t`, held by the degree 6 cache
    or allocated once per `lat_roots_init` call. Histograms now keep
    only their distinct bins: before, each kept m^2 slots, which
    the cache multiplied into a 160 MB peak on slide9 (r1147 11.4
    MB, now 12.7 MB). Heaps byte-identical on the same 33 inputs.
- **Condition-set DP sharing prefixes.** `lat_choose_sets` ran a
  full knapsack (`lat_dp`, 11 primes) for each set of two-root
  primes that `lat_subsets` enumerates: about 866 sets per plane on
  slide9, 83000 DPs and 265 million `lat_choice_bits` calls (log2
  in the inner loop) over 96 plane builds, about 1.06 s. Now
  (`lat_dp_t`) each prime's choices have their bin shift and gain
  precomputed, the DP takes one step per level of the subset
  recursion (sets sharing a prefix share its steps: about 95000
  steps instead of 915000), and each level keeps a choice and
  previous bin per bin instead of copying 11-byte paths, the path
  rebuilt only for the bins that become sets. Same operations in
  the same order, so the sets and their order are unchanged: heaps
  byte-identical on the 33 inputs, `.p` identical on the 5 profiled
  inputs. Setup at cap 10 on slide9 2.8 s to 1.1 s; full hybrid
  runs (slide9, cado_h226, cado_h151, r016, r001; r1147 -> root
  tables -> DP) 19.4/16.1/14.3, 14.4/13.6/13.7, 20.3/16.7/14.9,
  22.3/18.6/17.0, 13.9/12.3/12.0 s. Degree 6 lattice heaps on the 13
  RSA-768 inputs 143.5 s to 126.3 s; degree 5 unchanged (90 s).
- **Spending the saved setup on more sieving** (end to end, best
  Murphy E against the default hybrid on the same build; 13
  RSA-768 inputs / 25 rsa240 hits; polysize-work deg6core
  sweep_summary.py, tags sw_*). The default reproduces r1147's E
  exactly, in 216 s / 471 s user (r1147: 248 / 528).
  - `lattice_line_frac=1` (every line of each coset): RSA-768
    identical, rsa240 geomean 1.002 (one hit +4.1%); 249 / 536 s.
  - `lattice_planes=18 lattice_mix=18:54` (more planes, the same
    cosets per plane): RSA-768 identical, rsa240 1.003 (two better);
    235 / 498 s.
  - `lattice_mix=18:54` (more cosets on the same 12 planes): RSA-768
    geomean 1.004 (cado_h376 +5.0%, ours_h76 -0.3%), rsa240 1.007
    (6 better by 2-6%, 1 worse, r033 -3.8%); best E over the hits
    1.626e-17 to 1.719e-17 (r005); 249 / 530 s, r1147's time.
  - Only extra cosets per plane move E, and their swings both ways
    are the size of the sampling sensitivity seen before, so the
    defaults stay. A deeper mix (24:72) would show whether the gain
    keeps growing (a real effect) or not (noise).
- **Many-rooted classes and lifts on the sieved planes** (an
  instrumented copy, polysize-work deg6core/v_meas, LAT_MEAS=1;
  deg6core/meas/analyze.py; 13 RSA-768 inputs, 25 rsa240 hits; 515
  (plane, cap) entries per prime). The "two roots" option fixes the
  class of (c0, c1) mod p, which on a plane fixes every root mod p,
  so classes with 3-6 roots are the same option, ranked by their
  mean score.
  - Within a plane the DP always takes the most-rooted class: the
    sieved classes average 0.00-0.02 roots below the plane's best.
  - Across planes they fall short: against the best plane in the
    cap's c2 range, the sieved classes have 0.5-0.8 fewer roots at
    7, 11, 13, 17 and 19 (0.10 at 5, 0 at 3, under 0.25 at 23-31),
    up to -0.18 alpha per prime, -0.72 summed. The sum is not
    reachable by one plane: each prime's best residues are different
    planes, and having them all needs c2 in one class mod
    7*11*13*17*19, beyond any cap's range. The plane ranking already
    trades these against each other and against the floor.
  - Lifts: marginal mean gain per bit of index (all entries): 2:
    -0.227 (first root), -0.112 (2^2), -0.054 (2^3), -0.025, -0.011,
    -0.004; 3: -0.171, -0.056 (3^2), -0.017, -0.004; 5: -0.115,
    -0.022; 7: -0.085, -0.011; 11, 13: about -0.004. Classes give
    -0.047 (31) to -0.173 (3) per bit, and conditions pay while they
    beat the size cost, about 0.04-0.06 per bit. So lifts pay to
    2^3 (2^4 at the margin) and to 3^2, and not at 5 and above. The
    DP agrees: at 2 it takes one root mod 2^1-2^6, mostly 2^2-2^4
    (mod 2 no class has two roots, since g has a root there); at 3
    a class 457 of 515 times, one root mod 9 or 27 nine times; 5^2
    eleven times (all rsa240); never a lift at 7 and above.
- **How close the hybrid is to the best rotation that exists**
  (polysize-work isolated/predict.py, summary.py; the idea: a stage
  1 style CRT search over 3D residue classes mod L = prod p^k for
  isolated points beyond the lattice sieve's index). If points are
  equidistributed over classes, the expected number in a cap's
  region with alpha <= x is the sum over planes z of area(z) *
  P_z(alpha <= x), P_z the convolution over the primes below 100 of
  each prime's score distribution on the classes with c2 = z mod
  p^k (every plane; per plane because the tail is carried by a few
  planes' residues, and sampling 150 of 487 planes missed them).
  The best point within cap c then scores at most 0.7 * log(c *
  input size) + x(count 1). Heap entries are scored with the same
  tables (alpha to 100: 2.05 above msieve's alpha to 500 on every
  entry, sd 0.25, the projective roots of the smooth leading
  coefficient, a constant). Caps 3:5:7:10:15:20:30:50:100, the
  v_dp hybrid's heaps, 13 RSA-768 inputs / 25 rsa240 hits:
  - heap best minus predicted best: median +0.118 / -0.001 (range
    -0.52 to +0.28); heap top 10 mean minus the predicted 100th
    best: -0.157 / -0.166. The hybrid already finds about the best
    points that exist on most inputs; on 8 of 38 it is 0.17-0.28
    behind (ours_h1, cado_h1, h301, slide9; rsa240 r002, r012,
    r019, r077), about 4-6% in E by the fit ln E = -0.224 * score.
  - The optimum lies at caps 5-50 (median 20 / 15), not beyond:
    past cap 30 the best is worse by a median +0.04 / +0.12, since
    each doubling of the cap adds about 7 bits of volume but only
    0.15-0.3 of alpha (0.02-0.04 per bit) against 0.49 of size.
    Rotations too large for the lattice sieve do exist but lose;
    the possible gain is points at 5-50x that neither sieve
    reaches.
  - The prediction is conservative in size (every point in cap c
    is charged size c, caps 1.5x apart), so the true best may be
    about 0.1 lower and the gaps that much larger.
- **Stage 1 style collision search for those points** (Python
  prototype, polysize-work isolated/mitm.py; optimize_final on its
  points through an experiment copy, deg6core/v_iso, whose RS_CANDS
  reads 'x y z'). Per cap, the 8 planes with the most predicted tail
  mass. On a plane each prime power q in 16, 9, 5, ..., 31 fixes a
  class (a0, a1) of (c0, c1) mod q, scored by its cells' mean over
  lifts; a combination is one class mod L = prod q = 2^42.1, wider
  than any plane's c1 extent (2^24-2^35). Halves {16, 9, 5, 7, 11,
  13} and {17, ..., 31}: each half's best N combinations (a beam,
  exact for the top N since scores add) with their CRT residues; one
  half sorted by c1 residue, a window search per entry of the other
  keeps the pairs whose c1 falls in the plane's c1 range (one line
  each); the best 30000 pairs by summed class score have their lines'
  points c0 = residue mod L in the region scored exactly (alpha to 100
  from the root tables, then size). Caps: the predicted optimum and
  its neighbors; 8 inputs where the hybrid looked 0.17-0.28 behind
  the prediction and 4 controls.
  - Best score below the hybrid heap's on 11 of 12 (by 0.07-0.43;
    ours_h76 +0.10), at or below the predicted best on 9.
  - Best Murphy E of the 100 best points alone, against the hybrid
    end to end: ours_h1 1.096, cado_h1 1.102, cado_h301 1.144,
    slide9 1.063 (6.167e-17; slide 13 is 6.596e-17), r002 1.044, r012
    1.009, r019 1.085, r077 0.969; controls cado_h151 1.097, ours_h76
    1.021, r005 1.025, r009 1.015. Geomean 1.055 (gap inputs 1.063,
    controls 1.039); the union with the hybrid's heap 1.058.
  - The winners lie at 4-41x (median about 17x): inside the line
    sieve's caps but where it samples sparsely, beyond the lattice
    sieve's cap 10.
  - Python, 6 jobs at once: 330-2400 s per input (regions at three
    caps, 24 planes); optimize_final on 100 points about 4 s.
  - A 3D version per ellipsoid of the region union (isolated/
    mitm3d.py, with lattice3d's exact LLL): 3D classes mod q, residue
    t mod L, the lattice L Z^3 LLL-reduced once per ellipsoid in its
    ball frame (A' = L R W), a point existing only if W^-1 t / L is
    near an integer vector (tolerances the row norms of A'^-1), so
    the collision hashes two reduced coordinates. It finds nothing:
    on slide9 at cap 7 every ellipsoid's tolerances are about (100,
    1e-5, 2e-12), so 1 pair in 2^53 survives against 2^40 pairs. A 3D
    class mod L fixes c2 mod L = 2^42, but an ellipsoid spans a few
    dozen planes, so that index buys nothing (2^80 points against
    2^126 classes). Enumerating the planes gets c2 for free and spends
    L on (c0, c1) only, where the region is wide; the per plane
    search is the right formulation for isolated points. Leaving c2
    free takes root conditions instead of classes (the slide-15
    lattice), whose lattice changes with the roots chosen, which
    breaks the additivity the collision needs.
  - The whole corpus (38 inputs: 13 RSA-768, 25 rsa240; isolated/
    mitm_summary_full.txt): best E of the MITM points alone against
    the hybrid geomean 1.019, better on 25, median 1.025; the union
    with the hybrid's heap 1.044. The first 12 overstated it: the 9
    inputs where the hybrid is more than 0.15 behind the prediction
    give geomean 1.068 (8 better), the other 29 1.003 (17 better).
    Worst: cado_h376 0.745 (2 planes, 2^45-2^53 points per cap,
    which the hybrid covers completely; the hybrid's best is already
    below the predicted best), cado_h76 / h226 0.90. ours/cado h151,
    h226 and h301 are the same polynomial up to a small rotation
    (the same MITM point), so RSA-768 has 10 independent inputs;
    without the duplicates the geomean is 1.016 (23 of 35 better).
    At cap 100, c0 passes 2^63 (numpy then makes object or float64
    arrays); c0 is built from exact integers there.
  - In C (stage2/root_isolated_deg6.c, optional, off by default:
    -npr "isolated_caps=a:b:c", isolated_planes=8): the same search
    after the hybrid's sieves, its best 200 points to the root heap
    before root_sieve_finish. lat_score_grid (the line-based grid
    build, factored out of lat_prime_build, heaps byte-identical on
    the 33 check inputs) gives the per-plane grids; plane areas and
    c1 ranges come from the region's ellipsoid forms, the count-1
    level from 0.01 histograms cached per residue of z mod p^k, the
    beams from a merge of sorted lists (a heap per prime power), the
    pair selection from a bounded heap. On slide9 at 5:7:10 it finds
    the prototype's best point (42.265, 8.0x, alpha100 -8.783) in
    2.9 s (Python 330 s).
    - The points must be scored with alpha to ROOT_RESCORE_BOUND (as
      rescore_heap does) before save_rotation: with alpha to 100
      their scores are about 2 higher than the heap's and none got
      in (the first run gave exactly the hybrid's E on all 38).
    - Hybrid plus the search, one heap, caps the predicted optimum
      and its neighbors (isolated/e2e_c_summary.txt): Murphy E
      geomean 1.039 over the hybrid (25 better, r033 0.962 worse),
      against 1.044 for the better of the hybrid and the Python
      points alone per input. Through the shared heap some of the
      best points lose to the rescoring (r001 1.000 against 1.080
      alone, cado_h1 1.035 against 1.102, slide9 1.031 against
      1.063); r007 gains 1.054 where the points alone lost.
    - Time: median 3 s for the search; caps 50 and 100 cost 12-13 s
      per plane (r004 201 s, r018 about 125 s), scoring every point
      of lines 10^4-10^5 points long. Total 1.69x the hybrid's
      time over the 38 inputs, almost all of it from those.
    - Open: choosing the caps (and whether to run) from the
      prediction; scoring long lines without visiting every point;
      sending the points to optimize_final apart from the heap's
      rescoring.

- **optimize_final: hoist the root find out of the inner loop.**
  `optimize_final_core` (`optimize.c`) minimizes Murphy E over
  (skew, translation) with a 2D minimizer, up to 40 steps, each a
  full `analyze_poly_murphy`: two `find_poly_roots`, then an
  adaptive integral. A step is a pure integer translation t and a
  skew; since `translate_d(c,d,deg,x)` gives c(z)=d(z-x), the roots
  of the translated pair are the base pair's roots shifted by t
  (real part += t, imaginary unchanged), and the real-root count is
  translation- and skew-invariant. So `analyze_poly_murphy` is split
  (`size_score.c`, `poly.h`) into `analyze_poly_murphy_roots` and
  `analyze_poly_murphy_run(..., roots, root_shift, skewness, ...)`;
  the core finds the base roots once and the callback reuses them
  with root_shift = t. On rsa110_l36, rsa155_l1080 and rsa200_l7800
  the full heap's E distribution and the best polynomial are
  identical (sampled `find_poly_roots` 92 -> 1); the `.p` is not
  byte-identical because entries whose E is flat in t tip to an
  equal-E neighboring translation. End to end only about 2% on
  degree 5 (the sieve dominates there, and the root find was only
  ~8% of optimize_final), more on degree 6 where optimize_final is
  45-70% of the run.

- **The Murphy E integral, and a fixed quadrature to replace the
  adaptive one.** E = (1/pi) * integral over angle of
  rho(u_r)*rho(u_a), u = (log|F| + root_score)/log(fb_limit), rho =
  Dickman (`dickman.c`). The integrand is already plain double
  (`murphy_param_t` keeps coeff.hi; `eval_dpoly` and the r+h split
  are double), and an all-double reconstruction reproduces E to
  3e-4, so dd precision is not needed for E. The adaptive
  `integrate_run` averages about 511 integrand evaluations per E
  (median 511, mean 505, 10-90th 399-566, max 1352; 7 root
  intervals, ~73 evals each) on the three inputs above.
  - A Laplace / saddle approximation fails badly (median 58-80%
    error): the integrand is not a peak but a plateau, since rho
    saturates at 1 wherever |F| is small (u <= 1).
  - A fixed quadrature with only the root angles as breakpoints
    fails on the kinks (uniform grid max ~500%; root-split
    Gauss-Legendre n8 median 0.8% but a stubborn tail to ~17%). The
    tail is not under-resolution of a smooth region: rho has a
    derivative kink at every integer, so the integrand kinks
    wherever u_r or u_a crosses 1, 2, ... These sit inside the one
    big interval left when a large skew crowds the root angles
    toward 0 and pi, and Gauss-Legendre converges slowly across a
    kink.
  - Breaking at the root angles AND these rho-corner angles (the
    integer-u crossings) fixes it: corner-split Gauss-Legendre n8
    is uniformly under 1% against the adaptive integrator (median
    0.5%, max 0.98%) at about 56 evals (7 intervals) -- roughly 9x
    fewer integrand evaluations. Prototype and measurements in
    `../claude-work/laplace/laplace_e.py`. To build in C: the
    corner angles are the u=k crossings of |F(theta)|; between
    roots |F| is unimodal, so each is a few Newton steps bracketed
    by the roots of F', which (like the poly's own roots) only
    shift under translation and can be found once per survivor.

- **Murphy E profile in C, and where the quadrature win has to come
  from.** Instrumented copies of r1148 (before the hoist above) in
  `../polysize-work/murphyq`: one piece of the integrand duplicated
  into a global sink in each build (`-DMQ_DICKMAN2`, `-DMQ_LOG2`,
  `-DMQ_POLY2`, `-DMQ_INTEGRAND2`), so the integration path stays
  bit-identical - the `analyze_poly_murphy` call count agrees
  exactly across every build - and (probe - base) / evaluations is
  that piece's cost, with no timer in the inner loop. `-DMQ_COUNT`
  counts evaluations, `de_run_core` calls, bisections, refinement
  levels and a histogram of `ceil(u)`. 20 hits of
  `d5corpus24/corpus/rsa155.ms` and 10 of `hits240/top100.ms`
  through `-npr`, timing runs one at a time, `MURPHY_STATS=1` to
  dump the counters.
  - The evaluation count agrees with the python study above from a
    different direction: 506.8 evaluations per E over 6.01
    intervals (degree 5, 1,027,558 calls) and 586.9 over 7.55
    (degree 6, 512,029 calls), against the prototype's median 511
    over 7 intervals.
  - `integrate_run` is 86.2% / 87.0% of `analyze_poly_murphy`, the
    two `find_poly_roots` 13.5% / 12.8%, the rest (roots to angles,
    skew setup) 0.2%; 255,199 and 371,068 cycles per call. After
    the hoist above the root find is nearly gone, so the integral
    is essentially all of what remains: a 9x cut in evaluations is
    a 9x cut in the cost of an E.
  - Per evaluation, 448.5 cycles at degree 5 and 545.4 at degree 6
    (cross-check: `integrate_run` over evaluations gives 434.2 and
    549.9). By probe: two `eval_dpoly` 214.9 / 297.5, or 47.9% /
    54.5%; two `dickman()` 83.7 / 85.0, or 18.7% / 15.6%; the
    cos/sin Taylor series and the surrounding arithmetic 155.2 /
    168.6; and the two `log()` calls nothing measurable at all
    (-5.3 / -5.7 - the duplicated calls hid in latency-bound work,
    and the run to run spread is about 1%). So neither rho nor the
    log is worth attacking. `eval_dpoly`'s O(d^2) Taylor shift is
    the largest single item, 2.6x rho at degree 5 and 3.5x at
    degree 6, and it grows with the degree: cutting the evaluation
    count is the main lever, but `eval_dpoly` is a second and
    independent one.
  - **That also sets the budget for finding the corner angles.** At
    56 evaluations the integral costs about 25,000 cycles against
    220,000 now, while two `find_poly_roots` cost 34,500. Corner
    finding therefore cannot afford anything like a root find per
    level per side: recasting |F| = C as a polynomial in
    z = tan(theta) (homogeneity gives
    G(z)^2 = C^2 (1+z^2)^d, degree 2d, all crossings of one level
    at once) is exact and needs no Newton, but at ten levels on two
    sides it would spend the whole win. The bracketed Newton above
    is the affordable route.
  - **The adaptive integrator does not pay for the kinks, which is
    why profiling the current code cannot find them.** Adaptive
    bisection fires 229 times in 6,171,845 subintervals at degree 5
    and 241 in 3,863,741 at degree 6, about 0.004%;
    `MAX_TRAP_LEVELS` is never reached in either degree; refinement
    converges in 2.48 / 2.36 halvings; all the subdivision in use
    is the `angles[]` array. The kink problem is created by going
    to a lean fixed rule, so only the prototype's error
    measurements expose it. Counting how often each u level is
    sampled does not expose it either: what matters is whether a
    crossing falls strictly inside an interval, which is the
    large-skew case above, not how much sample mass sits near it.
  - **Which corners are needed.** `ceil(u)` over 1.04e9 arguments
    at degree 5 occupies 2..11, with 80% of the mass at 5, 6 and 9;
    over 6.0e8 arguments at degree 6 it occupies 2..14, peaking at
    7 (37.6%) and 11 (28.1%). u <= 1 occurred 37 times at degree 5
    and never at degree 6, so on these inputs the one place rho
    fails to be C^1 is never reached and the corner list can start
    at u = 2. Worth rechecking on rsa110, the small input behind
    the plateau observation above: small N is where u can actually
    reach 1.
  - **The integrand is built for DE, and a fixed rule would not
    need most of it.** Both expensive pieces exist only because the
    DE abscissae approach an interval endpoint double
    exponentially, and those endpoints are the angles where F = 0.
    So `FUNC_EVAL` passes a sample as (base, off) instead of one
    abscissa; the callback keeps the angle split, computing one
    `cos`, one `sin` and then a Taylor series in h for
    (x0 + xh, y0 + yh) whenever |h| <= 0.1; and `eval_dpoly`
    evaluates the homogeneous form as a Taylor series about
    (x0, y0) so that x0 + xh is never formed at all. Its comment
    says exactly this.
  - **What that machinery costs statically.** At degree 6
    `eval_dpoly` does about 234 multiplies, 76 adds and 50 table
    stores, and touches two
    [MAX_POLY_DEGREE+1][MAX_POLY_DEGREE+1] stack arrays, 1296
    bytes, per call; at degree 5 about 156 multiplies. A plain
    homogeneous Horner is 12 multiplies and 6 adds at degree 6 and
    10 at degree 5, about 19x and 16x fewer. The degree 1 rational
    poly costs 4 multiplies, so essentially all of the measured
    297.5 cycles for the pair is the algebraic side.
  - **A fixed rule removes the reason for it.** Gauss-Legendre
    nodes sit at fixed interior fractions of the interval (n8 at
    +-0.1834, +-0.5255, +-0.7967, +-0.9603), so the nearest node is
    about 2% of the interval width from an endpoint and |F| there
    is nowhere near cancelling. The sample can then be a single
    angle rather than (base, off), cos and sin become one `sincos`,
    and `eval_dpoly` becomes Horner on (cos, sin) with
    xh = yh = 0. Accuracy is not the obstacle: the all-double
    reconstruction above already reproduces E to 3e-4, and
    wherever |F| is small enough to lose digits rho has saturated,
    so the error lands where the integrand is flat.
  - **Reparametrizing to get rid of the trig does not pay, and
    has already been tried.** Working the integrand natively in
    radial coordinates traded one set of trig functions for
    another: F along a ray is a trig polynomial in theta, and
    expanding it (as a Fourier sum, say) asks for cos(k theta) and
    sin(k theta) in place of one cos and one sin. The same holds
    for the one substitution that does remove trig entirely.
    Homogeneity gives F = cos^d(theta) G(tan theta), so with
    z = tan(theta) the rho argument is
    (log|G(z)| - (d/2) log(1+z^2) + root_score) / log(fb_limit)
    with measure dz / (1+z^2), and the nodes can be chosen in z
    with no trig anywhere - but that buys one log and one divide
    in place of one `sincos`, and needs two charts to keep |z|
    bounded across theta = pi/2. The measurement says not to
    bother either way: the whole cos/sin-Taylor-plus-arithmetic
    bucket is 168.6 of 545.4 cycles at degree 6, and that bucket
    also holds the skew multiplies, the two divides by
    log_rfb_limit / log_afb_limit and the indirect call, so the
    trig proper is only a part of that 31%. Take the single
    `sincos` because dropping the (base, off) split hands it over
    for free, not as an optimization in its own right. The cuts
    worth chasing are the evaluation count and `eval_dpoly`.
  - **The replacement was priced the same way, without writing
    it.** `-DMQ_HORNER2` adds a plain homogeneous Horner pair and
    `-DMQ_SINCOS2` one `sincos(r+h)` into the sink, so neither
    changes a single integrand value and the integration path is
    still bit-identical; the increment is what the simplified
    callback would pay. Against a matched baseline (which
    reproduces the earlier one to 0.9% / 0.3%): the Horner pair
    costs -2.7 / -10.2 cycles, that is nothing measurable at the
    1% run to run spread, where the `eval_dpoly` pair it replaces
    costs 214.9 / 297.5; one `sincos` costs 9.6 / 5.5. Both
    additions disappear into spare issue slots, while a second
    `eval_dpoly` pair does not, so the work really is there to be
    recovered.
  - **So the floor for a simplified callback is about 90 cycles**
    (Horner, one `sincos`, and the `dickman()` pair at 83.7 / 85.0,
    which is then most of what is left), against 448.5 / 545.4
    now: 4.8x / 6.0x per evaluation, or 1.8x / 2.1x if every bit of
    the surrounding arithmetic bucket is pessimistically kept.
    Combined with the corner-split rule's evaluation count, the
    integrand work behind one E goes from 227,300 / 320,095 cycles
    to about 56 x 90 = 5,100, call it 40-60x.
  - **Which makes the corner-angle budget the whole problem.** Two
    `find_poly_roots` cost 34,193 / 47,370 cycles per call, six to
    nine times the entire simplified integral. Even r1149's
    bracketed Newton needs counting: roughly ten occupied levels on
    two sides at a few steps each is of the order of 60 evaluations
    of |F|, which at the floor above is another ~5,000 cycles, so
    corner finding would about double the cost of an E and still
    leave 20-30x. Anything that costs a root find per level per
    side gives the whole thing back.

- **A corner-split fixed rule, built in C.** Gauss-Legendre on each
  piece of the root-angle partition, split further at the angles
  where a rho argument crosses a small integer, computed alongside
  the adaptive integral so the two can be compared on real
  survivors. In `../polysize-work/murphyq/gl` and its variants:
  `-DMQ_GL`, with `GL_HALF` 4 or 8 (8 or 16 nodes a piece),
  `GL_MAX_K` the highest corner level, `GL_NSUB` the reference's
  subdivision. Corners are detected from the node values already
  computed on the first pass and refined by Illinois-guarded false
  position, then the affected pieces are re-integrated. Measured
  over the `analyze_poly_murphy` calls inside `optimize_final` on
  size-optimized rsa155 hits, 53,000 to 106,000 calls per run.
  - **End-gap corners do not exist and were removed.** At a genuine
    zero, u falls only log(10)/log(fb_limit) = 0.149 per decade of
    distance, so starting from u = 9 at the nearest node, 2% of the
    interval away, the u = 1 crossing sits at relative distance
    5e-56, and at u = 11 at 2e-69. Not representable, and rho is
    flat across the whole reachable neighbourhood. The first
    version bisected toward them and spent 492 of its 634
    evaluations per call doing it; deleting that took the
    corner-split cost from 357 to 194 evaluations and the piece
    count from 20.9 to 11.1 with no change in accuracy.
  - This also corrects the mechanism behind the plateau above. It
    is not that rho saturates where |F| is small: u <= 1 is
    unreachable in practice (37 of 1.04e9 sampled arguments at
    degree 5, none at degree 6). It is that u varies so slowly with
    angle, 0.149 per decade, that rho(u) is broad across a whole
    interval. Same conclusion, and the difference is what makes the
    end-gap corners vanish.
  - **Corner depth matters far more than expected.** With 16 nodes
    a piece, k <= 3 is worth nothing at all - the error
    distribution is identical to splitting at the root angles only
    - while k <= 10 cuts the share of calls more than 1% out from
    6.57% to 1.81% and more than 10% out from 2.95% to 0.28%.
    Order and corners are both needed: at 8 nodes a piece with
    corners to k <= 6, 17% of calls are still more than 1% out.
  - **The bad tail is the minimizer's junk, not the rule.**
    Splitting the error by the size of the integral, the bottom
    1.5% of calls carry all of it (18% of them more than 10% out),
    while the top 98.5% have no call more than 10% out and 0.50%
    more than 1% out. That is the same population difference that
    separates these numbers from the python study above, which
    scored survivors rather than every minimizer step.
  - **The adaptive integrator is not the accurate one on the
    tail.** Against a deliberately over-resolved reference (each
    root interval cut into 32 equal pieces, 16 nodes each), the
    adaptive integral is typically good to 3e-4 - 90.7% of calls
    land in 0.01-0.1% - but is more than 10% out on 0.55% of calls,
    worst 45.4%. The corner-split rule is typically 3e-3 (86.4% in
    0.1-1%) yet more than 10% out on only 0.32%, worst 18.7%. So
    `SIZE_EPS` = 1e-6 is nowhere near achieved by the code as it
    stands, the real bar for a replacement is about 3e-4 typical,
    and on the extreme tail the fixed rule is already the better
    of the two.
  - **Cost is where it does not yet match.** 295.9 evaluations per
    call against the adaptive 507 is 1.7x, not the 9x of the python
    prototype, because 16 nodes a piece are needed and 8 are not
    enough. The reason looks structural: corners are detected from
    the quadrature nodes themselves, so a coarse rule finds too few
    of them to justify being coarse. Predicting the corner angles
    before the nodes are chosen, rather than detecting them after,
    is the next thing to try.
  - **Predicting the corners first was tried, and it loses.** A
    prediction pass scans u on sample points that are fixed
    fractions of the interval, brackets the integer crossings and
    refines them, all before a node is placed (`gl_predict`,
    `-DGL_SCAN`, `-DGL_SCAN_ENDS`). Placement matters a lot: a
    uniform interior scan at 0.1 .. 0.9 of the interval finds only
    0.66 corners a call, because it never looks at the outer tenth
    where most of them are, and 57% of calls then come out more
    than 1% off. Moving the scan to endpoint-clustered positions
    reaching 0.0053 and 0.9801 lifts that to 2.33 corners a call
    and fixes the accuracy, but by then the scan costs 93
    evaluations a call on its own. Against the same 512-node
    reference, on one rsa155 hit (52,867 calls, the adaptive error
    identical across builds as a check):

    | | evals | pieces | >10% | >1% | worst |
    |---|---|---|---|---|---|
    | adaptive `integrate_run` | 507 | 5.8 | 0.55% | 2.38% | 45.4% |
    | corner split, detect at nodes | 295.9 | 11.62 | 0.32% | 1.57% | 18.7% |
    | corner split, predict first | 230.5 | 8.15 | 0.98% | 1.72% | 17.1% |

    Predicting first costs more and is no better. The reason is
    structural and worth stating, because it looks like the
    opposite is true: finding the corners needs about 16 well
    placed samples per interval however it is done, and the
    quadrature nodes already are such a sample set. Decoupling the
    two just pays for a second one. So detection at the nodes is
    the efficient arrangement, not a limitation of it, and 8 nodes
    a piece cannot be made to work - not because 8 nodes integrate
    badly, but because 8 samples cannot find the corners.
  - **Where this leaves it.** The corner-split rule at 16 nodes and
    k <= 10 needs 295.9 evaluations against the adaptive 507, so
    1.7x, and it is the more accurate of the two on this
    population: better at every band and a worst case of 18.7%
    against 45.4%. That is a real win, and with the 4.8x / 6.0x per
    evaluation floor from dropping the (base, off) split it
    compounds to something like 11-14x on the integral. But it is
    not the 9x in evaluations alone that the python prototype
    reached at 56, and neither corner-finding method tried here
    gets near that count. Either the prototype found its corners by
    a third route, or its 7 pieces came from inputs with fewer root
    angles than rsa155's 5.8. Worth settling before more tuning,
    since the prototype is gone and only its numbers survive.
  - **The third route, bracketing by the roots of f', was built
    too, and it also loses.** By Rolle there is one real root of f'
    between consecutive real roots of f, so those roots cut the
    range into stretches on which |f| is monotone and every u = k
    crossing has a known bracket; u is then evaluated only at the
    stretch ends rather than on a grid (`gl_fprime_angles`, and
    `gl_predict` rewritten around it). The cheap half works exactly
    as advertised: finding the brackets costs 13.2 evaluations a
    call against the scan's 93, and it finds more corners, 7.29
    against 5.82. The quadrature that results is still worse.
    Against the same 512-node reference on the same 52,867 calls:

    ACCURACY COLUMNS SUPERSEDED - defective oracle, see
    "the oracle was wrong" below. Cost columns stand.

    | | total evals | pieces | >10% | >1% | worst |
    |---|---|---|---|---|---|
    | adaptive `integrate_run` | 507 | 5.8 | 0.55% | 2.38% | 45.4% |
    | detect at nodes, n16 | 295.9 | 11.62 | 0.32% | 1.57% | 18.7% |
    | f' brackets, n16 | 259.1 | 13.11 | 2.83% | 4.90% | 36.6% |
    | f' brackets, n8 | 154.2 | 13.11 | 3.79% | 6.75% | 37.2% |

  - **It is not the root finder failing to converge.** That was the
    obvious suspect, since an f' bracket is about sixteen times
    wider than the gap between adjacent nodes and false position
    across a wide bracket stagnates - and the refinement was indeed
    sitting on its 5-iteration cap, 4.97 evaluations a corner
    against 2.89 for node detection. But raising the cap to 20
    moves the error by 0.03 of a percentage point (3.79% to 3.82%
    above 10%), and 40 iterations gives bit-identical results to
    20, so the corners converge by about 8.8 iterations and more
    iterating changes nothing. The corners are being found
    accurately; the set of them simply integrates worse than the
    set node detection finds.
  - The likely reason is that the f' bracket is only approximate
    for this purpose. Along a ray log|F| = log|a_d| +
    d log|s_y sin(theta)| + log|f(w)| with w = (s_x/s_y) cot(theta),
    so the roots of f' bracket the extrema of |f(w)|, not of
    u(theta): the d log|sin(theta)| term shifts them, u is not
    actually monotone on a stretch, and the one-crossing-per-level
    assumption picks up the wrong crossing where it fails. Node
    detection makes no monotonicity assumption at all - it brackets
    between adjacent samples - which is why its corner set is
    better placed despite being smaller.
  - **The union diagnostic settles it: the f' corners are useless,
    not harmful.** One source, three builds selected by
    `-DGL_CORNERS_NODES`, `-DGL_CORNERS_FPRIME`, `-DGL_CORNERS_BOTH`,
    so quadrature, refinement, reference and population are
    identical and only the corner set differs:

    | corner set | total evals | pieces | corners | >10% | >1% | worst |
    |---|---|---|---|---|---|---|
    | nodes only | 295.9 | 11.62 | 5.82 | 0.32% | 1.57% | 18.7% |
    | f' only | 259.1 | 13.11 | 7.29 | 2.83% | 4.90% | 36.6% |
    | union | 461.9 | 18.92 | 13.12 | 0.37% | 1.75% | 18.7% |

    Adding the f' corners on top of the node corners changes
    nothing - the worst case is identical to the third digit and
    the bands move by less than a fifth of a point, in the wrong
    direction - while costing 7.3 more corners, 7.3 more pieces and
    166 more evaluations, which is most of the adaptive rule's
    whole budget. The two sets are also disjoint: 5.82 plus
    7.29 is 13.12 corners and 18.92 pieces, so no f' corner landed
    within 1e-13 of a node corner. The f' route therefore finds
    genuine kinks that do not matter and misses the ones that do,
    which is what the approximate bracket predicts.
  - **So the best configuration found is detection at the nodes,
    n16, k <= 10:** 295.9 evaluations against the adaptive 507,
    1.7x, and better than the integrator it would replace at every
    band (0.32% against 0.55% out past 10%, 1.57% against 2.38%
    past 1%, worst 18.7% against 45.4%). The adaptive rule stays
    the more accurate of the two in the bulk - 4.8% of its calls
    land outside 0.1% where the fixed rule has 88% - which is fine
    for ranking but is the thing to check before swapping it in.
    None of the three corner-finding routes reaches the prototype's
    56 evaluations, and with the corner set now shown to be
    saturated, the remaining explanation is in `laplace_e.py`
    itself: either a fourth route or, as its 7 pieces at 8 nodes
    suggests, a count that never included the pieces the corners
    add.
  - **Two things that were checked and are not worth doing.**
    - *Factoring the rational side out of the integral.* The
      rational polynomial is linear, so along a ray
      F_r = c1 sx cos(theta) + c0 sy sin(theta) is a single
      sinusoid: log|F_r| = log R + log|sin(theta + phi)|, and
      rho(u_r) is one curve with only two parameters. Tempting,
      because if it were near flat where the integrand has mass it
      would come out of the integral and take one `eval_dpoly`,
      one `log` and one `dickman` a node with it. It is not flat.
      Measured on the corner partition with weight rho(u_a)
      (`-DMQ_RHOR`, 52,867 calls): the mass-weighted relative
      spread of rho(u_r) exceeds 100% on every single call, the
      unweighted max/min across nodes is 10x to 100x on 96.2% of
      calls and 100x to 1000x on the rest, and replacing rho(u_r)
      by its value at the angle carrying the most mass is more than
      10% wrong on 95.6% of calls, worst 146%. The sinusoid is the
      reason rather than an escape: |sin| sweeps from 1 to 0 across
      the range, and since u moves 0.149 per decade, that is still
      one to two whole units of u, which is one to two decades of
      rho.
    - One by-product is worth keeping: u_r itself is nearly the
      same for every candidate, 5.0 to a half unit on 97.7% of
      calls. That is set by the input size and the skew, not by the
      polynomial, so it is no use for ranking, but the rational
      side's scale is predictable if anything ever needs it.
    - *Building rho(F) as a series and integrating the terms
      symbolically.* On a unit interval rho is a power series in
      the fractional part - which is what `dickman.c` already
      stores - so rho(u) is a polynomial in log|F| of degree 19 to
      24 at `DICKMAN_ACCURACY` = 1e-8, or 10 to 14 at the 3e-4
      that actually matters. Expanding log|F| = const +
      d log|s_y sin(theta)| + sum_k log|w - r_k| gives d+1
      theta-dependent log atoms, so the i-th power carries
      C(i+d+1, d+1) multinomial terms and the product
      rho(u_r) rho(u_a) needs every (i, j) pair. At 3e-4 and degree
      6 that is 2.2e8 elementary integrals per piece, each a
      multiple polylogarithm of weight up to 29 in d+1 letters
      after z = cot(theta); at 1e-8 it is 3.1e10 at weight up to
      49. Over the 11.6 pieces of one corner partition that is
      about 2.5e9 polylogarithmic integrals to replace 507
      evaluations of a cosine, two Horners and two table lookups.
      The series is also defined per unit interval of u, so it
      needs the domain split exactly where u crosses an integer: it
      does not avoid the corner problem, it requires it first.
  - **Correction: every corner-split total above had been 93.1
    evaluations a call too low, and these are the fixed ones.**
    `gl_run` makes two independent passes. The first integrates the
    root intervals and is what node detection reads its bracketing
    samples from, 93.1 evaluations a call; the second integrates
    every piece of the corner-split partition from scratch, 186.0.
    The reported total was only the second pass plus refinement, so
    detection at the nodes is 295.9 and not 202.8, and 1.7x the
    adaptive rule rather than 2.5x. The accuracy figures are
    unaffected - they always came from the second pass. This also
    moves the comparison between the two corner finders, because
    the f' route needs no samples and so no first pass: it is
    actually the *cheaper* of the two, 259.1 against 295.9, and
    node detection's advantage over it is entirely accuracy, nine
    times better for 14% more work. Counting only what each method
    requires:

    ACCURACY COLUMNS SUPERSEDED - defective oracle, see
    "the oracle was wrong" below. Cost columns stand.

    | corner set | detect | brkt | refine | quad | total | vs adaptive |
    |---|---|---|---|---|---|---|
    | nodes only | 93.1 | - | 16.8 | 186.0 | 295.9 | 1.71x |
    | f' only | - | 13.2 | 36.2 | 209.8 | 259.1 | 1.96x |
    | union | 93.1 | 13.2 | 53.0 | 302.7 | 461.9 | 1.10x |

  - The obvious way to win most of it back is to stop throwing the
    first pass away. An interval that gets no corner is already
    integrated correctly by the first pass - `root_total`
    accumulates exactly that - so only split intervals need
    redoing. The second pass currently re-integrates all 11.63
    pieces regardless. With 5.82 intervals and 5.83 corners, how
    much that saves depends on how the corners distribute across
    intervals, which is not instrumented yet; the ceiling is the
    16 evaluations per unsplit interval.
  - **Done, and it is free: 295.9 evaluations a call to 248.9,
    1.7x the adaptive rule to 2.0x.** `gl_run` now makes one pass
    per root interval instead of two over the whole range: the
    interval's own GL estimate first, since it is both the
    reference value and the source of the samples detection
    brackets between, then a split only where corners were found.
    An interval with no corner adds the estimate already in hand.
    This is waste removal rather than an approximation - for an
    unsplit interval the first pass used the same nodes, weights
    and order that re-integrating would - and the accuracy is
    unchanged to every digit reported, 0.32% past 10%, 1.56% past
    1%, worst 18.7%. The final quadrature falls from 186.0
    evaluations a call to 139.0, and the 47.0 saved is exactly the
    2.94 intervals a call that carry no corner, at 16 evaluations
    each. That is 50.5% of the 5.82 intervals, so the corners
    cluster into half the intervals rather than spreading one
    apiece, which is why there was anything to recover.
  - **Reuse helps the two corner finders very unequally, and that
    settles the choice between them.** f' detection puts 7.26
    corners into the same 5.82 intervals, so it leaves only 1.05 of
    them unsplit, 18.0%, against node detection's 2.94 and 50.5%.
    Reuse is therefore nearly worthless to it, and since f' needs
    no samples it has two coherent configurations rather than one:
    keep the first pass to enable what reuse there is, or drop it
    and integrate every piece. Dropping it is the better of the
    two. All of this against the same 512-node reference, 53,134
    calls:

    ACCURACY COLUMNS SUPERSEDED - defective oracle, see
    "the oracle was wrong" below. Cost columns stand.

    | variant | detect | brkt | refine | quad | total | vs adaptive | >10% | worst |
    |---|---|---|---|---|---|---|---|---|
    | adaptive `integrate_run` | - | - | - | 507.0 | 507.0 | 1.00x | 0.55% | 45.4% |
    | nodes, reuse (pass required) | 93.1 | - | 16.8 | 139.0 | 248.9 | 2.04x | 0.32% | 18.7% |
    | f', keep pass + reuse | 93.1 | 13.1 | 36.0 | 192.4 | 334.6 | 1.52x | 2.81% | 36.6% |
    | f', drop pass, no reuse | - | 13.1 | 36.0 | 209.2 | 258.3 | 1.96x | 2.81% | 36.6% |
    | union, reuse | 93.1 | 13.1 | 52.8 | 286.5 | 445.5 | 1.14x | 0.37% | 18.7% |

    So detection at the nodes is now both the cheaper route, 248.9
    against 258.3, and the nine times more accurate one. Note what
    happened to the argument on the way: before reuse, f' was
    genuinely the cheaper of the two, and it was cheaper only
    because node detection was paying for a pass it did not have to
    waste. The conclusion came back to where it started, but the
    reason for it changed twice.
  - A trap to avoid when costing f': it is not legitimate to
    subtract the first pass and keep the reuse saving. Without the
    pass there is no stored estimate to reuse, so the quadrature
    has to cover all 13.07 pieces instead of 12.02, which is the
    209.2 in the table rather than 192.4.
  - **Dropping the (base, off) split, measured in cycles rather
    than evaluations: 4.75x end to end at degree 5.** `gl_eval`
    was already passing xh = yh = 0, so it never used the split,
    but it still paid `eval_dpoly` to build the whole Taylor table
    to compute with zeros. `gl_homog` replaces it with homogeneous
    Horner in x carrying the powers of y, unrolled per degree: 17
    multiplies and 6 adds at degree 6 against about 234 multiplies,
    76 adds and two 9x9 stack arrays. Both paths timed with
    `read_clock` in the same binary over the same 53,134 calls,
    reference and instrumentation excluded:

    ACCURACY COLUMNS SUPERSEDED - defective oracle, see
    "the oracle was wrong" below. Cost columns stand.

    | | cycles a call | per eval | evals | >10% | worst |
    |---|---|---|---|---|---|
    | adaptive `integrate_run` | 231,758 | 457.1 | 507.0 | 0.55% | 45.4% |
    | GL, `eval_dpoly` | 100,993 | 405.7 | 248.9 | 0.32% | 18.7% |
    | GL, degree Horner | 48,750 | 195.8 | 248.9 | 0.32% | 18.7% |

    The accuracy is identical in all three bands and in the worst
    case, so Horner costs nothing in precision even on the pieces
    next to a root, which was the risk worth checking.
  - **Correction to the projection in these notes: it was 12x to
    15x, and the truth is 4.75x.** The error was in reading the
    probes, not in the probes. They said `eval_dpoly` was 214.9 of
    448.5 cycles an evaluation, so removing it leaves 233.6, a
    1.92x per-evaluation gain; the measurement came in at 2.07x,
    marginally better than predicted. The "4.8x and 6.0x
    per-evaluation floor" recorded earlier came from dividing 448.5
    by a 90-cycle floor that assumed the 155 cycles of trig and
    arithmetic would go away with the Taylor table. They do not:
    the DE rule's cos/sin Taylor machinery collapses to one
    `sincos`, but the arithmetic around it stays. 2.07x on the
    evaluation times 2.04x fewer evaluations is the 4.75x measured.
    What remains of the 195.8 is the two `dickman` calls at about
    84, the `sincos`, two `log`s, and `gl_run`'s own sorting,
    refinement and loop overhead amortized over the evaluations.
  - Two honest limits on that number. `gl_compare` runs after
    `integrate_run` on the same data, so the GL path is timed with
    the Dickman tables and the coefficients already warm while the
    adaptive path paid to pull some of them in; 4.75x is therefore
    an upper bound on what a standalone implementation would see.
    And `gl_run` was calling `gl_fprime_angles`, a full root-find,
    once a call even in node-detection mode which never uses it;
    that is now guarded out. It never appeared in an evaluation
    count, but it was inside the cycle timer and would have
    inflated the baseline.
  - On the suggestion of degree-specific callbacks that call rho
    independently: the second half was already true and is worth
    no further work, since `gl_eval` has always computed its own
    u for each side and called `dickman` twice. Degree
    specialization on the rational side only collapses degree 1 to
    `c[1] x + c[0] y`. The sinusoid identity from the rho(u_r)
    study buys nothing here either: writing F_r as R sin(theta +
    phi) saves the two multiplies of the linear form but needs
    sin(theta) cos(phi) + cos(theta) sin(phi) to avoid a second
    trig call, which is two multiplies and an add. The elegant form
    and the dumb one cost the same.
  - **At degree 6 the speedup is larger, 6.62x, and the
    per-evaluation cost has stopped depending on degree.** rsa240,
    45,066 calls: adaptive 303,922 cycles a call at 517.8 an
    evaluation, GL with `eval_dpoly` 119,033 at 513.2, GL with
    degree Horner 45,929 at 198.0. So Horner is worth 2.59x here
    against 2.07x at degree 5, which the probes did predict this
    time - `eval_dpoly` was the larger share at degree 6, 54.5%
    against 47.9%. The number worth keeping is 198.0 against degree
    5's 195.8: once the Taylor table is gone, what remains is two
    `dickman` calls, one `sincos` and two `log`s, none of which
    care about degree, and Horner's three extra multiplies
    disappear into them. The win grows with degree only because
    `eval_dpoly` was what scaled.
  - **But the degree-6 accuracy comparison is invalid, and the
    reference is the suspect, not the fixed rule.** `err_ad_ref`,
    which is the adaptive integrator against the 512-node
    reference and does not involve the fixed rule at all, is more
    than 10% off on 7.77% of calls where degree 5 gives 0.55%.
    Whatever is wrong is wrong upstream of the comparison, so the
    GL figures at degree 6 (11.24% past 10%, 13.84% past 1%)
    cannot be read as a quadrature failure yet.
  - The likely cause was predictable from the histograms already
    in these notes. Degree 6 puts u between 2 and 14 with 28% of
    its mass at k = 11, and `GL_MAX_K` is 10, so corners above 10
    are never looked for. The partition shows it: 4.55 corners a
    call against degree 5's 5.83, fewer despite a wider u range and
    more root intervals, 6.93 against 5.82. `gl_reference`
    compounds it by splitting each root interval into 32 uniform
    sub-pieces with no corner handling at all - Gauss-Legendre
    converges slowly across a kink, so 512 uniform nodes need not
    resolve what the partition ignores, which would damage the
    reference and the adaptive comparison together, as observed.
  - So before any degree-6 accuracy claim: raise `GL_MAX_K` above
    the top of the degree-6 u range, and make `gl_reference` split
    at corners instead of uniformly so it is no longer the weakest
    link. Everything tuned so far - 5.82 intervals, 5.83 corners,
    50.5% unsplit, k <= 10, n16 - came from one degree-5 input.
  - The unrolled arms were checked against direct summation
    independently, 200,000 random coefficient sets a degree: worst
    relative disagreement 0 at degree 1, 2.7e-12 at degree 5,
    1.4e-11 at degree 6, no worse than the generic loop, the
    residual being cancellation in the `pow`-based reference sum.
    This mattered because a bug in the unrolled degree-6 arm would
    not show up in `err_gl_ref` at all: `gl_reference` also goes
    through `gl_eval`, so both sides of that statistic would share
    the bug, and only `err_ad_ref` has the two polynomial
    evaluators on opposite sides.

### The oracle was wrong, and it was flattering the fixed rule

  - **Every accuracy number recorded above is against a defective
    reference, and the corrected picture reverses the conclusion:
    the adaptive integrator is exact to measurement and the fixed
    rule is far worse than reported.** The cost and cycle results
    are unaffected - they never depended on the reference.

    | | degree 5 | degree 6 |
    |---|---|---|
    | oracle vs itself at 2x | >1% 0.00%, worst 0.123% | >1% 0.00%, worst 0.808% |
    | adaptive `integrate_run` | >10% 0.00%, >1% 0.00%, worst 0.2% | >10% 0.00%, >1% 0.00%, worst 0.9% |
    | fixed rule, corner split | >10% 0.35%, >1% 2.08%, worst 40.7% | >10% 8.07%, >1% 9.63%, worst 25.8% |

  - **What was wrong with it.** `gl_reference` over-resolved
    uniformly inside whole root intervals, so it never split at
    corners at all; splitting it at corners helped but left it
    sharing `gl_detect_nodes` with the rule under test, and a
    reference that inherits the detector inherits the blind spot.
    It left the same kinks inside its own pieces and converged to
    the same wrong answer, which is why it agreed with the rule and
    disagreed with `integrate_run`. `gl_oracle_corners` now scans u
    on a 256-point uniform grid per root interval and brackets
    every crossing itself, sampling at cell midpoints because u
    goes to -infinity at a root angle. Corners nearer a root than
    half a cell are unreachable and provably irrelevant, since u
    falls only log(10)/log(fb) per decade.
  - **Proof that the new one is sound, and that the old one was
    not.** The oracle is computed at 32 and 64 subdivisions a piece
    and compared with itself: 0.00% of calls past 1% at both
    degrees, worst 0.123% and 0.808%. The previous oracle, with
    corner splitting but shared detection, was 2.85% past 1% at
    degree 6 and worst 4.69% at degree 5. No accuracy claim is
    worth anything without this check, and it should have been the
    first thing built.
  - **`integrate_run` is accurate to the limit of what can be
    measured here.** Worst error 0.2% at degree 5 and 0.9% at
    degree 6, against an oracle whose own worst is 0.123% and
    0.808%: the two are indistinguishable. So the earlier readings
    of 0.55% and 7.77% of calls past 10% were artifacts, the
    adaptive rule has no accuracy problem at either degree, and
    `MAX_TRAP_LEVELS` never being reached is headroom rather than a
    limit.
  - **The fixed rule manufactures corners rather than missing
    them**, which was the opposite of the prediction. The fine grid
    finds 3.82 a call at degree 5 where the rule finds 5.83, and
    3.04 against 4.96 at degree 6: the rule reports about 55% more
    corners than exist. `gl_detect_nodes` loops the levels inside
    each node gap with no dedup beyond `gl_run`'s 1e-13 piece-width
    test, so a level lying near a node value is reported from both
    adjacent gaps, and the 5-iteration refinement cap then places
    each copy imprecisely. A boundary placed near a kink instead of
    on it is worse than no boundary, because the kink lands just
    inside a piece where the Gauss nodes are sparsest - which fits
    the measured accuracy far better than a missed-kink theory.
  - Note also that the earlier finding that refinement iterations
    do not matter - 5 against 20 against 40 changing nothing - was
    itself measured against the defective oracle and has to be
    redone.
  - **Where this leaves the trade.** The 4.75x at degree 5 and
    6.62x at degree 6 are real, but they currently buy a rule 40%
    wrong at worst at degree 5 and past 10% on 8% of degree-6
    calls, against an integrator that is exact to measurement.
    Murphy E differences between competing polynomials run to a few
    percent, so that is not yet a usable trade. The per-evaluation
    half of the win cannot be moved to the adaptive rule instead:
    `eval_dpoly` exists because the DE rule samples arbitrarily
    close to F = 0 and must never form x0 + xh, and Horner forms
    it, so 2.07x and 2.59x are available only to a rule that places
    its own nodes.
  - **Both of those were tried and both are null, which kills the
    corner explanation outright.** Deduplicating corners and
    tightening their placement - 5 iterations at |u - k| < 1e-4
    raised to 40 at 1e-10 - leave the accuracy bit-identical at
    both degrees:

    | degree 5 | corners | dedup | evals | >10% | >1% | worst |
    |---|---|---|---|---|---|---|
    | baseline, iters 5, ftol 1e-4 | 5.83 | 0.00 | 248.9 | 0.35% | 2.08% | 40.7% |
    | iters 40, ftol 1e-10 | 5.83 | 0.00 | 262.3 | 0.35% | 2.08% | 40.7% |
    | dedup only | 5.83 | 0.02 | 248.9 | 0.35% | 2.08% | 40.7% |
    | all three | 5.83 | 0.02 | 262.3 | 0.35% | 2.08% | 40.7% |

    Dedup removes 0.01 to 0.02 corners a call, so the duplicates
    hypothesized to explain the rule's 5.83 against the oracle's
    3.82 do not exist - as the measure-zero argument said they
    should not, since a shared node has to sit exactly on k for
    both gaps to report it. The corners are genuine and already
    well placed.
  - **So the error was never about corners, and corner splitting
    was the wrong idea from the start.** The only remaining
    difference between the rule and the converged oracle is
    resolution: the oracle puts 32 to 64 subdivisions of 16 nodes
    inside each piece against the rule's 16 nodes total. That is
    what closes the gap and nothing about corner placement does.
    It also agrees with the rho(u_r) study, which found the
    integrand swinging one to three decades inside a single root
    interval - no fixed 16-point rule tracks that however the
    pieces are cut. The kinks are real but they were never the
    dominant error.

### Adaptive Gauss-Kronrod, which is the thing that works

  - **G7/K15 with adaptive bisection matches the DE rule's accuracy
    exactly and is 1.45x faster at degree 5, 1.28x at degree 6.**
    The 7-point Gauss rule is nested in the 15-point Kronrod rule
    and shares its nodes, so |K15 - G7| is an error estimate for
    free, and subdivision goes wherever the error is. No corner
    detection of any kind: no `gl_detect_nodes`, no refinement, no
    dedup, no `GL_MAX_K`. The root angles stay as the initial
    breakpoints, since log|F| goes to -infinity there and
    `analyze_poly_murphy` computes them anyway.

    | degree 5 | evals | pieces | cyc/call | >1% | >0.1% | worst |
    |---|---|---|---|---|---|---|
    | adaptive DE | 507.0 | - | 234,965 | 0.00% | 0.11% | 0.16% |
    | corner-split fixed | 248.9 | 5.83 | - | 2.08% | 91.17% | 40.67% |
    | GK, tol 1e-3 | 753.6 | 28.03 | 162,287 | 0.00% | 0.04% | 0.13% |
    | GK, tol 1e-4 | 1644.0 | 57.71 | 349,248 | 0.00% | 0.07% | 0.14% |

    | degree 6 | evals | pieces | cyc/call | >1% | >0.1% | worst |
    |---|---|---|---|---|---|---|
    | adaptive DE | 586.9 | - | 303,497 | 0.00% | 0.12% | 0.85% |
    | corner-split fixed | 241.9 | 4.96 | - | 9.63% | 99.97% | 25.81% |
    | GK, tol 1e-3 | 1129.3 | 41.11 | 237,015 | 0.00% | 0.09% | 0.82% |

    GK's worst error, 0.13% and 0.82%, sits on the oracle's own
    floor of 0.123% and 0.808%: it is as accurate as the oracle can
    measure, exactly like DE.
  - **At tol 1e-3 the speedup is all callback; at a tolerance
    anyone needs it is both.** At 1e-3 GK uses more evaluations
    than DE, 753.6 against 507 at degree 5, and still wins because
    each costs about 196 cycles instead of 457 to 518. At 1e-2 it
    uses 143.1 against 507, so 3.5x fewer and 2.3x cheaper each.
    DE's 507 evaluations were buying precision far past anything
    ranking needs and it has no dial to stop: `SIZE_EPS` is 1e-6
    and it converges in 2.4 refinement levels regardless. And
    the cheap callback is only available to a rule that does not
    sample near a root: GK bisects three or four levels deep, so
    its smallest piece is about a sixteenth of an interval, nowhere
    near the 1e-8 relative distance where cancellation in Horner
    starts to matter. DE's exponential clustering is what forces
    `eval_dpoly` on it. That is why the 2x callback win could not
    simply be handed to the existing integrator.
  - **It also settles the resolution question independently.** GK
    decides for itself that it needs 28.03 pieces at degree 5 and
    41.11 at degree 6, about 420 and 620 nodes. The corner-split
    rule offered 11.6 pieces and 186 nodes, so it was never going
    to be enough however the boundaries were placed - which is what
    the null dedup and placement experiments were saying.
  - Tightening the tolerance is waste: at 1e-4 and 1e-5 the cost
    roughly doubles and the accuracy does not move, being already
    at the oracle's floor, and at degree 6 both saturate the
    64-piece cap. 1e-3 is the operating point, and even there the
    realized error is far inside the request, 99.96% of degree-5
    calls landing within 0.1%. Whether a looser tolerance buys more
    is the open question, since ranking plausibly tolerates about
    1%.
  - **The tolerance sweep, and the answer: tol = 1e-2, which is
    7.24x at degree 5 and 5.98x at degree 6 with nothing past 1%
    error.**

    | degree 5 | evals | pieces | cyc/call | vs DE | >1% | worst |
    |---|---|---|---|---|---|---|
    | adaptive DE | 507 | - | 233,053 | 1.00x | 0.00% | 0.16% |
    | GK tol 3e-2 | 104.0 | 6.38 | 23,763 | 9.81x | 0.00% | 0.90% |
    | GK tol 1e-2 | 143.1 | 7.68 | 32,172 | 7.24x | 0.00% | 0.27% |
    | GK tol 3e-3 | 366.5 | 15.12 | 80,469 | 2.90x | 0.00% | 0.10% |
    | GK tol 1e-3 | 753.6 | 28.03 | 162,287 | 1.44x | 0.00% | 0.13% |

    | degree 6 | evals | pieces | cyc/call | vs DE | >1% | worst |
    |---|---|---|---|---|---|---|
    | adaptive DE | 587 | - | 301,601 | 1.00x | 0.00% | 0.85% |
    | GK tol 3e-2 | 165.5 | 8.98 | 38,130 | 7.91x | 0.66% | 14.62% |
    | GK tol 1e-2 | 221.4 | 10.84 | 50,461 | 5.98x | 0.00% | 0.62% |
    | GK tol 3e-3 | 605.8 | 23.66 | 132,772 | 2.27x | 0.00% | 0.77% |
    | GK tol 1e-3 | 1129.3 | 41.11 | 237,015 | 1.27x | 0.00% | 0.82% |

    At degree 6, tol 1e-2 is more accurate than DE itself, 0.62%
    worst against 0.85%, and both are on the oracle's 0.808% floor,
    so neither is distinguishable from exact. 3e-2 is where it
    breaks: degree 6 goes to 14.62% worst with 0.66% of calls past
    1%, while degree 5 survives it - exactly the sort of
    single-input tuning that produced the superseded tables above,
    so 1e-2 is the setting to take.
  - For the record, this beats the corner-split rule's headline
    4.75x and 6.62x, and does it at DE's accuracy rather than at
    40% worst-case error. The month of corner work was answering
    the wrong question: the kinks were real but never the dominant
    error, and an error estimate finds the resolution it needs
    without being told where the trouble is.
  - **The translated-root path was already carrying most of the
    load, and GK holds up on it.** 82.2% of Murphy E calls at
    degree 5 and 73.1% at degree 6 arrive with a nonzero
    `root_shift`, spanning 1e0 to 1e7 and peaking at 1e5 and 1e7,
    so every measurement above already included it. GK gives 7.15x
    with worst error 0.27% at degree 5 and 5.96x with 0.62% at
    degree 6, nothing past 1% - the same as the unshifted figures
    to within timing noise.
  - `optimize_final` is reached from `root_sieve.c:358`, so it is
    part of root optimization, not size optimization. Its
    `minimize(best, 2, 1e-5, 40, ...)` over translation and skew is
    what calls Murphy E 264 and 224 times per root-find, which is
    the reuse factor r1149's hoist was built to exploit.

### What any of this is worth end to end

  - **`-nps` performs no numerical integration at all.** Despite
    the name, `analyze_poly_size` is never called during size
    optimization: its only callers are `optimize_final_core`
    (`optimize.c:376`, once per candidate, just after the minimize
    loop) and `analyze_poly` in `polyutil.c` for final scoring.
    Size optimization minimizes a norm, which is algebraic. So
    none of this work speeds up `-nps` by one cycle.
  - **The size score is 0.11% of integration time at degree 5 and
    0.14% at degree 6**, and should be left exactly as it is:

    | | calls | cyc/call | evals/call | share |
    |---|---|---|---|---|
    | degree 5, Murphy E | 53,134 | 247,562 | 517.4 | 99.89% |
    | degree 5, size score | 201 | 74,312 | 699.1 | 0.11% |
    | degree 6, Murphy E | 45,066 | 318,605 | 541.5 | 99.86% |
    | degree 6, size score | 201 | 101,796 | 846.0 | 0.14% |

    It is dearer per call than Murphy E, 699 and 846 evaluations
    against 517 and 542, which it earns honestly: its integrand
    really does have the |x - r|^(-2/d) singularity DE is built
    for. There are simply 264 and 224 times fewer of them.
    `sizecalls` 201 against `optcalls` 200 is the one extra call
    from `polyutil.c`, outside the loop.
  - **So two adaptive integrators with two callbacks is the right
    end state, and the split falls where it matters.** DE with the
    `(base, off)` Taylor callback keeps the superelliptic size
    integral, whose endpoint singularities need it; GK with a
    single-angle Horner callback takes Murphy E, which never
    needed either. `common/integrate.c` needs no change, the size
    path is untouched, and GK is about 100 self-contained lines.
  - **`optimize_final` is 74.4% of `-npr` wall time at degree 5 and
    58.6% at degree 6**, measured with `clock_gettime` rather than
    cycles. Dividing Murphy E's cycles by that time implies 3.15
    and 3.13 GHz against this box's 3.187 GHz TSC - the i9-12900K
    clocks the TSC at base frequency - so Murphy E is 98.8% and
    98.2% of `optimize_final`. The chain is measured, not assumed:
    Murphy E is 98% of `optimize_final`, which is 74.4% and 58.6%
    of the stage.
  - **End to end, `-npr` falls from 5.03s to 1.81s at degree 5,
    2.78x, and from 7.14s to 3.66s at degree 6, 1.95x.** Both are
    floors: the denominator includes msieve's startup over only 200
    candidates, so the share rises with candidate count and the
    gain approaches the full 7.15x and 5.96x. Instrumentation
    inflated the share by only 1.6 and 2.7 points, so the
    `-DMQ_COUNT` figures were not materially wrong.
  - A convention worth keeping, learned twice the hard way: when
    editing a `printf`, count the format specifiers against the
    arguments. Extra arguments draw no warning and the new counters
    simply never print, which looks exactly like a counter that
    stayed at zero.
  - **The r1149 hoist, measured.** Worth recording because it is
    large: 53,134 Murphy calls now come from 201 root-find calls, a
    reuse factor of 264x, and `find_poly_roots` has gone from 13.5%
    of `analyze_poly_murphy` to 0.06% of it, at 34,710 cycles a
    find. `integrate_run` is now 100.0% of the time to the quoted
    precision, 229,410 cycles a call. So there is nothing left in
    this function except the integral, and the figures above are
    the whole target.

### Implementing it (r1149 working copy)

  - **GK went into `common/integrate.c` as a second
    `integrator_type`, not into `size_score.c`.** The note above
    that "`common/integrate.c` needs no change" was about the DE
    rule needing no change, and as a statement about where the
    code belongs it was wrong. The file was already built for
    this: `enum integrator_type` existed with one member, and
    `integrate_init`/`_free`/`_run` already dispatched on it.
    Better still, the adaptive part of DE -- integrate each
    interval between the endpoints, then bisect whichever
    interval has the largest error estimate until the errors sum
    to within tolerance -- is exactly the loop GK wants, and
    `heapify`/`heap_insert`/`make_heap` were already free
    functions over `subinterval_t` rather than members of `de_t`.
    So the loop is now written once as `adaptive_run`, taking the
    per-interval rule as a `quad_rule_t` callback, and `de_run`
    and `gk_run` are each a six-line wrapper around it. GK itself
    is the 15-point Kronrod rule with the 7-point Gauss rule
    nested in it, about 50 lines.
  - **The refactor was checked by bit-identity, before GK was
    wired to anything.** Moving DE's loop into `adaptive_run`
    could silently change the size score, so that step was built
    and run on its own first: `msieve.dat.p` came out
    byte-for-byte identical to r1149 at both degrees, and the
    wall time was unchanged (108.85s against 108.61s at degree 5,
    115.13s against 116.23s at degree 6). Only then did Murphy E
    change integrators.
  - **The callback lost 126 lines net.** `integrand_single_t`
    takes one point instead of a `(base, off)` pair, so
    `murphy_integrand` is now a `sincos`, two skews, two calls to
    the new 8-line `murphy_homog` (homogeneous Horner) and two
    `dickman` calls. That deleted `eval_dpoly` (79 lines, two
    9x9 stack arrays per evaluation) and the `recip_factorial`
    table with the simultaneous Taylor series for `cos(r+h)` and
    `sin(r+h)` that fed it -- all of which existed solely for
    this integrand, as `grep` confirms: nothing else in the tree
    called either. The size score keeps its own `get_polyval`,
    which is the `ddpoly_t` version and was never shared.
  - **`sin` and `cos` were left as separate portable calls.** gcc
    at `-O3` fuses the pair into one `sincos` by itself:
    `nm size_score.no` shows `U sincos` and no `sin` or `cos`, so
    the GNU extension buys nothing that the portable source does
    not already get.
  - **Two `integrate_t` per context, not one.** `poly_config_t`
    and `assess_t` each now hold `integ_aux` (DE at `SIZE_EPS`)
    and `murphy_aux` (GK at `MURPHY_EPS` = 1e-2). They had been
    sharing one, so the three Murphy call sites -- `analyze_poly`
    in `polyutil.c`, and `poly_murphy_callback` through
    `opt_data_t` -- were repointed at `murphy_aux`, and
    `get_bernstein_score`'s `analyze_poly_size` left alone. The
    `opt_data_t` field was renamed to match what it now holds.
  - **GK at a tight tolerance agrees with DE exactly, which is
    the check that the rule is right.** Scoring one polynomial
    with `analyze_one_poly` (reachable by giving an existing
    `.fb` and no selection flags) at three settings:

    | polynomial | DE, 1e-6 | GK, 1e-2 | GK, 1e-6 |
    |---|---|---|---|
    | degree 5, DE's pick | 1.790e-12 | 1.786e-12 | 1.790e-12 |
    | degree 5, GK's pick | 1.790e-12 | 1.786e-12 | 1.790e-12 |
    | degree 6, DE's pick | 1.491e-17 | 1.487e-17 | 1.491e-17 |
    | degree 6, GK's pick | 1.491e-17 | 1.487e-17 | 1.491e-17 |

    GK at 1e-6 reproduces DE to every digit printed, so the
    nodes, the weights and the subdivision are all correct. At
    1e-2 it reads 0.22% and 0.27% low, in the same direction on
    every polynomial: the tolerance shows up as a small nearly
    uniform bias rather than as noise, which is the harmless kind
    for a scorer whose job is to rank.
  - **The two runs agree on quality and disagree on everything
    else.** Not one output polynomial is shared between the DE
    and GK runs at either degree: the minimizer over (translation,
    skew) lands slightly differently, so all 39,980 and 22,000
    outputs differ. But both winners carry the same leading
    coefficient and score identically under all three scorers
    above, so what the looser tolerance does is reorder
    candidates that were tied to within its own accuracy. That is
    the thing to watch if the tolerance is ever loosened further,
    and the reason not to: at 3e-2 the degree 6 worst error was
    14.62%, which would no longer be reordering ties.
  - **End to end on this working copy: `-npr` falls 2.24x at
    degree 5 and 1.56x at degree 6**, three runs each, on the same
    20 and 10 size-optimized candidates as everything above:

    | | DE (3 runs) | GK (3 runs) | ratio | outputs |
    |---|---|---|---|---|
    | degree 5 | 108.61 108.37 108.70 | 48.40 48.31 48.61 | 2.24x | 39,980 |
    | degree 6 | 116.23 114.41 114.62 | 74.45 73.52 73.90 | 1.56x | 22,000 |

    The spread inside each column is under 0.5%, and every run
    produced the same number of output polynomials. The
    `adaptive_run` refactor on its own, before GK was wired up,
    measured 108.85s and 115.13s, both inside that spread.
  - **These ratios are lower than the 2.78x and 1.95x projected
    earlier, and the projection was not wrong.** It was made on a
    clean r1149 tree where the root sieve emitted about 200
    polynomials and `optimize_final` was 74.4% and 58.6% of
    `-npr`. This working copy carries the branch's WIP root sieve,
    which emits 39,980 and 22,000 from the same inputs: there is
    far more non-Murphy work per candidate to dilute the gain.
    Taking the harness's 7.15x and 5.96x on Murphy E itself, these
    wall times imply Murphy E was 64.4% of `-npr` at degree 5 and
    42.9% at degree 6 here, against 73.5% and 57.5% then. The
    lesson is that the end-to-end figure belongs to a tree, not to
    the change: as the root sieve gets more expensive this shrinks,
    and the 7.15x and 5.96x on the integral do not.
  - **Degree 4 was smoke tested separately,** since the old
    `eval_dpoly` had an explicit arm per degree and `murphy_homog`
    has one loop for all of them. `-np "polydegree=4
    min_evalue=1e-30"` on a 110-digit input scored 515,097
    degree 4 polynomials (`c4` present, `c5` absent) with no
    integrator failure from either rule and no zero scores, at
    e = 1.841e-09 where the log predicted 2.90e-09 and up before
    the cutoff was relaxed. With degree 1 exercised on every
    rational polynomial and 5 and 6 measured above, every degree
    stage 2 emits is covered.

### Smaller Kronrod rules, which do not help

  - **The question:** 1e-2 is a loose tolerance, so is a cheaper
    rule than G7/K15 enough? A Kronrod extension K(2n+1) exists for
    every Gauss rule G(n), so there is a whole ladder below the one
    in use: G5/K11, G4/K9, G3/K7, G2/K5. QUADPACK stops at K15, but
    that is a library's choice and not a limit.
  - **The constants were generated rather than looked up.** The
    Kronrod nodes are the roots of P_n(x) * E_{n+1}(x) with E the
    Stieltjes polynomial, found by solving its orthogonality
    conditions, and both rules' weights follow from their own moment
    equations (`../polysize-work/rootopt-gk/gkgen.py`, mpmath at 60
    digits). Every pair was checked by exactness -- G(n) through
    degree 2n-1, K(2n+1) through 3n+1 or 3n+2 -- and the n = 7 pair
    reproduces the constants already in `integrate.c` to 1e-15,
    which validates the generator and the shipped table at once.
  - **One trap in the table.** For odd n the Gauss nodes are the
    even-numbered Kronrod nodes and include the centre; for even n
    they are the odd-numbered ones and the centre is not a Gauss
    node at all. The `if (!(i & 1))` test in `gk_rule` is therefore
    only right for odd n. Rather than carry a parity rule, the
    experiment stores the Gauss weight aligned to each Kronrod node
    and zero where there is none. A wrong Gauss sum would not crash
    or change the result, which is Kronrod alone -- it would quietly
    corrupt the error estimate, and so the subdivision.
  - **Measured at tol 1e-2 against K15 at 1e-9, every rule smaller
    than K15 costs more, monotonically:**

    | pair | points | d5 evals | d5 worst | d6 evals | d6 worst |
    |---|---|---|---|---|---|
    | G2/K5 | 5 | 208.95 | 0.310% | 296.51 | 0.279% |
    | G3/K7 | 7 | 198.82 | 0.292% | 288.78 | 0.303% |
    | G4/K9 | 9 | 182.65 | 0.303% | 280.36 | 0.286% |
    | G5/K11 | 11 | 159.82 | 0.285% | 257.20 | 0.293% |
    | G6/K13 | 13 | 151.36 | 0.280% | 248.78 | 0.282% |
    | **G7/K15** | **15** | **149.90** | **0.277%** | 225.13 | 0.278% |
    | G8/K17 | 17 | 154.56 | 0.273% | **222.80** | **0.268%** |
    | G10/K21 | 21 | 158.82 | 0.264% | 251.44 | 0.271% |
    | G12/K25 | 25 | 178.50 | 0.256% | 292.04 | 0.274% |

    48,000 and 43,000 calls per row, nothing past 1% error anywhere.
    K15 is the minimum at degree 5; at degree 6 K17 wins by 1.0%,
    which is a tie. The accuracy column barely moves -- 0.26% to
    0.31% across a 5x range of rule sizes -- because the tolerance
    sets the accuracy and the rule only sets what it costs to reach
    it.
  - **Why the cheap rule loses: the adaptive loop buys the order
    back in bisections, and pays more for it.** Writing evaluations
    as points * (intervals + 2 * bisections), at degree 5 with 5.82
    root intervals:

    | pair | rule applications | bisections | evals |
    |---|---|---|---|
    | G2/K5 | 41.79 | 17.98 | 208.95 |
    | G3/K7 | 28.40 | 11.29 | 198.82 |
    | G5/K11 | 14.53 | 4.35 | 159.82 |
    | G7/K15 | 9.99 | 2.09 | 149.90 |

    Dropping from 15 points to 5 divides the cost of one
    application by 3 and multiplies the number of them by 4.2. For
    a smooth integrand the error of K(2n+1) falls like h^(3n+2), so
    a low-order rule needs far more halvings to reach the same
    tolerance, and between the root angles this integrand is smooth
    -- the rho corners are kinks in a high derivative, not the
    obstruction I supposed they might be.
  - **Wall time agrees, and by less than the evaluation counts
    suggest.** On the full 20-candidate degree 5 run: K7 51.79s,
    K11 48.20s, K15 47.55s, K17 47.21s. K11 through K17 are inside
    1.5% of each other, which this measurement cannot separate; K7
    is 9% slower than the best, and its 33% extra evaluations show
    up smaller than that because Murphy E is only part of `-npr`
    here. The conclusion the wall clock supports is the weaker and
    safer one: nothing below K11 is competitive, and K15 is not
    measurably beatable from above.
  - **What would actually reduce the point count is nesting, not a
    smaller rule.** Bisection throws the parent interval's
    evaluations away: 2.09 and 3.92 discarded applications a call,
    21% and 26% of all evaluations. A progressive family where
    refining an interval reuses every point already in it --
    Gauss-Patterson 3, 7, 15, 31, or Clenshaw-Curtis doubling --
    would raise the order in place instead of splitting, and keep
    the work. Given that cost here falls with order right up to 15
    points, raising order in place is the direction the measurement
    points at. Tested next, and it works.

### Nested Gauss-Patterson rules, which do help

The nested family starts from the 3-point Gauss rule and applies the
Kronrod construction to the whole previous rule rather than to a
Gauss rule: given the m nodes X of the current rule, the m+1 new
nodes are the roots of the monic degree m+1 polynomial E with

    integral G(x) E(x) x^k dx = 0,  k = 0..m,   G(x) = prod (x - x_i)

which gives 3, 7, 15, 31, 63 points with every node of each rule kept
by the next. `polysize-work/rootopt-gk/gpgen.py` generates them at 220
digits and checks each level: exact to degree 5, 11, 23, 47 and 95,
every weight positive, weights summing to 2, nodes symmetric to 1e-100,
and each level's nodes present in the next to the last digit. The
7-point level is the Kronrod extension of G3, so it must equal the K7
pair the other generator produced, and it does to 4.4e-16 -- which
checks the two generators and the shipped K7 table against each other.

- **The error control has to stay global.** The obvious way to use a
  progressive rule is to climb the ladder on each subinterval until
  two successive rules agree to a relative eps, which is sound here
  because the integrand is nonnegative and so no subinterval's
  integral can cancel against another's. It fails: at degree 5 it
  costs 86 to 103 evaluations a call against K15's 149.90, but the
  worst error is 20% to 52% and 1.3% to 5.3% of calls are past 1%.
  Forcing every subinterval to 31 points does not fix it -- the worst
  error is unmoved at 39%, so this is not premature stopping -- and
  the cost then exceeds K15's. Two rules can agree with each other
  and not with the integral, and a local test has nothing to catch
  that with.
- **Keeping the global criterion fixes it.** Apply the ladder's
  7-point level to every interval, then let the existing loop pick
  the interval with the largest error estimate and *raise its order
  in place*, reusing every point it already holds, instead of
  bisecting it. Bisection stays as the fallback for when the ladder
  runs out. The termination test is then exactly the one K15 uses,
  so the two are directly comparable. The error estimate costs
  nothing: it is a second weighted sum over the same cached values.
- **At matched accuracy it saves a third to a half of the
  evaluations.** Against the K15-at-1e-9 reference, ~44,000 to 49,000
  calls a row at degrees 5 and 6 and 1.1 million at degree 4,
  starting at 7 points and capped at 31:

    | deg | tol  | K15 evals | K15 worst | GP evals | GP worst | saved |
    |-----|------|-----------|-----------|----------|----------|-------|
    | 4   | 1e-2 | 98.36     | 0.2694%   | 65.01    | 0.3348%  | 34%   |
    | 5   | 1e-2 | 149.90    | 0.2765%   | 91.76    | 0.2849%  | 39%   |
    | 6   | 1e-2 | 225.13    | 0.2779%   | 175.07   | 0.2907%  | 22%   |
    | 5   | 3e-2 | 108.39    | 0.9190%   | 67.73    | 1.0514%  | 38%   |
    | 5   | 3e-3 | 371.62    | 0.1043%   | 163.05   | 0.1104%  | 56%   |
    | 5   | 1e-3 | 753.06    | 0.0315%   | 337.62   | 0.0306%  | 55%   |
    | 6   | 3e-3 | 609.17    | 0.0905%   | 248.35   | 0.0915%  | 59%   |

  No call anywhere is past 1%, degree 4's 1.1 million included. The
  saving grows as the tolerance tightens, which is what raising the
  order in place should do: bisection buys accuracy geometrically
  with 15 points a time, while the ladder raises exactness from 11 to
  23 to 47 for 8 and then 16 more points.
- **Starting the ladder lower than 7 points is unsafe.** Starting at
  3 is slightly cheaper at degree 5 (87.65 evaluations) and passes
  there, but at degree 6 it reads 35.5% wrong on 0.56% of calls once
  the cap is above 15. The 3-point level has no level below it to
  difference against, so its first error estimate is whatever the
  code invents -- here the whole integral, deliberately -- and the
  first honest estimate then comes from a pair too coarse to trust.
  Starting at 7 shows no such failure anywhere.
- **Capping at 31 points is right.** At degree 5, cap 15 costs 112.05
  and cap 31 costs 91.76; at degree 6 they tie (174.17 against
  175.07). Cap 63 is worse at both degrees, 94.01 and 193.13: the
  63-point level is reached only on intervals that a bisection would
  have served better.
- **Wall time: 4.7% and 2.9% of `-npr`.** Degree 5, 20 candidates,
  three runs each: K15 47.48 / 47.42 / 49.16s against GP 45.27 /
  44.71 / 45.28s. Degree 6, two runs each: 74.15 / 74.29s against
  72.06 / 72.14s. Both produce the same 39,980 and 22,000
  polynomials. The gain is this much smaller than the evaluation
  count because the Gauss-Kronrod change already took Murphy E down
  to roughly a sixth of `-npr`; 39% of a sixth is 6%, and 4.7% is
  what lands. The same winners come out: degree 5 scores 1.786e-12
  against 1.785e-12, a sixth of the scoring error apart, with the
  same size and alpha, and degree 6 agrees to every printed digit.
  10,202 of 39,980 output polynomials are shared, the rest differing
  in the translation and skew the minimizer lands on.
- **Beware a `make all` that follows a `-DGK_MEASURE` build.**
  Changing `common/integrate.c` does not rebuild `size_score.no`, so
  the "plain" binary keeps the instrumentation's 1e-9 reference
  integration and runs 10x slow. This cost an hour: a 20-candidate
  degree 5 run read 517s against the 47.55s on record, and a
  tolerance sweep on that binary made Murphy E look like 3% of
  `-npr`. `make clean` between the two builds, and check with
  `nm gnfs/poly/size_score.no | grep mq_`.

### Implementing it (r1149 working copy)

In the tree, replacing the Gauss-Kronrod rule: the enum value is now
`gauss_patterson`, and the K15 tables are gone. The 7-point level of
the family is the K7 pair, so the Kronrod construction is still
in there; `polysize-work/rootopt-gk/tree` keeps K15 itself, selected
at run time, for anyone who wants to compare again.

- **The heap holds indices now, for every integrator.** `adaptive_t`
  carries a `subinterval_t *interval` and a `uint32 *heap` of indices
  into it, and the heap helpers compare through the index. That is
  worth doing on its own -- reordering moves a word instead of a whole
  subinterval -- but the reason it was needed is that a subinterval
  now keeps its address for the whole integration, so a rule can cache
  integrand values *in* it and find them again. The first attempt put
  the cache in the heap element and cost 10x: `subinterval_t` is
  shared with the double-exponential rule, and every size score pays
  for copying it.
- **Refinement is a second, optional callback.** `adaptive_run` takes
  a `refine_rule_t` as well as a `quad_rule_t`. Offered one, it hands
  the worst subinterval over to be improved where it stands and only
  bisects if the refinement declines; given a null pointer, which is
  what the DE rule passes, it behaves exactly as before. This keeps
  one copy of the subdivision loop rather than two near-identical
  ones, and `gp_refine` is then four lines: raise the level by one
  unless the family has run out.
- **Verified in two stages.** The index-heap change alone leaves
  `msieve.dat.p` **bit-identical** at both degrees, 39,980 and 22,000
  polynomials. On top of that the new rule gives, over two runs each:
  degree 5 47.83 / 48.03s against **44.58 / 44.85s**, and degree 6
  71.35 / 73.63s against **70.07 / 71.62s** -- 6.7% and 2.4% of the
  whole of `-npr`. Same polynomial counts, and the same winners:
  1.786e-12 against 1.785e-12 at degree 5 with identical size and
  alpha, and identical to every printed digit at degree 6. A degree 4
  run on rsa110 reached 2.659e-09 against a predicted 2.90e-09 on a
  90-second deadline, with no integrator failures and no zero scores.
  Clean rebuild: 103 warnings, the same as the baseline, none of them
  in `integrate.c` or `size_score.c`.
- **The integration alone is 1.47x and 1.35x faster.** A
  `clock_gettime` pair around nothing but the `integrate_run_single`
  call, summed over every Murphy score of a 20-candidate run, two runs
  each. Taking the A/B in the experiment tree, where one binary runs
  either rule and the rule is therefore the only variable:

    | deg | calls | K15 per call | Patterson per call | ratio |
    |-----|-------|--------------|--------------------|-------|
    | 5   | ~950k | 10.026, 10.065 us | 6.717, 6.739 us | 1.49x |
    | 6   | ~482k | 19.916, 19.836 us | 14.514, 14.677 us | 1.36x |

  The tree's own implementation, with the same probe, reads 6.828 and
  6.823us at degree 5 and 14.754 and 14.713us at degree 6 -- within
  1.4% of the experimental one, so the A/B transfers and the shipped
  rule is 1.47x and 1.35x the old one. Against the 39% and 22% fewer
  integrand evaluations, the time saved is 32% and 26%: the rest of a
  call does not scale with the evaluation count, and at degree 6 the
  31-point level pays one pass of setup where two bisected 15-point
  applications would pay two.
- **The integration is a fifth of `-npr` at degree 5, an eighth at
  degree 6.** 9.48s of 47.41s and 9.58s of 73.38s with K15, falling
  to 6.51s of 44.36s and 7.11s of 69.86s. This is the number that
  turns 32% off the integration into 6.7% off the run, and it is why
  there is not much more to win here: the score would have to become
  free to save another seventh.
- To repeat any of this, note that the tree's Makefile has no
  `EXTRA_FLAGS` hook, so `make all EXTRA_FLAGS=-DMQ_TIME` silently
  builds the probe out; the experiment tree's Makefile has one.

### Against cado-nfs (degree 5, 24 hits)

Measured on the CPU-only machine (`../claude-work/cadocmp`, harness in
its `scripts/`), to find out whether the size optimizer's lead over
cado turns into a lead in E once the hybrid root sieve has run.

- **Paired, from the same stage 1 hit.** Each of 24 `.ms` inputs (3
  per size, rsa110 to rsa200) is traced back to its parent `.m` line
  by matching R1, and that one hit goes through both pipelines:
  msieve `-nps` then `-npr "lattice_sieve"`, and cado `sopt` then
  `polyselect_ropt` at the `sopteffort` / `ropteffort` its own
  `params.cNNN` ships. The `#if 1` block in `pol_expand` prints the
  raw expanded polynomial, which is what makes the pairing exact;
  without it there is no way to hand cado the same starting point.
- **The scorers agree, so no rescaling is needed.** cado's
  `polyselect/area.h` defaults are `AREA 1e16`, `BOUND_F 1e7`,
  `BOUND_G 5e6`, identical to the `sieve_area`, `afb_limit` and
  `rfb_limit` hard-coded in `size_score.c`, and both use alpha bound
  2000. On the same polynomial the two Murphy E implementations agree
  to 0.3-0.4% on every hit of the corpus. cado's `score` needs an
  explicit `skew:`: with the field absent it applies its own skew
  heuristic, which on msieve's polynomials returns 0 with "Dickman
  rho is imprecise for x > 15".
- **The result.** Ratio is msieve's E over cado's, geometric mean
  within each size:

    | size | n | geomean | msieve wins |
    |---|---|---|---|
    | rsa110 | 3 | 1.144 | 2/3 |
    | rsa130 | 3 | 1.277 | 3/3 |
    | rsa140 | 3 | 1.014 | 3/3 |
    | rsa155 | 3 | 1.015 | 3/3 |
    | rsa170 | 3 | 1.590 | 3/3 |
    | rsa180 | 3 | 1.802 | 3/3 |
    | rsa190 | 3 | 1.597 | 3/3 |
    | rsa200 | 3 | 1.679 | 3/3 |

  Over all 24: geomean 1.358, median 1.068, msieve ahead on 23. The
  break is between rsa155 and rsa170 -- 1.107 over the 12 hits at
  rsa110-155 against 1.665 over the 12 at rsa170-200. Mean alpha
  -7.56 against -6.73, and the chosen skew differs by a geomean of
  19.9x (range 0.9-2594x): the two tools do not land in the same
  place. Total time 235 s against 5605 s, 23.9x.
- **Where the lead comes from: cado's sopt multiplier, not the root
  sieve.** `../msieve-s/stage23_bench/tools/rotation_diff.py` gives
  the exact (t, r(y)) between two results of one seed and Res(f,g)/N,
  which is cado's sopt multiplier (its LLL lattice includes f, so
  sopt returns a*f + r*g, not a translation and rotation of f). Over
  the 24 pairs this splits the corpus cleanly in two:

    | cado's winner | n | E geomean | lattice | msieve wins |
    |---|---|---|---|---|
    | an exact translation + rotation of msieve's | 13 | 1.033 | 1.033 | 13/13 |
    | a different multiplier entirely | 11 | 1.876 | 1.726 | 10/11 |

  msieve's multipliers are 1-495; cado's on the second group are 10,
  25, 178, 2182, 2387, 9394, 11581, 12692, 14125, 16439 and 164544.
  So where both tools stay in the same family the root sieve's whole
  advantage is 3.3%, and the headline 1.358 is made by the 11 hits
  where cado's size optimization left the family. The one loss is in
  that group too, and there cado's large multiplier found a *better*
  branch -- the same branch msieve had and ranked second (below).
- **This is confounded with cado's `sopteffort`.** The sizes that
  ship a non-zero one (c140 2, c155 4, c170 9) stay in msieve's
  family on 8 of 9 hits, geomean 1.178; the sizes that ship none
  (c110, c130, c180, c190, c200, so effort 0) on 5 of 15, geomean
  1.479. Same cell 3/3, 3/3 and 2/3 against 1/3, 2/3, 1/3, 1/3 and
  0/3. The size trend below may therefore be largely a
  `sopteffort 0` artifact rather than a size effect, and the honest
  reading of the comparison is that it measures cado *as shipped*,
  not cado at effort. This is the first thing to close.
- **Size optimization alone**, scoring each tool's intermediate at
  its own E-optimal skew (golden section on log skew; neither file's
  skew field means the same thing) over 11 hits: msieve ahead on 8,
  geomean 1.039, range 0.622-1.548. On rsa155_l1260 (0.742) and
  rsa170_l34500 (0.693) cado's size-optimized polynomial is the
  better one and msieve still wins the final (1.007, 1.044). Note
  this measurement cannot see the multiplier: it scores whatever cado
  emitted, including the polynomials that are no longer in the
  family, so it understates how different the two pipelines are. Read
  it together with the split above, not instead of it.
- **The lead is not a skew artifact** (checked against `../msieve-s`'s
  benchmark tooling, which is a sibling project's and lives outside
  this tree). msieve's winners carry a geomean 19.9x cado's skew, and
  that project's c208 test sieves found a skew far above (I/J)*q costs
  15-20% of the yield at low q while MurphyE does not see it. Two
  checks:
  - Against cado's own shipped geometry per size (region 2^I x
    2^(I-1), so realizable skew is about 2*qmin), msieve's skew is
    inside the realizable range on 10 of 24 hits and above it on 14,
    and the lead tracks the excess: Spearman 0.655 between the two,
    geomean 1.059 over the 10 within range against 1.622 over the 14
    above and 1.901 over the 8 more than 4x above. On that evidence
    alone most of the lead looked like skew MurphyE over-credits.
  - Rescored with the lattice-aware score (`cado_murphy -lattice
    LOGI,J -qband`, which keeps MurphyE's smoothness model but
    averages it over the region a siever covers, each special-q
    lattice reduced at the poly's skew; it reproduces that project's
    30 test-sieve points within 0.04 in yield ratio), at each
    polynomial's delivered skew, cado's shipped I and qmin to 20*qmin
    in 8 steps, both polynomials of a hit in one invocation so the
    ratio carries no sampling noise:

    | size | MurphyE | lattice | change |
    |---|---|---|---|
    | rsa110 | 1.144 | 1.146 | +0.1% |
    | rsa130 | 1.277 | 1.274 | -0.3% |
    | rsa140 | 1.013 | 1.017 | +0.3% |
    | rsa155 | 1.015 | 1.017 | +0.2% |
    | rsa170 | 1.591 | 1.551 | -2.5% |
    | rsa180 | 1.802 | 1.789 | -0.7% |
    | rsa190 | 1.597 | 1.606 | +0.6% |
    | rsa200 | 1.679 | 1.263 | -24.8% |
    | **all 24** | **1.358** | **1.307** | **-3.8%** |

    So the lead survives: 1.307 against 1.358, msieve ahead on 22 of
    24 instead of 23. Nearly all of the loss is rsa200, the one size
    where the skew excess is 20-63x; at the 4-7x excesses of rsa170
    and rsa180 MurphyE over-credits by only 1-3%. The correlation
    above is therefore mostly real advantage that happens to come
    with high skew, not credit for the skew itself -- but at rsa200
    a quarter of the lead is not realizable, and anything that pushes
    skew further would need rechecking this way.
  - `cado_murphy` needs a real `g++`; this machine has Apple Clang 14
    and no OpenMP. It builds with `clang++ -std=c++17` against the
    `cado-pre20` worktree (whose headers predate cado's C++20
    requirement) with the three `omp parallel for` pragmas ignored,
    after one fix: pre-C++20 cado's `L2_skewness` takes a precision
    argument, so `murphy_search.h`'s `L2_skewness(f)` needs
    `SKEWNESS_DEFAULT_PREC`. Its `-selftest` then reports every value
    as differing from cado's `MurphyE()`, because it tests bit
    equality and clang reassociates; the differences are 1-2 ulps
    (relative 1e-16), so the scorer is sound.
- **Caveats.** The `sopteffort` confound above is the main one. cado
  ships no `ropteffort` above c170, so rsa180-200
  ran at the default 5 against 32 at rsa170, which may flatter msieve
  at the three largest sizes -- though the break is at rsa170, where
  cado's effort is at its maximum, so the effort schedule does not
  explain the trend. cado's time is tuning-dominated and not
  amortizable: `ropt_linear.c` retunes `lognorm_incr` and the
  sublattices per polynomial, scaled by `ropteffort` (on
  rsa170_l4680, 408 s of 440 s was tuning and 25 s sieving). cado was
  built at commit `aa3442df4` (July 2025, before "Aggressively
  require c++20"), the last one Apple Clang 14 can compile; the 122
  commits in `polyselect/` since are C-to-C++ conversions and
  renames, not algorithm changes.

### Against cado-nfs at degree 6 (RSA-768 and RSA-896)

The degree 5 comparison above left the degree 6 case open, and the
stage 1 and stage 2 corpora used for degree 6 development are on
another machine. Stage 1 runs well enough on this one without a GPU
to build a small corpus from scratch, which is worth knowing: pinning
one leading coefficient with `min_coeff=X max_coeff=X` gives 40-71
hits per a6 in 90 CPU-s on RSA-768 and 23-36 in 180 CPU-s on RSA-896
(its log predicts 0.1-0.2 hits/s). Four a6 each (240240, 480480,
600600, 720720 and 240240, 360360, 480480, 600600) gave 190 and 93
distinct hits, and 260 and 134 size-optimized outputs. The harness is
`../claude-work/cadocmp/scripts/{make_corpus6,pick_inputs6,pair6,
run_all6}.sh`.

- **At degree 6 size optimization changes the leading coefficient.**
  The `.ms` line's a6 is the stage 1 a6 times the fraction's
  denominator (240240 becomes 6486480, 27x), so a corpus cannot be
  grouped by a6 from the `.ms` line; the stage 1 a6 has to come from
  which pinned run's `.m` holds that line's R1. Two `.ms` lines with
  the same R1 are two candidates of one hit, and pairing by R1 then
  reruns that hit and reproduces the same result for both, so an
  input set has to be deduped by R1 as well.
- **Two arms, since c230 and c270 ship no effort.** Both set
  `degree = 6` but neither sets `sopteffort` or `ropteffort`, so the
  shipped arm runs at the defaults 0 and 5; the second arm takes
  c240's tuned 20 and 10, the RSA-240 record settings. 15 hits each
  (8 RSA-768, 7 RSA-896):

    | arm | cado effort | geomean | lattice | wins | msieve / cado time |
    |---|---|---|---|---|---|
    | shipped | sopt 0, ropt 5 | 2.284 | 2.348 | 15/15 | 421 s / 7690 s |
    | c240 | sopt 20, ropt 10 | **1.568** | 1.597 | 15/15 | 394 s / 9572 s |

  These geomeans are cado's `score` at its default sample count, which
  is not converged: at K=20000 they are 2.2537 and 1.5408, since the
  error is larger on msieve's higher-skew winners and so does not
  cancel. See "What the reported Murphy E is accurate to" below; the
  wins and the shape of the result are unchanged.

  Per number, shipped to c240: RSA-768 1.631 to 1.565, RSA-896 3.356
  to 1.572. Mean alpha -11.58 against -8.55 and -8.72, a far wider
  gap than degree 5's -7.56 / -6.73. The time ratio is 18-24x, as at
  degree 5, and cado's is again almost all root optimization (on the
  first hit, msieve 1.1 s `-nps` + 21.2 s `-npr` against cado 0.2 s
  `sopt` + 475 s `ropt`).
- **No skew penalty here.** msieve's winners carry 125-366x cado's
  skew, more than at degree 5, but c230's qmin is 8.2e8 and its I is
  16, so realizable skew is about 1.6e9 and msieve's 7e6-5e7 is far
  *below* it. The lattice-aware score accordingly moves the result
  the other way, slightly favouring msieve (2.348 and 1.597 against
  2.284 and 1.568), where at rsa200 it took off a quarter. The
  degree 6 comparison is the cleaner of the two on this count.
- **`sopteffort 0` is pathological at degree 6.** At effort 0 cado's
  sopt multiplier reaches 2.998e14 and -2.343e14 -- not a translation
  of anything, a different polynomial. The same hits at effort 20
  return 3 and 15. Same cell rises from 3 of 15 to 5 of 15 and the
  mean skew ratio falls from 366x to 128x. Anyone quoting cado at
  c230 or c270 defaults is quoting a size optimizer that has
  effectively not run.
- **The root sieve's own advantage is an order of magnitude larger
  than at degree 5.** Splitting by `rotation_diff.py` as above:

    | | same cell | rate | different multiplier |
    |---|---|---|---|
    | degree 5, cado shipped effort | 1.033 | 13/24 | 1.876 |
    | degree 6, sopt 0 | 1.296 | 3/15 | 2.631 |
    | degree 6, sopt 20 | **1.311** | 5/15 | 1.715 |

  Where both tools work the same cell, msieve gains 3% at degree 5
  and 31% at degree 6, and the degree 6 figure barely moves across a
  20-fold change in cado's size-opt effort, so it is not an effort
  artifact. That is the degree 6 work in this tree showing up: the
  hybrid lattice sieve, `rank_size_weight` 0.7, the 10^4 room budget,
  and degree 6 emitting about 1.4 size-optimized candidates per hit
  (260 from 190, 134 from 93) where degree 5 emits exactly 1, so the
  budget has something to rank. **Only 5 same-cell hits**, so this is
  the number to widen first; more a6 is cheap now that stage 1 runs
  here.
- **Caveats.** RSA-896 is 7 hits, not 8: two of its inputs were
  candidates of one stage 1 hit (above) and the duplicate row was
  dropped. The `cado_s` column of the RSA-896 shipped-effort rows is
  not trustworthy -- two copies of that pass ran at once -- though
  the E values are unaffected, the pipeline being deterministic given
  the hit. Both numbers use only four a6 and two inputs each, so the
  corpus samples the a6 range thinly.

### Why degree 6 wins: it trades size for alpha, and that is the reach

The degree 6 result above raised the obvious question of what makes it
so much larger than degree 5's. It is not the multiplier breadth and it
is not the CVP solver. Putting both tools' winners through cado's own
`cado_expe` (lognorm and alpha in cado's units, at cado's skew; built
here as `../claude-work/murphy/` records), msieve minus cado, medians
in nats:

    | | n | d lognorm | d alpha |
    |---|---|---|---|
    | degree 5, same cell | 13 | +0.09 | -0.15 |
    | degree 5, different multiplier | 11 | +0.10 | -1.82 |
    | degree 6, same cell | 5 | **+2.86** | **-2.64** |
    | degree 6, different multiplier | 10 | +2.90 | -3.12 |

msieve's degree 6 polynomials are *worse* on size -- 2 to 4.5 nats
larger lognorm on 14 of 15 hits -- and 2.5 to 3.5 nats better on
alpha. That rules the CVP solver out as the explanation: were it the
edge, msieve would come out with the smaller norm, and it comes out
larger nearly everywhere. It rules multiplier breadth out too, since
the same-cell rows hold the multiplier fixed and show the effect at
full strength. At degree 5 neither tool makes the trade at all
(+-0.1 nats), which is why they tie in the same cell there.

The trade pays only because Murphy E weights size less than alpha at
degree 6 (the `rank_size_weight` 0.7 fit above). It is also why a
direct comparison of *size optimization* against cado was always
inconclusive: J selects candidates with room to rotate, not candidates
with the smallest norm, so on norm alone msieve should and does look
unremarkable.

- **The room budget is not the channel; the sieve's reach is.** Two
  ablations over the 15 degree 6 hits, cado held at arm 2:
  - **Budget** (`ROOM6_LOW`, `cadocmp/scripts/room6_patch.py`),
    10^4/offset 19.8 against 100/offset 0 -- the two shipped,
    self-consistent pairs. **Null, and the design is why:** the offset
    exists to cancel the budget, so J moved by 0.18, the effective
    norm by 4-11%, and the top-ranked candidate changed on 0 of 15
    hits, giving identical finals and E ratio 1.0000. Worth having as
    a ranking result -- a 100x budget change re-ranks nothing at
    degree 6 either, where 1.4 candidates per hit had made re-ranking
    look more likely than at degree 5 -- but it says nothing about
    reach. Dropping the offset instead is not an option: 0.22*room
    = 19.8 puts the room difference near 90 nats, so an uncompensated
    change moves the stated effective norm by about e^9.9 and
    corrupts the size bookkeeping rather than shrinking the search.
  - **Reach** (`ROOT_NORM_CAP`, already `#ifndef`-guarded in
    `root_sieve.c`; with `stage2_norm=1e40` the other term of
    `max_norm` never binds, so the cap alone sets how far in size the
    sieve may travel). This is the clean knob: it leaves ranking, J
    and the `.ms` effective norm untouched.

    | cap | d lognorm | d alpha | E vs stock | all 15 | same cell |
    |---|---|---|---|---|---|
    | 100 (stock) | +2.59 | -2.86 | 1.0000 | 1.569 | 1.317 |
    | 10 | +1.20 | -1.76 | 0.9509 | 1.492 | 1.261 |
    | 3 | +1.08 | -1.68 | 0.9416 | 1.477 | 1.254 |

    Both coordinates move toward cado together, which is the
    prediction: the reach is what buys the alpha. Most of it lies
    between caps 100 and 10; cap 3 barely goes further, so something
    else binds below 10.
- **It corroborates the 0.7 size weight independently.** The marginal
  trade from cap 10 to stock is 1.39 nats of lognorm for 1.10 of
  alpha, a ratio of 1.26 against the break-even 1/0.7 = 1.43 that
  weight implies -- profitable, but only just, and E duly rises 5.2%.
- **But reach explains only about a seventh of the lead.** Cutting it
  10x removes 0.077 of the 0.569 excess, and the same-cell advantage
  falls only 1.317 to 1.261; msieve still wins comfortably at cap 3.
  Surrendering reach recovers size at nearly the rate it costs alpha,
  so the net E change is a small residual of two large offsetting
  moves. The size/alpha trade is therefore what makes msieve's degree
  6 polynomials look structurally unlike cado's, but it is close to
  E-neutral at the margin and is not the bulk of the advantage.
  **What is left is unexplained**: a ~1.25 same-cell advantage at cap
  3, with the multiplier held fixed and the reach cut 30-fold. The
  next suspect is how much of the rotation space each sieve covers at
  equal reach, which is a question about cado's algorithm rather than
  about reach or ranking.

### The room budget needs no retuning for degree 5

The room budget was fitted before the lattice sieve existed, so with
the hybrid settled the obvious worry was that more capable sieving at
small caps wants a different budget. It does not, and the reason is
not that room is harmless but that degree 5 rarely has anything to
re-rank.

- **A/B over the whole 24-hit corpus**, `ROOM_BUDGET_LOW` made
  compile-time settable in `joint_room_budget` (patch in
  `cadocmp/scripts/room_budget.patch.py`), one binary per budget,
  `-nps` and `-npr` rerun for all 24:

    | budget | size cap | geomean vs stock | top pick differs |
    |---|---|---|---|
    | 9 | 3x | 1.0018 | 3/24 |
    | 100 (stock) | 10x | -- | -- |
    | 900 | 30x | 1.0055 | 3/24 |
    | 10000 | 100x | 1.0057 | 2/24 |

  Half a percent across a 1000x range of budget. Both mechanisms do
  fire -- re-ranking on about 3 of 24 (on rsa180_l18720 budget 9
  takes a norm 2.4x larger at skew 1.23e6 against 2.13e5 and gains
  3.8%, alpha -7.570 against -7.375; on rsa170_l5280 the candidate
  changes and E does not) and admission on 1 of 24 (rsa110_l36 emits
  2 outputs at 900 and 10000 where stock emits 1) -- but they fire
  too seldom to move the corpus.
- **Why: there is usually nothing to rank.** A build with
  `JOINT_NUM_OUTPUTS` 8 and `JOINT_OUTPUT_MARGIN` 3.0 at the stock
  budget emits 1 candidate on 16 hits, 2 on 7 and 4 on 1, so the
  shipped limit of 2 never binds, and J's top pick is the best of
  what was emitted on 23 of 24. Taking the best of 8 instead of the
  top pick is worth 1.0053. The binding constraint at degree 5 is how
  few distinct fractions n/d the joint search generates, not how the
  budget ranks them. Degree 6 is the other way round: it emits about
  1.4 candidates per hit, so its 10^4 budget does rank real
  alternatives, and the inertness here is a degree 5 fact, not a
  general one.
- **The one real mis-ranking is the one loss to cado.** rsa110_l36 is
  msieve's only loss (0.886), and the candidate J ranks second
  (a5 = 360, alpha -6.814, E 8.582e-10) is the branch cado found
  (a5 = 360, alpha -6.81, E 8.567e-10). msieve had the winner and
  ranked it below the one it kept. This is a ranking failure, not a
  search failure, and raising the budget is not what fixes it: at 900
  and 10000 the second candidate is merely *admitted*, still ranked
  second.
- So degree 4 and 5 keep budget 100, and the open J refit below is
  bounded for degree 5 at about half a percent from the room weight
  and budget. Where a refit could still pay is the other two weights
  and the admission rule, since more candidates is worth more than
  better ranking of two.

### Degree 6: a degenerate top cap

The degree 6 hybrid ships caps 3:10 (`poly_skew.c`), against degree 5's
3:10:30. On the degree 6 corpus above that top cap is often degenerate:
the log reports `cap 10, c2 in [0, 0], 1 planes ranked` on 2 of the 15
hits, so the lattice sieve has one plane to give cosets to and the line
sieve is doing all the work. `lattice_planes` is then inert by
construction -- 12, 32 and 128 give bit-identical output and the same
runtime, because there is nothing to choose from.

Opening the cap is what moves it. Both arms scored by cado's MurphyE at
a converged sample count (see below), against the shipped 3:10:

    | | geomean | better on | median | root sieve |
    |---|---|---|---|---|
    | fixed 3:10:30 | 1.0159 | 5 of 15 | 1.0000 | 1.8x |
    | grow a degenerate top cap | 1.0079 | 2 of 15 | 1.0000 | 1.12x |

- **What the extra cap buys is nearness, not reach.** On all five hits
  that move, lognorm goes *down* (-0.60 to -1.48) and alpha gets worse
  (+0.63 to +0.75): the cap 30 winners are smaller polynomials with
  less root cancellation. On `rsa768_l600600_1` the shipped winner is a
  line sieve point at u = -6.1e7 and the cap 30 winner sits at
  u = 1.7e6, in a plane (c2 = 3) the line sieve sweeps but samples too
  sparsely to land anything in the top 200. So the gain is the lattice
  sieve finally working the near planes, which is the same region
  cado's stage 1 targets.
- **The gate keeps half the gain for an eighth of the cost**, which is
  why it is what went in (`LAT6_CAP_GROW` 3.0, `LAT6_CAP_GROW_MAX` 2, in
  `root_lattice_deg5.c`): grow the largest cap while it admits only
  plane 0. On the 13 hits where it does not fire the output is bit for
  bit unchanged, so the risk is confined to the hits it fires on.
- **The three gains it misses are not predictable.** `rsa768_l240240_2`
  (+7.5%), `rsa896_l360360_2` (+2.7%) and `rsa768_l600600_2` (+0.7%)
  all have wide c2 ranges at every cap; they gain because a larger cap
  happened to hold a better sized point. No degeneracy test reaches
  them.
- **Caveats.** Two firing hits out of fifteen, from two inputs with
  thin a6 sampling, cannot separate a mechanism from two lucky draws.
  What is established is the inertness on the other 13, not the 0.8%.
  The degree 6 cap choice was measured before (the hybrid table above),
  so 30 was plausibly dropped for cost, which this reproduces rather
  than refutes. Worth rechecking on the 13-input RSA-768 corpus, where
  the gate costs nothing on inputs it skips.

### What the reported Murphy E is accurate to

Comparing against cado turned up a few percent of disagreement on
individual polynomials, worth recording because it is larger than
several of the effects measured here.

- **msieve asked for 1% on everything.** `MURPHY_EPS` was 1e-2 for both
  the root sieve's ranking integrator (`assess_init`, where 1% orders
  candidates fine and the integration is on the critical path) and the
  reporting one (`poly_config_init`, feeding the `combined =` line and
  the `.p` entries). Reporting now uses `MURPHY_EPS_FINAL` 1e-6, and
  `rootopt_callback` re-runs `analyze_poly` before printing. This costs
  nothing measurable (22.1s against 22.6s on `rsa768_l240240_1`), since
  it runs once per saved polynomial rather than once per candidate, and
  it moves the reported E by up to 0.3%.
- **cado's MurphyE is a fixed-K sum, and its default K is the larger
  error.** On `rsa768_l240240_1`, scoring msieve's winner:

    | | E |
    |---|---|
    | cado K=1000 (the default) | 3.4216e-17 |
    | cado K=5000 | 3.3509e-17 |
    | cado K=20000 | 3.3436e-17 |
    | cado K=100000 | 3.3458e-17 |
    | msieve, MURPHY_EPS 1e-8 | 3.345e-17 |
    | msieve, MURPHY_EPS 1e-2 (was shipped) | 3.336e-17 |

  Converged, the two agree to 0.02%. The 2.6% gap was cado's K=1000
  (+2.3%) plus msieve's 1% bound (+0.27%). cado's `score` binary and
  the in-process `cado_murphy` agree to five digits because they share
  the sampling, so agreeing with each other says nothing about either
  being converged.
- **It does not cancel between the tools.** Rescoring the degree 6
  corpus at K=20000 moves the geomeans from 2.2840 to 2.2537 (arm 1)
  and 1.5679 to 1.5408 (arm 2): K=1000 was inflating msieve's lead by
  1.3-1.7%, because the fixed-K error is larger on msieve's winners,
  whose skews run 128-366x cado's. Comparisons where both arms are the
  same polynomial are unaffected (the gate moves 1.0078 to 1.0079).
  Degree 6 figures here are at K=20000; anyone reproducing them with
  stock cado tools will get the K=1000 column.

### cado's quadratic rotation never runs

`rotate_bounds_W_lu` in cado's `polyselect/ropt_str.cpp` computes the
bound for `f + w*x^2*g`, which degree 6 and 7 reach through
`ropt_quadratic`. Both its loops redeclare the loop variable in the
for-init:

    int64_t w = 0;
    for (int64_t w = 0; w < 4096; w++)   /* shadows the outer w */
    { ... }
    bound->global_w_boundr = w;          /* the OUTER w, still 0 */

so both bounds come back 0 and only w = 0 is ever searched. Degree 6
always lands here (`w_length` defaults to 0 and the `-inputpolys` path
has no override). Introduced in 16b273f9c (2014-12-18) as collateral of
an unrelated refactor; before it the loop used a separate counter and
carried `w` out correctly. The loops also test only
`lognorm > bound_lognorm`, which is `DBL_MAX` unless
`-boundmaxlognorm` is given, so unshadowing alone would return +-4096;
`rotate_bounds_U_lu` and `_V_mpz` also test `exp_E > bound_E`, and the
W loops need that too. Patch and write-up in
`../claude-work/cado-bug/`.

Re-running cado's root optimization with w in [-64, 64] (a local hook,
not the bound it would compute), 15 hits, arm 2 efforts, all at K=20000:

    | | ms / cado w=0 | ms / cado w+-64 | gain from w |
    |---|---|---|---|
    | all 15 | 1.5408 | 1.3577 | 1.1348 |
    | same cell (5) | 1.3693 | 1.1498 | 1.1909 |
    | different cell (10) | 1.6344 | 1.4753 | 1.1078 |

- **The bug is worth 13.5% of cado's E**, for 1.73x its root
  optimization (9469s to 16336s; stage 1 absorbs it, 197s to 391s on
  `rsa768_l600600_1`, since the per-w tuning runs before sieving). 13
  of 15 improve; 2 are unchanged because cado still picks w = 0 on its
  own. +-64 is arbitrary, so 13.5% is a lower bound on the fix and
  1.73x an upper bound on its cost.
- **It does not account for the degree 6 gap.** The same-cell residual
  after enabling w is 1.1498, against degree 5's 1.033 -- still four to
  five times larger, with the multiplier held fixed and the root sieve
  working. So the degree 6 advantage is not one disabled feature, and
  what remains is unexplained.
- **w gives cado the direction, not the distance.** Its median move
  with w enabled is +0.71 nats of lognorm for -1.03 of alpha: it now
  buys roots with size, which pinned to w = 0 it structurally could
  not, but msieve still travels +3.33 / -9.53. That is the same
  conclusion the reach ablation reached from the other side.
- **A single hit was badly unrepresentative.** `rsa768_l600600_1` gives
  1.028 here and was the first hit measured; it is the best of the 15
  against a median of 1.19. Few-percent claims from one hit are not
  safe at this scale, both because of spread and because the scorer
  itself was then good to only about 1%.

## Conventions

- **Indentation is tabs only:** no tab-plus-space alignment, and
  continuation lines are two tabs deeper.
- Keep experiments out of the tree. Working directories used so far
  live in `../polysize-work`, and on the CPU-only machine in
  `../claude-work`.
