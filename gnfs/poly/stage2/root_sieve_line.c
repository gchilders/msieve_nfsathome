/*--------------------------------------------------------------------
This source distribution is placed in the public domain by its author,
Jason Papadopoulos. You may use it for any purpose, free of charge,
without having to notify anyone. I disclaim any responsibility for any
errors.

Optionally, please be nice and tell me if you find this source to be
useful. Again optionally, if you add to the functionality present here
please consider making those additions public too, so that others may 
benefit from your work.	

$Id$
--------------------------------------------------------------------*/

#include "stage2.h"

typedef struct {
	uint32 x_off;
	uint32 score;
} line_score_t;

#define LINE_HEAP_SIZE 25

typedef struct {
	uint32 num_entries;
	line_score_t entries[LINE_HEAP_SIZE];
} line_score_heap_t;

/*-------------------------------------------------------------------------*/
/* boilerplate code for managing heaps */

#define HEAP_SWAP(a,b) { tmp = a; a = b; b = tmp; }
#define HEAP_PARENT(i)  (((i)-1) >> 1)
#define HEAP_LEFT(i)    (2 * (i) + 1)
#define HEAP_RIGHT(i)   (2 * (i) + 2)

static void
heapify(line_score_t *h, uint32 index, uint32 size) {

	uint32 c;
	line_score_t tmp;
	for (c = HEAP_LEFT(index); c < (size-1); 
			index = c, c = HEAP_LEFT(index)) {

		if (h[c].score > h[c+1].score)
			c++;

		if (h[index].score > h[c].score) {
			HEAP_SWAP(h[index], h[c]);
		}
		else {
			return;
		}
	}
	if (c == (size-1) && h[index].score > h[c].score) {
		HEAP_SWAP(h[index], h[c]);
	}
}

static void
make_heap(line_score_t *h, uint32 size) {

	int32 i;
	for (i = HEAP_PARENT(size); i >= 0; i--)
		heapify(h, (uint32)i, size);
}

static void
save_line_score(line_score_heap_t *heap, uint32 x_off, uint32 score)
{
	line_score_t *h = heap->entries;

	if (heap->num_entries <= LINE_HEAP_SIZE - 1) {
		line_score_t *s = h + heap->num_entries++;
		s->x_off = x_off;
		s->score = score;
		if (heap->num_entries == LINE_HEAP_SIZE)
			make_heap(h, LINE_HEAP_SIZE);
	}
	else if (h->score < score) {
		h->x_off = x_off;
		h->score = score;
		heapify(h, 0, LINE_HEAP_SIZE);
	}
}

/*-------------------------------------------------------------------------*/
/* The pass sieve (stage2.h), shared with the degree 5 lattice
   sieve. Each pass's wheel is its byte pattern, one period M,
   followed by a block's worth of overhang (the pattern repeated
   on), so a block of any length up to the block size adds the
   wheel in one run starting from the pass's place in [0, M); the
   wheel is built once per line, whatever the line's intervals.
   The adds run over a whole number of PASS_UNROLL bytes, the
   alignment the compiler may assume of the 64-byte aligned
   block, and it is told the arrays don't overlap; the wheel
   loads are unaligned. On the 24-input corpus this replaced
   wheels of whole words and periods, which for words of 16
   bytes and odd periods up to 10000 reached 160 KB a pass: the
   line sieve 109.3 s against 117.1, the hybrid 205.4 s against
   224.8, with PASS_UNROLL 32 (8 and 16 were no faster).

   The block is sized from the L1 data cache the msieve_obj
   reports: a quarter of it, rounded down to a multiple of
   PASS_BLOCK_ROUND and held to [PASS_BLOCK_MIN, PASS_BLOCK_MAX].
   The cap is the 8 KB measured best; a larger L1 might want a
   larger block, but that is unmeasured, and a hybrid CPU reports
   the L1 of whichever core type runs get_cache_sizes while
   threads move between both. Defining PASS_BLOCK fixes it
   instead. Any of these settings gives the same scores.

   The byte step D is the passes' total range over PASS_Q_SPAN,
   rounded up, and each byte score is (v - min) / D rounded to
   the nearest integer, so H = passes * floor(D/2) bounds the
   rounding (in the lattice sieve, a span of 128 and of 512 with
   16-bit sums were both slower than 255) */

#ifndef PASS_UNROLL
#define PASS_UNROLL 32
#endif
#define PASS_BLOCK_ROUND 1024	/* a multiple of PASS_UNROLL and PASS_SCAN */
#define PASS_BLOCK_MIN 2048
#define PASS_BLOCK_MAX 8192

#if defined(__GNUC__) || defined(__clang__)
#define PASS_RESTRICT __restrict__
#define PASS_ALIGNED(p) __builtin_assume_aligned((p), \
				PASS_UNROLL < 64 ? PASS_UNROLL : 64)
#elif defined(_MSC_VER)
#define PASS_RESTRICT __restrict
#define PASS_ALIGNED(p) (p)
#else
#define PASS_RESTRICT
#define PASS_ALIGNED(p) (p)
#endif

static INLINE void
pass_add_bytes(uint8 * PASS_RESTRICT b, const uint8 * PASS_RESTRICT c,
		uint32 n)
{
	/* b (aligned) += c with saturation, n bytes (a multiple of
	   PASS_UNROLL) */

	uint32 j;
	uint8 *bb = (uint8 *)PASS_ALIGNED(b);

	for (j = 0; j < n; j++) {
		uint8 a = bb[j];
		uint8 x = (uint8)(a + c[j]);

		bb[j] = (x < a) ? 0xff : x;
	}
}

static INLINE void
pass_add2_bytes(uint8 * PASS_RESTRICT b, const uint8 * PASS_RESTRICT c,
		const uint8 * PASS_RESTRICT d, uint32 n)
{
	/* b (aligned) = c + d with saturation, n bytes */

	uint32 j;
	uint8 *bb = (uint8 *)PASS_ALIGNED(b);

	for (j = 0; j < n; j++) {
		uint8 a = c[j];
		uint8 x = (uint8)(a + d[j]);

		bb[j] = (x < a) ? 0xff : x;
	}
}

void
pass_sieve_init(pass_sieve_t *ps, msieve_obj *obj)
{
	/* on first use (ps zeroed, as root_sieve_init leaves it);
	   later calls keep the buffers, which grow as needed and are
	   shared by every line of both sieves until pass_sieve_free */

#ifdef PASS_BLOCK
	uint32 b = PASS_BLOCK;
#else
	uint32 b = obj->cache_size1 / 4;

	b -= b % PASS_BLOCK_ROUND;
	b = MIN(MAX(b, PASS_BLOCK_MIN), PASS_BLOCK_MAX);
#endif
	if (ps->block != NULL)
		return;
	memset(ps, 0, sizeof(pass_sieve_t));
	ps->block_size = b;
	ps->block = (uint8 *)aligned_malloc(b + PASS_UNROLL + PASS_SCAN, 64);
}

void
pass_sieve_free(pass_sieve_t *ps)
{
	uint32 i;

	for (i = 0; i < MAX_SIEVE_PRIME; i++) {
		free(ps->pass[i].buf);
		free(ps->pass[i].pat8);
		free(ps->pass[i].wheel8);
	}
	aligned_free(ps->block);
	memset(ps, 0, sizeof(pass_sieve_t));
}

void
pass_sieve_add(pass_sieve_t *ps, const uint16 *pat, uint32 M)
{
	/* a pass of the caller's pattern, which must stay put
	   until the line is done */

	sieve_pass_t *sp = ps->pass + ps->num_passes++;

	sp->pat = pat;
	sp->M = M;
}

void
pass_sieve_add_sum(pass_sieve_t *ps, const uint16 * const *pats,
		const uint32 *pers, uint32 num, uint32 prod)
{
	/* a merged pass: the sum of num patterns of periods pers[],
	   over their product prod */

	sieve_pass_t *sp = ps->pass + ps->num_passes++;
	uint32 j, t, r;
	uint16 *w;

	if (sp->cap < prod) {
		free(sp->buf);
		sp->buf = (uint16 *)xmalloc(prod * sizeof(uint16));
		sp->cap = prod;
	}
	w = sp->buf;
	memset(w, 0, prod * sizeof(uint16));
	for (j = 0; j < num; j++) {
		const uint16 *c = pats[j];
		uint32 P = pers[j];

		for (t = r = 0; t < prod; t++) {
			w[t] += c[r];
			if (++r == P)
				r = 0;
		}
	}
	sp->pat = w;
	sp->M = prod;
}

void
pass_sieve_quant(pass_sieve_t *ps)
{
	/* the byte patterns of the passes, and their step */

	uint32 i, t, R = 0, D;
	uint32 mn[MAX_SIEVE_PRIME];
	uint64 m;

	ps->MN = 0;
	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;
		const uint16 *pat = sp->pat;
		uint32 lo = pat[0], hi = pat[0];

		for (t = 1; t < sp->M; t++) {
			lo = MIN(lo, pat[t]);
			hi = MAX(hi, pat[t]);
		}
		mn[i] = lo;
		ps->MN += lo;
		R += hi - lo;
	}
	D = MAX(1, (R + PASS_Q_SPAN - 1) / PASS_Q_SPAN);
	ps->D = D;
	ps->H = ps->num_passes * (D / 2);

	/* q = floor((2*(v - min) + D) / (2*D)), by a multiply: with
	   m = ceil(2^40 / (2*D)) and numerators below 2^18 the
	   product's error is below 2^-22, less than the distance
	   1/(2*D) >= 2^-17 from any noninteger quotient to the next
	   integer, so the floor is exact */

	m = ((1ull << 40) + 2 * D - 1) / (2 * D);
	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;
		const uint16 *pat = sp->pat;

		if (sp->cap8 < sp->M) {
			free(sp->pat8);
			sp->pat8 = (uint8 *)xmalloc(sp->M);
			sp->cap8 = sp->M;
		}
		for (t = 0; t < sp->M; t++) {
			uint32 q = (uint32)(((uint64)(2 * (pat[t] - mn[i]) +
						D) * m) >> 40);
			sp->pat8[t] = (uint8)MIN(q, 255);
		}
	}

	/* the wheels: each byte pattern and its overhang */

	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;
		uint32 M = sp->M;
		uint32 len = M + ps->block_size + PASS_UNROLL + PASS_SCAN;
		uint32 have;
		uint8 *wh;

		if (sp->capw < len) {
			free(sp->wheel8);
			sp->wheel8 = (uint8 *)xmalloc(len);
			sp->capw = len;
		}
		wh = sp->wheel8;
		sp->step = ps->block_size % M;
		memcpy(wh, sp->pat8, M);
		for (have = M; have < len; have *= 2)
			memcpy(wh + have, wh, MIN(have, len - have));
	}
}

void
pass_sieve_start(pass_sieve_t *ps, int64 start)
{
	/* each pass's place for an interval whose first point is
	   start in the patterns' coordinates */

	uint32 i;

	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;
		int64 M = sp->M;

		sp->r = (uint32)(((start % M) + M) % M);
	}
}

void
pass_sieve_block(pass_sieve_t *ps, uint32 len)
{
	/* the byte sums of the next len points into ps->block; the
	   bytes up to the next multiple of PASS_UNROLL and PASS_SCAN
	   are filled too. Each place moves on by a whole block, so
	   len is less than the block size only for the last block
	   before the next pass_sieve_start */

	uint32 i;
	uint32 n = MAX((len + PASS_UNROLL - 1) / PASS_UNROLL * PASS_UNROLL,
			(len + PASS_SCAN - 1) / PASS_SCAN * PASS_SCAN);
	uint8 *blk = ps->block;

	/* the first two passes are summed straight into the block,
	   which saves clearing it and one read of it */
	i = 0;
	if (ps->num_passes >= 2) {
		pass_add2_bytes(blk, ps->pass[0].wheel8 + ps->pass[0].r,
				ps->pass[1].wheel8 + ps->pass[1].r, n);
		i = 2;
	}
	else if (ps->num_passes == 1) {
		memcpy(blk, ps->pass[0].wheel8 + ps->pass[0].r, n);
		i = 1;
	}
	else {
		memset(blk, 0, n);
	}
	for (; i < ps->num_passes; i++)
		pass_add_bytes(blk, ps->pass[i].wheel8 + ps->pass[i].r, n);
	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;

		sp->blk_r = sp->r;
		sp->r = mp_modadd_1(sp->r, sp->step, sp->M);
	}
}

void
pass_sieve_exact(pass_sieve_t *ps, uint32 x, uint32 n, uint16 *out)
{
	/* the exact scores of the n points from x in the current
	   block */

	uint32 i, t;

	memset(out, 0, n * sizeof(uint16));
	for (i = 0; i < ps->num_passes; i++) {
		sieve_pass_t *sp = ps->pass + i;
		uint32 M = sp->M;
		uint32 p = (sp->blk_r + x) % M;
		const uint16 *pat = sp->pat;

		for (t = 0; t < n; t++) {
			out[t] += pat[p];
			if (++p == M)
				p = 0;
		}
	}
}

/*-------------------------------------------------------------------------*/
/* The line sieve's passes. A prime's pattern is its contribution
   array, periodic in its true period (line_period): the smallest
   power of the prime the array repeats with. A prime whose array
   is constant (as when the lattice covers all its powers) gets no
   pass, and its value is added to every score afterwards
   (line_bias). The others with periods up to LINE_MERGE_LIMIT / 2
   are merged by group_sieve_passes within LINE_MERGE_LIMIT
   (default 10000, 0 merges nothing), and the rest are passes of
   their own. Neither changes a score, so the line heap is the
   same; on the 24-input corpus the two save 3% of a line sieve
   run. The 8-bit prefilter is used on every line: on the
   24-input corpus, whose lines are 1e5 to 2e6 points at every
   size, it saved 10% of a line sieve run, against 7% when only
   lines from 2^19 points up used it */

#ifndef LINE_MERGE_LIMIT
#define LINE_MERGE_LIMIT 10000
#endif

static uint32
line_period(sieve_prime_t *sp)
{
	/* the smallest power of the prime the array repeats with.
	   sp->period, from prepare_sieve_*, is one, so only the
	   entries below it need checking: the roots that remain on
	   a lattice often cover every class evenly, which leaves
	   the array constant or of a smaller period */

	uint32 B = sp->period, P = 1, t;
	const uint16 *c = sp->contrib_array;

	for (; P < B; P *= sp->prime) {
		for (t = P; t < B; t++) {
			if (c[t] != c[t - P])
				break;
		}
		if (t == B)
			break;
	}
	return P;
}

static void
line_passes_init(root_sieve_t *rs, uint32 merge_limit)
{
	/* the passes of the line (after prepare_sieve_*) */

	pass_sieve_t *ps = &rs->pass_sieve;
	uint32 i, j, g, k = 0;
	uint32 idx[MAX_SIEVE_PRIME], per[MAX_SIEVE_PRIME];
	uint32 mem[MAX_SIEVE_PRIME], num[MAX_SIEVE_PRIME];
	uint32 prod[MAX_SIEVE_PRIME];
	uint32 n = 0, num_groups;

	pass_sieve_init(ps, rs->data->obj);
	ps->num_passes = 0;
	rs->line_bias = 0;

	for (i = 0; i < rs->num_primes; i++) {
		sieve_prime_t *sp = rs->primes + i;
		uint32 P = line_period(sp);

		if (P == 1) {
			rs->line_bias += sp->contrib_array[0];
			continue;
		}
		if (P <= merge_limit / 2) {
			idx[n] = i;
			per[n++] = P;
			continue;
		}
		pass_sieve_add(ps, sp->contrib_array, P);
	}

	num_groups = group_sieve_passes(per, n, merge_limit,
				PASS_MEMBERS_MAX, mem, num, prod);

	for (g = 0; g < num_groups; k += num[g++]) {
		const uint16 *pats[PASS_MEMBERS_MAX];
		uint32 pers[PASS_MEMBERS_MAX];

		if (num[g] == 1) {
			pass_sieve_add(ps, rs->primes[idx[mem[k]]].
					contrib_array, per[mem[k]]);
			continue;
		}
		for (j = 0; j < num[g]; j++) {
			pats[j] = rs->primes[idx[mem[k + j]]].contrib_array;
			pers[j] = per[mem[k + j]];
		}
		pass_sieve_add_sum(ps, pats, pers, num[g], prod[g]);
	}
}

/*-------------------------------------------------------------------------*/
static void
prepare_sieve_line(root_sieve_t *rs)
{
	uint32 i, j, k;
	sieve_prime_t *primes = rs->primes;
	uint32 num_primes = rs->num_primes;
	sieve_x_t *x = &rs->xdata;

	for (i = 0; i < num_primes; i++) {

		sieve_prime_t *curr_prime = primes + i;
		uint32 num_powers = curr_prime->num_powers;
		uint16 *contrib_array = curr_prime->contrib_array;
		uint32 contrib_array_size = curr_prime->contrib_array_size;

		memset(contrib_array, 0, contrib_array_size * sizeof(uint16));
		curr_prime->period = 1;

		for (j = 0; j < num_powers; j++) {

			sieve_power_t *sp = curr_prime->powers + j;
			uint32 num_roots = sp->num_roots;
			uint32 power = sp->power;
			uint16 contrib = sp->sieve_contrib;

			uint32 xmin_mod;
			uint32 y_mod;
			uint32 z_mod;
			int32 tmpval;

			xmin_mod = mpz_fdiv_ui(x->x_base, power);
			y_mod = mpz_fdiv_ui(rs->curr_y, power);
			tmpval = rs->curr_z % power;
			z_mod = (tmpval < 0) ? tmpval + (int32)power : tmpval;

			for (k = 0; k < num_roots; k++) {
				sieve_root_t *r = sp->roots + k;
				uint32 start;
				uint32 step = r->step;
				uint32 resclass = r->resclass;

				start = mp_modadd_1(y_mod, 
						    resclass * z_mod % power, 
						    power);
				start = mp_modsub_1(r->start, 
						    resclass * start % power, 
						    power);
				start = mp_modsub_1(start, xmin_mod, power);

				if (step != power)
					start = start % step;

				curr_prime->period = MAX(curr_prime->period,
							step);
				while (start < contrib_array_size) {
					contrib_array[start] += contrib;
					start += step;
				}
			}
		}

		curr_prime->contrib_array_offset = 0;

		for (j = 1; j < UNROLL; j++) {
			memcpy(contrib_array + j * contrib_array_size, 
				contrib_array, 
				contrib_array_size * sizeof(uint16));
		}
	}
}

/*-------------------------------------------------------------------------*/
static uint32
fill_contrib_array(root_sieve_t *rs, sieve_power_t *sp,
		uint16 *contrib_array, uint32 contrib_array_size,
		uint32 lattice_mod, uint32 power)
{
	uint32 i, j;
	sieve_x_t *x = &rs->xdata;
	uint16 *inv = rs->sieve_block;
	uint32 num_roots = sp->num_roots;
	uint16 contrib = sp->sieve_contrib;
	uint32 xmin_mod;
	uint32 y_mod;
	uint32 z_mod;
	uint32 resclass_mod;
	int32 tmpval;

	resclass_mod = mpz_tdiv_ui(x->resclass, power);
	xmin_mod = mpz_fdiv_ui(x->x_base, power);
	y_mod = mpz_fdiv_ui(rs->curr_y, power);

	tmpval = rs->curr_z % power;
	z_mod = (tmpval < 0) ? tmpval + (int32)power : tmpval;

	for (i = 0, j = resclass_mod; i < power; i++) {
		inv[j] = i;
		j = mp_modadd_1(j, lattice_mod, power);
	}

	for (i = 0; i < num_roots; i++) {
		sieve_root_t *r = sp->roots + i;
		uint32 start;
		uint32 resclass = r->resclass;

		start = mp_modadd_1(y_mod, 
				    resclass * z_mod % power, 
				    power);
		start = mp_modsub_1(r->start, 
				    resclass * start % power, 
				    power);
		start = mp_modsub_1(start, xmin_mod, power);
		start = inv[start];

		while (start < contrib_array_size) {
			contrib_array[start] += contrib;
			start += power;
		}
	}
	return num_roots ? power : 1;
}

/*-------------------------------------------------------------------------*/
static uint32
fill_contrib_array_special(root_sieve_t *rs, sieve_power_t *sp,
		uint16 *contrib_array, uint32 contrib_array_size,
		uint32 lattice_mod, uint32 power,
		uint32 common_factor)
{
	uint32 i;
	sieve_x_t *x = &rs->xdata;
	uint32 num_roots = sp->num_roots;
	uint16 contrib = sp->sieve_contrib;
	uint32 xmin_mod;
	uint32 y_mod;
	uint32 z_mod;
	uint32 resclass_mod;
	uint32 reduced_lattice = lattice_mod / common_factor;
	uint32 reduced_power = power / common_factor;
	uint32 inv = mp_modinv_1(reduced_lattice, reduced_power);
	uint32 period = 1;
	int32 tmpval;

	resclass_mod = mpz_tdiv_ui(x->resclass, power);
	xmin_mod = mpz_fdiv_ui(x->x_base, power);
	y_mod = mpz_fdiv_ui(rs->curr_y, power);

	tmpval = rs->curr_z % power;
	z_mod = (tmpval < 0) ? tmpval + (int32)power : tmpval;

	for (i = 0; i < num_roots; i++) {
		sieve_root_t *r = sp->roots + i;
		uint32 start;
		uint32 resclass = r->resclass;
		uint32 quot, rem;

		start = mp_modadd_1(y_mod, 
				    resclass * z_mod % power, 
				    power);
		start = mp_modsub_1(r->start, 
				    resclass * start % power, 
				    power);
		start = mp_modsub_1(start, xmin_mod, power);
		start = mp_modsub_1(start, resclass_mod, power);

		quot = start / common_factor;
		rem = start % common_factor;
		if (rem)
			continue;
		start = quot * inv % reduced_power;
		period = reduced_power;

		while (start < contrib_array_size) {
			contrib_array[start] += contrib;
			start += reduced_power;
		}
	}
	return period;
}

/*-------------------------------------------------------------------------*/
static void
prepare_sieve_lattice(root_sieve_t *rs)
{
	uint32 i, j;
	sieve_prime_t *primes = rs->primes;
	uint32 num_primes = rs->num_primes;
	sieve_x_t *x = &rs->xdata;

	for (i = 0; i < num_primes; i++) {

		sieve_prime_t *curr_prime = primes + i;
		uint32 num_powers = curr_prime->num_powers;
		uint16 *contrib_array = curr_prime->contrib_array;
		uint32 contrib_array_size = curr_prime->contrib_array_size;

		memset(contrib_array, 0, contrib_array_size * sizeof(uint16));
		curr_prime->period = 1;

		for (j = 0; j < num_powers; j++) {

			sieve_power_t *sp = curr_prime->powers + j;
			uint32 power = sp->power;
			uint32 common_factor, per;
			uint32 lattice_mod = mpz_tdiv_ui(x->mp_lattice_size,
							power);

			if (lattice_mod == 0)
				continue;

			common_factor = mp_gcd_1(lattice_mod, power);

			if (common_factor == 1) {
				per = fill_contrib_array(rs, sp,
						contrib_array,
						contrib_array_size, 
						lattice_mod, power);
			}
			else {
				per = fill_contrib_array_special(rs, sp,
						contrib_array,
						contrib_array_size, 
						lattice_mod, power,
						common_factor);
			}
			curr_prime->period = MAX(curr_prime->period, per);
		}

		curr_prime->contrib_array_offset = 0;

		for (j = 1; j < UNROLL; j++) {
			memcpy(contrib_array + j * contrib_array_size, 
				contrib_array, 
				contrib_array_size * sizeof(uint16));
		}
	}
}

/*-------------------------------------------------------------------------*/
static double
proj_alpha_change(root_sieve_t *rs)
{
	/* the change in the projective part of alpha caused by
	   the rotation (curr_x + curr_y*X + curr_z*X^2) * (p*X - d),
	   from the fast approximation (p = 2, 3, 5, 7). Rotation
	   only touches a_3 and below, which enter the projective
	   roots mod p^4 and higher, so this is zero unless p^4
	   reaches past the coefficients that rotation leaves alone */

	curr_poly_t *c = rs->curr_poly;
	mpz_poly_t *f = &rs->proj_poly;
	mpz_t *t = &rs->proj_tmp;
	double proj;

	if (rs->proj_base == 0)
		return 0;

	if (f->degree >= 4) {
		int64_2gmp(rs->curr_z, *t);
		mpz_mul(f->coeff[3], c->gmp_p, *t);
		mpz_add(f->coeff[3], f->coeff[3], c->gmp_a[3]);

		mpz_mul(f->coeff[2], c->gmp_d, *t);
		mpz_sub(f->coeff[2], c->gmp_a[2], f->coeff[2]);
		mpz_addmul(f->coeff[2], c->gmp_p, rs->curr_y);
	}

	mpz_set(f->coeff[1], c->gmp_a[1]);
	mpz_submul(f->coeff[1], c->gmp_d, rs->curr_y);
	mpz_addmul(f->coeff[1], c->gmp_p, rs->curr_x);

	mpz_set(f->coeff[0], c->gmp_a[0]);
	mpz_submul(f->coeff[0], c->gmp_d, rs->curr_x);

	analyze_poly_roots_projective_approx(f, &proj);
	return proj - rs->proj_base;
}

/* degree 6 candidates are screened with the ellipsoid region's
   upper bound on their size (see root_sieve_line); 0 sizes every
   candidate with size_min */

#ifndef LINE_SCREEN
#define LINE_SCREEN 1
#endif
#define LINE_SCREEN_MARGIN 0.5

/*-------------------------------------------------------------------------*/
void
root_sieve_line(root_sieve_t *rs)
{
	uint32 i;
	sieve_x_t *x = &rs->xdata;
	uint32 worst_score = 0;
	line_score_heap_t line_heap;
	pass_sieve_t *ps = &rs->pass_sieve;
	uint32 len;
	uint32 off, g, t, qmin;
	uint16 ex[PASS_SCAN];

	if (mpz_cmp_ui(x->mp_lattice_size, 1) == 0)
		prepare_sieve_line(rs);
	else
		prepare_sieve_lattice(rs);
	line_passes_init(rs, LINE_MERGE_LIMIT);

	/* whole blocks: the line may run a little past the size
	   bound, which costs nothing */

	len = (x->x_blocks / ps->block_size + 1) * ps->block_size;
	pass_sieve_quant(ps);
	pass_sieve_start(ps, 0);

	line_heap.num_entries = 0;
	qmin = pass_sieve_qmin(ps, worst_score);

	for (off = 0; off < len; off += ps->block_size) {
		pass_sieve_block(ps, ps->block_size);

		for (g = 0; g < ps->block_size; g += PASS_SCAN) {
			if (qmin > 0 && !pass_group_any(ps->block + g, qmin))
				continue;

			pass_sieve_exact(ps, g, PASS_SCAN, ex);
			for (t = 0; t < PASS_SCAN; t++) {
				uint32 score = ex[t];

				if (score < worst_score)
					continue;
				save_line_score(&line_heap, off + g + t, score);
				if (line_heap.num_entries == LINE_HEAP_SIZE) {
					worst_score = line_heap.
						entries[0].score;
					qmin = pass_sieve_qmin(ps, worst_score);
				}
			}
		}
	}

	for (i = 0; i < line_heap.num_entries; i++) {
		line_score_t *entry = line_heap.entries + i;
		double alpha = rs->random_root_score - 
				(rs->sieve_bias + 
				(double)(entry->score + rs->line_bias +
					x->curr_score) / 
						LOG_SCALE_FACTOR); 
		dpoly_t apoly = rs->apoly;
		double size_score, best_skew, best_xlate;

		mpz_add(rs->curr_x, x->x_base, x->resclass);
		mpz_addmul_ui(rs->curr_x, x->mp_lattice_size, entry->x_off);

		alpha += proj_alpha_change(rs);
		if (alpha > ROOT_SCORE_COARSE_MIN)
			continue;

		apoly.coeff[3] += rs->dbl_p * (double)(rs->curr_z);
		apoly.coeff[2] -= rs->dbl_d * (double)(rs->curr_z);

		apoly.coeff[2] += rs->dbl_p * mpz_get_d(rs->curr_y);
		apoly.coeff[1] -= rs->dbl_d * mpz_get_d(rs->curr_y);

		apoly.coeff[1] += rs->dbl_p * mpz_get_d(rs->curr_x);
		apoly.coeff[0] -= rs->dbl_d * mpz_get_d(rs->curr_x);

#if LINE_SCREEN
		/* degree 6: the ellipsoid region gives an upper bound on
		   the size (its smallest value at the ellipsoids' skew and
		   translation; median 0.02-0.03 nats above the true size,
		   99% within 0.19). When the heap is full, a candidate
		   whose score with that bound is more than
		   LINE_SCREEN_MARGIN beyond the heap's worst is skipped:
		   on 4 RSA-768 inputs this skipped 44-76% of candidates
		   and lost no heap entry. The others start size_min's
		   Newton steps from that skew and translation instead of
		   its coarse scan (the same size on 99-100% of them) */

		if (rs->apoly.degree == 6 && rs->ell.num > 0) {
			root_heap_t *heap = &rs->root_heap;
			double cc[3], eu, et, fe;

			cc[0] = mpz_get_d(rs->curr_x);
			cc[1] = mpz_get_d(rs->curr_y);
			cc[2] = (double)rs->curr_z;
			fe = ell_region_size(&rs->ell, cc, &eu, &et);
			if (heap->num_entries == heap->max_entries &&
			    rs->data->rank_size_weight * 0.5 * log(fe) +
					alpha > heap->entries[0].score +
					LINE_SCREEN_MARGIN)
				continue;
			size_score = size_min_from(&apoly, eu, et,
						&best_skew, &best_xlate);
		}
		else
#endif
			size_score = size_min(&apoly, &best_skew,
						&best_xlate);

		if (size_score <= rs->min_norm)
			continue;

		save_rotation(&rs->root_heap, rs->curr_x, rs->curr_y, 
				rs->curr_z, rs->data->rank_size_weight *
				log(size_score) + alpha, log(size_score));
	}
}
