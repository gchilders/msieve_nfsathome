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

/*-------------------------------------------------------------------------*/
/* Degree 6 isolated rotations: a collision search over residue
   classes, after the stage 1 collision search. Optional, off by
   default ('isolated_caps=' in the options); the C version of the
   Python prototype polysize-work/isolated/mitm.py, kept as a
   starting implementation.

   The hybrid root sieve finds about the best rotations that exist on
   most inputs, but on some the predicted best (the expected count of
   points with alpha <= x, summed over every plane) is 0.2-0.3 lower
   than the hybrid's best, at 5-50 times the input's size: inside the
   line sieve's caps, where it samples sparsely, and beyond the
   lattice sieve's. Such points are isolated: no coset or line holds
   many of them. Per cap:

   - The region is a union of ellipsoids (ell_region_grow). Every
     plane c2 = z within it gets its area (the union of its
     ellipsoids' cross sections) and its distribution of alpha to
     100 (the convolution of the per-prime score grids'
     histograms, which depend on z only through z mod p^k and are
     cached per residue). The count-1 level x1 is where the planes'
     summed expected counts reach 1, and the isolated_planes planes
     with the most expected count below x1 are searched.
   - On a plane each prime power q in 16, 9, 5, 7, ..., 31 fixes a
     class (a0, a1) of (c0, c1) mod q, scored by the mean of its
     cells' scores over lifts mod p^k; by CRT a combination is one
     class mod L = prod q (about 2^42), wider than any plane's c1
     extent. The prime powers are split in two halves; each half's
     best N combinations (a beam over its primes, exact for the
     best N since scores add) carry their residues mod L.
   - A pair matches when its c1 residue falls in the plane's c1
     range (one half sorted by c1 residue, a window per entry of
     the other), which leaves one line c1 per pair; N is set so
     that about ISO_PAIRS pairs match. The best ISO_LINES pairs by
     summed class score have the points c0 = residue mod L of their
     line inside the region scored exactly: alpha to 100 from the
     grids, the best ISO_PER_LINE per line then sized from the
     ellipsoids.
   - The best ISO_KEEP points of all caps are sized exactly
     (size_min), scored with alpha to ROOT_RESCORE_BOUND as the
     heap's rescoring does (scores with alpha to 100 are about 2
     higher and would never displace a sieve hit), and go to the
     root heap, whose optimize_final finishes them with the
     sieves' rotations.

   On 38 degree 6 inputs (13 RSA-768, 25 rsa240) the prototype's
   points alone, at caps around the predicted optimum, gave a best
   Murphy E 1.019 times the hybrid's (geomean; 25 better), 1.068 on
   the 9 inputs where the hybrid's best was more than 0.15 above the
   predicted best and 1.003 on the others; with the hybrid's heap
   1.044. A 3D version (classes of (c0, c1, c2) mod L, per
   ellipsoid of the region) finds nothing: c2 spans only a few
   dozen planes, so its index mod L is wasted. Choosing the caps
   (and whether to run at all) from the prediction is left open;
   the caps are given in the options */

#define ISO_NUM_PRIMES 25
#define ISO_NUM_Q 11
#define ISO_HALF_A 6		/* the first 6 prime powers are half A */
#define ISO_TOP_CLASSES 64	/* classes per prime power in the beams */
#define ISO_PAIRS 2000000.0	/* matching pairs aimed for per plane */
#define ISO_LINES 3000		/* best pairs per plane whose lines are
				   scored */
#define ISO_PER_LINE 4		/* points per line sized */
#define ISO_KEEP 200		/* points sized exactly, to the heap */
#define ISO_BEAM_MIN 1000
#define ISO_BEAM_MAX 300000
#define ISO_MAX_LINE_PTS (1 << 18)
#define ISO_GRID 0.01		/* histogram bins for the ranking */
#define ISO_AREA_SAMPLES 64	/* c1 samples for a plane's area */
#define ISO_MAX_M 169		/* the largest modulus p^k */

static const uint32 iso_primes[ISO_NUM_PRIMES] = {
	2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
	53, 59, 61, 67, 71, 73, 79, 83, 89, 97
};

/* the powers of each prime the score grids resolve (as the
   lattice sieve's) */

static const uint32 iso_powers[ISO_NUM_PRIMES] = {
	6, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
	1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

/* the class modulus of each of the first ISO_NUM_Q primes */

static const uint32 iso_q[ISO_NUM_Q] = {
	16, 9, 5, 7, 11, 13, 17, 19, 23, 29, 31
};

typedef struct {
	uint32 n;
	int32 *bin;
	double *w;
} iso_hist_t;

typedef struct {
	int32 lo;		/* bin of pmf[0] */
	uint32 n;
	double *pmf;
} iso_dist_t;

typedef struct {
	uint32 p, k, m;
	uint32 fm[7];		/* the input's f mod m */
	uint32 lm[2];		/* g mod m */
	iso_hist_t *hist;	/* per residue of z mod m, n = 0 until
				   built */
	double *grid;		/* m*m scores on the plane searched */
} iso_prime_t;

typedef struct {
	double s;
	uint64 r0, r1;		/* residues of c0 and c1 mod L */
} iso_ent_t;

typedef struct {
	double key;
	uint32 a, b;
} iso_item_t;

typedef struct {
	double score;		/* weight * log size + alpha */
	double alpha;
	uint64 r0;		/* c0 = r0 + j * L */
	int64 j, c1, z;
	double cap;
} iso_point_t;

typedef struct {
	int64 z;
	double area;
	double c1lo, c1hi;
	double mass;		/* expected count below the count-1 level */
	iso_dist_t d;
} iso_plane_t;

typedef struct {
	msieve_obj *obj;
	uint32 deg;
	iso_prime_t P[ISO_NUM_PRIMES];
	double const_term;
	double weight;
	uint64 L;
	uint64 e[ISO_NUM_Q];	/* CRT idempotents mod L */

	uint32 *cnt, *nq;	/* score grid scratch */
	double *score;
	int32 *bins;
	double *ivs;		/* interval scratch for plane areas */
	uint32 ivs_alloc;

	iso_point_t *pts;
	uint32 num_pts, alloc_pts;
} iso_t;

/*-------------------------------------------------------------------------*/
static void
iso_heap_push(iso_item_t *h, uint32 *n, iso_item_t e)
{
	/* min-heap on key */

	uint32 i = (*n)++;

	while (i > 0 && h[(i - 1) / 2].key > e.key) {
		h[i] = h[(i - 1) / 2];
		i = (i - 1) / 2;
	}
	h[i] = e;
}

static iso_item_t
iso_heap_pop(iso_item_t *h, uint32 *n)
{
	iso_item_t top = h[0];
	iso_item_t last = h[--(*n)];
	uint32 i = 0, c;

	if (*n == 0)
		return top;
	while ((c = 2 * i + 1) < *n) {
		if (c + 1 < *n && h[c + 1].key < h[c].key)
			c++;
		if (last.key <= h[c].key)
			break;
		h[i] = h[c];
		i = c;
	}
	h[i] = last;
	return top;
}

/*-------------------------------------------------------------------------*/
static int
iso_cmp_int(const void *x, const void *y)
{
	int32 a = *(const int32 *)x;
	int32 b = *(const int32 *)y;
	return (a > b) - (a < b);
}

static int
iso_cmp_double(const void *x, const void *y)
{
	double a = *(const double *)x;
	double b = *(const double *)y;
	return (a > b) - (a < b);
}

static int
iso_cmp_ent_r1(const void *x, const void *y)
{
	uint64 a = ((const iso_ent_t *)x)->r1;
	uint64 b = ((const iso_ent_t *)y)->r1;
	return (a > b) - (a < b);
}

static int
iso_cmp_plane_mass(const void *x, const void *y)
{
	double a = ((const iso_plane_t *)x)->mass;
	double b = ((const iso_plane_t *)y)->mass;
	return (a < b) - (a > b);
}

static int
iso_cmp_point(const void *x, const void *y)
{
	const iso_point_t *a = (const iso_point_t *)x;
	const iso_point_t *b = (const iso_point_t *)y;
	return (a->score > b->score) - (a->score < b->score);
}

static uint32
iso_mod(int64 x, uint32 m)
{
	int64 r = x % (int64)m;
	return (uint32)(r < 0 ? r + m : r);
}

/*-------------------------------------------------------------------------*/
static void
iso_init(iso_t *I, poly_rootopt_t *data, curr_poly_t *c)
{
	uint32 i, j;
	uint64 Lq;

	memset(I, 0, sizeof(iso_t));
	I->obj = data->obj;
	I->deg = data->degree;
	I->weight = data->rank_size_weight;

	for (i = 0; i < ISO_NUM_PRIMES; i++) {
		iso_prime_t *P = I->P + i;
		uint32 p = iso_primes[i];

		P->p = p;
		P->k = iso_powers[i];
		for (j = 1, P->m = p; j < P->k; j++)
			P->m *= p;
		for (j = 0; j <= I->deg; j++)
			P->fm[j] = mpz_fdiv_ui(c->gmp_a[j], P->m);
		P->lm[0] = mpz_fdiv_ui(c->gmp_lina[0], P->m);
		P->lm[1] = mpz_fdiv_ui(c->gmp_lina[1], P->m);
		P->hist = (iso_hist_t *)xcalloc(P->m, sizeof(iso_hist_t));
		P->grid = (double *)xmalloc(P->m * P->m * sizeof(double));
		I->const_term += log((double)p) / (p - 1);
	}

	I->L = 1;
	for (i = 0; i < ISO_NUM_Q; i++)
		I->L *= iso_q[i];
	for (i = 0; i < ISO_NUM_Q; i++) {
		uint32 q = iso_q[i];

		Lq = I->L / q;
		I->e[i] = Lq * mp_modinv_1((uint32)(Lq % q), q) % I->L;
	}

	I->cnt = (uint32 *)xmalloc(ISO_MAX_M * ISO_MAX_M * sizeof(uint32));
	I->nq = (uint32 *)xmalloc(ISO_MAX_M * ISO_MAX_M * sizeof(uint32));
	I->score = (double *)xmalloc(ISO_MAX_M * ISO_MAX_M * sizeof(double));
	I->bins = (int32 *)xmalloc(ISO_MAX_M * ISO_MAX_M * sizeof(int32));
}

static void
iso_free(iso_t *I)
{
	uint32 i, j;

	for (i = 0; i < ISO_NUM_PRIMES; i++) {
		iso_prime_t *P = I->P + i;

		for (j = 0; j < P->m; j++) {
			free(P->hist[j].bin);
			free(P->hist[j].w);
		}
		free(P->hist);
		free(P->grid);
	}
	free(I->cnt);
	free(I->nq);
	free(I->score);
	free(I->bins);
	free(I->ivs);
	free(I->pts);
}

/*-------------------------------------------------------------------------*/
static void
iso_grid(iso_t *I, uint32 i, uint32 r, double *score)
{
	/* prime i's score grid on the planes z = r mod m: the
	   plane's polynomial is f + z*x^2*g */

	iso_prime_t *P = I->P + i;
	uint32 m = P->m;
	uint32 fm[7];

	memcpy(fm, P->fm, sizeof(fm));
	fm[2] = (uint32)((fm[2] + (uint64)r * P->lm[0]) % m);
	fm[3] = (uint32)((fm[3] + (uint64)r * P->lm[1]) % m);
	lat_score_grid(P->p, P->k, fm, I->deg, P->lm, I->cnt, I->nq,
			score);
}

static iso_hist_t *
iso_hist(iso_t *I, uint32 i, int64 z)
{
	/* the histogram of prime i's grid on the plane z, built
	   once per residue */

	iso_prime_t *P = I->P + i;
	uint32 r = iso_mod(z, P->m);
	iso_hist_t *h = P->hist + r;
	uint32 j, n, num = P->m * P->m;
	int32 *bins = I->bins;

	if (h->n > 0)
		return h;

	iso_grid(I, i, r, I->score);
	for (j = 0; j < num; j++)
		bins[j] = (int32)floor(I->score[j] / ISO_GRID + 0.5);
	qsort(bins, num, sizeof(int32), iso_cmp_int);
	for (j = n = 0; j < num; j++)
		n += (j == 0 || bins[j] != bins[j - 1]);
	h->bin = (int32 *)xmalloc(n * sizeof(int32));
	h->w = (double *)xmalloc(n * sizeof(double));
	for (j = n = 0; j < num; j++) {
		if (n > 0 && h->bin[n - 1] == bins[j]) {
			h->w[n - 1] += 1.0 / num;
		}
		else {
			h->bin[n] = bins[j];
			h->w[n++] = 1.0 / num;
		}
	}
	h->n = n;
	return h;
}

static void
iso_dist_conv(iso_dist_t *d, const iso_hist_t *h)
{
	uint32 i, j;
	int32 hlo = h->bin[0];
	uint32 n = d->n + (h->bin[h->n - 1] - hlo);
	double *pmf = (double *)xcalloc(n, sizeof(double));

	for (j = 0; j < h->n; j++) {
		double w = h->w[j];
		double *out = pmf + (h->bin[j] - hlo);

		for (i = 0; i < d->n; i++)
			out[i] += w * d->pmf[i];
	}
	free(d->pmf);
	d->pmf = pmf;
	d->n = n;
	d->lo += hlo;
}

static void
iso_plane_dist(iso_t *I, int64 z, iso_dist_t *d)
{
	/* the plane's distribution of alpha to 100 (less the
	   constant term), in bins of ISO_GRID */

	uint32 i;

	d->lo = 0;
	d->n = 1;
	d->pmf = (double *)xmalloc(sizeof(double));
	d->pmf[0] = 1;
	for (i = 0; i < ISO_NUM_PRIMES; i++)
		iso_dist_conv(d, iso_hist(I, i, z));
}

/*-------------------------------------------------------------------------*/
static uint32
iso_plane_geom(iso_t *I, ell_region_t *R, iso_plane_t *pl)
{
	/* the plane's c1 range and area from the forms of the
	   ellipsoids that meet it (c0 interval at c1: center
	   f0 + f1*c1, squared half width f3 - f4*(c1 - f2)^2) */

	uint32 i, s, n;
	double base[3], dir[3] = {1, 0, 0};
	double lo, hi, dy, area = 0;

	base[0] = 0;
	base[1] = 0;
	base[2] = (double)pl->z;
	ell_region_range(R, base, dir, &lo, &hi);

	pl->c1lo = 1e300;
	pl->c1hi = -1e300;
	for (i = 0; i < R->num_form; i++) {
		const double *f = R->form + 5 * i;
		double half;

		if (!(f[3] > 0) || !(f[4] > 0))
			continue;
		half = sqrt(f[3] / f[4]);
		pl->c1lo = MIN(pl->c1lo, f[2] - half);
		pl->c1hi = MAX(pl->c1hi, f[2] + half);
	}
	pl->area = 0;
	if (pl->c1lo >= pl->c1hi)
		return 0;

	if (I->ivs_alloc < R->num_form) {
		I->ivs_alloc = R->num_form;
		I->ivs = (double *)xrealloc(I->ivs,
				2 * I->ivs_alloc * sizeof(double));
	}
	dy = (pl->c1hi - pl->c1lo) / ISO_AREA_SAMPLES;
	for (s = 0; s < ISO_AREA_SAMPLES; s++) {
		double y = pl->c1lo + (s + 0.5) * dy;
		double end = -1e300, len = 0;

		for (i = n = 0; i < R->num_form; i++) {
			const double *f = R->form + 5 * i;
			double d = y - f[2];
			double h2 = f[3] - f[4] * d * d;
			double cc, h;

			if (!(h2 > 0))
				continue;
			cc = f[0] + f[1] * y;
			h = sqrt(h2);
			I->ivs[2 * n] = cc - h;
			I->ivs[2 * n + 1] = cc + h;
			n++;
		}
		qsort(I->ivs, n, 2 * sizeof(double), iso_cmp_double);
		for (i = 0; i < n; i++) {
			double a = I->ivs[2 * i], b = I->ivs[2 * i + 1];

			if (b <= end)
				continue;
			len += b - MAX(a, end);
			end = b;
		}
		area += len * dy;
	}
	pl->area = area;
	return (area > 0);
}

/*-------------------------------------------------------------------------*/
static uint32
iso_beam(iso_t *I, uint32 first, uint32 last, uint32 N,
		iso_ent_t *cur, iso_ent_t *next)
{
	/* the best N combinations of classes of the prime powers
	   first..last-1, in cur (sorted by score); next is scratch
	   of N entries. Each step merges the current list (sorted)
	   with one prime power's best classes (sorted): a heap
	   holds one cursor per class */

	uint32 i, j, ncur = 1, nc, nh, nout;
	double cs[ISO_TOP_CLASSES];
	uint64 d0[ISO_TOP_CLASSES], d1[ISO_TOP_CLASSES];
	iso_item_t heap[ISO_TOP_CLASSES];
	double *keys = (double *)xmalloc(ISO_MAX_M * ISO_MAX_M *
					2 * sizeof(double));

	cur[0].s = 0;
	cur[0].r0 = cur[0].r1 = 0;

	for (i = first; i < last; i++) {
		iso_prime_t *P = I->P + i;
		uint32 q = iso_q[i], m = P->m, a0, a1, c0, c1;
		double scale = (double)q * q / ((double)m * m);

		/* class scores: the mean of the cells over lifts,
		   with their indices, sorted */

		for (j = 0; j < q * q; j++) {
			keys[2 * j] = 0;
			keys[2 * j + 1] = j;
		}
		for (c0 = 0; c0 < m; c0++) {
			for (c1 = 0; c1 < m; c1++) {
				keys[2 * ((c0 % q) * q + c1 % q)] +=
						P->grid[c0 * m + c1];
			}
		}
		for (j = 0; j < q * q; j++)
			keys[2 * j] *= scale;
		qsort(keys, q * q, 2 * sizeof(double), iso_cmp_double);
		nc = MIN(ISO_TOP_CLASSES, q * q);
		for (j = 0; j < nc; j++) {
			uint32 idx = (uint32)keys[2 * j + 1];

			a0 = idx / q;
			a1 = idx % q;
			cs[j] = keys[2 * j];
			d0[j] = (uint64)a0 * I->e[i] % I->L;
			d1[j] = (uint64)a1 * I->e[i] % I->L;
		}

		/* merge */

		for (j = nh = 0; j < nc; j++) {
			iso_item_t e;

			e.key = cur[0].s + cs[j];
			e.a = 0;
			e.b = j;
			iso_heap_push(heap, &nh, e);
		}
		nout = 0;
		while (nh > 0 && nout < N) {
			iso_item_t e = iso_heap_pop(heap, &nh);
			iso_ent_t *src = cur + e.a;
			iso_ent_t *dst = next + nout++;

			dst->s = e.key;
			dst->r0 = src->r0 + d0[e.b];
			if (dst->r0 >= I->L)
				dst->r0 -= I->L;
			dst->r1 = src->r1 + d1[e.b];
			if (dst->r1 >= I->L)
				dst->r1 -= I->L;
			if (e.a + 1 < ncur) {
				e.a++;
				e.key = cur[e.a].s + cs[e.b];
				iso_heap_push(heap, &nh, e);
			}
		}
		memcpy(cur, next, nout * sizeof(iso_ent_t));
		ncur = nout;
	}
	free(keys);
	return ncur;
}

/*-------------------------------------------------------------------------*/
static void
iso_add_point(iso_t *I, iso_point_t *p)
{
	if (I->num_pts == I->alloc_pts) {
		I->alloc_pts = MAX(1024, 2 * I->alloc_pts);
		I->pts = (iso_point_t *)xrealloc(I->pts,
				I->alloc_pts * sizeof(iso_point_t));
	}
	I->pts[I->num_pts++] = *p;
}

static uint32
iso_search_plane(iso_t *I, ell_region_t *R, iso_plane_t *pl, double cap,
		uint32 *num_pairs, uint32 *beam_size)
{
	/* the collision search on one plane; returns the number
	   of points added, or (uint32)-1 if too many pairs match */

	uint32 i, j, k, na, nb, N, nh, added = 0;
	uint64 L = I->L, bm, w;
	int64 z = pl->z, base;
	double W1 = pl->c1hi - pl->c1lo;
	double total = 0;
	iso_ent_t *A, *B, *tmp;
	iso_item_t *heap;

	for (i = 0; i < ISO_NUM_PRIMES; i++)
		iso_grid(I, i, iso_mod(z, I->P[i].m), I->P[i].grid);

	N = (uint32)MIN(ISO_BEAM_MAX, MAX(ISO_BEAM_MIN,
			sqrt(ISO_PAIRS * (double)L / MAX(W1, 1.0))));
	*beam_size = N;
	A = (iso_ent_t *)xmalloc(N * sizeof(iso_ent_t));
	B = (iso_ent_t *)xmalloc(N * sizeof(iso_ent_t));
	tmp = (iso_ent_t *)xmalloc(N * sizeof(iso_ent_t));
	na = iso_beam(I, 0, ISO_HALF_A, N, A, tmp);
	nb = iso_beam(I, ISO_HALF_A, ISO_NUM_Q, N, B, tmp);
	free(tmp);
	qsort(A, na, sizeof(iso_ent_t), iso_cmp_ent_r1);

	/* a pair matches when (a1 + b1) mod L is in [base, base + w]
	   mod L: a1 in [lo, lo + w] mod L, lo = (base - b1) mod L */

	base = (int64)floor(pl->c1lo);
	w = (uint64)ceil(W1);
	bm = (uint64)(((base % (int64)L) + (int64)L) % (int64)L);

	for (k = 0; k < 2; k++) {
		nh = 0;
		heap = NULL;
		if (k == 1) {
			if (total > 4 * ISO_PAIRS) {
				*num_pairs = (uint32)MIN(total, 4e9);
				free(A);
				free(B);
				return (uint32)(-1);
			}
			heap = (iso_item_t *)xmalloc(ISO_LINES *
						sizeof(iso_item_t));
		}
		for (j = 0; j < nb; j++) {
			uint64 lo = (bm + L - B[j].r1) % L;
			uint64 hi = lo + w;
			uint64 seg[2][2];
			uint32 s, nseg = 1;

			seg[0][0] = lo;
			seg[0][1] = MIN(hi, L - 1);
			if (hi >= L) {
				seg[1][0] = 0;
				seg[1][1] = hi - L;
				nseg = 2;
			}
			for (s = 0; s < nseg; s++) {
				uint32 a, lo_i = 0, hi_i = na;

				/* first a1 >= seg lo */
				while (lo_i < hi_i) {
					uint32 mid = (lo_i + hi_i) / 2;
					if (A[mid].r1 < seg[s][0])
						lo_i = mid + 1;
					else
						hi_i = mid;
				}
				for (a = lo_i; a < na &&
						A[a].r1 <= seg[s][1]; a++) {
					iso_item_t e;

					if (k == 0) {
						total += 1;
						continue;
					}

					/* keep the ISO_LINES best: a
					   min-heap on minus the score */

					e.key = -(A[a].s + B[j].s);
					e.a = a;
					e.b = j;
					if (nh < ISO_LINES) {
						iso_heap_push(heap, &nh, e);
					}
					else if (e.key > heap[0].key) {
						iso_heap_pop(heap, &nh);
						iso_heap_push(heap, &nh, e);
					}
				}
			}
		}
	}
	*num_pairs = (uint32)total;

	/* the lines of the kept pairs */

	for (k = 0; k < nh; k++) {
		iso_ent_t *ea = A + heap[k].a;
		iso_ent_t *eb = B + heap[k].b;
		uint64 r1 = (ea->r1 + eb->r1) % L;
		uint64 r0 = (ea->r0 + eb->r0) % L;
		int64 c1 = base + (int64)((r1 + L - bm) % L);
		double lo, hi, b3[3], dir[3] = {1, 0, 0};
		double Ld = (double)L;
		int64 jlo, jhi, j0, n, t;
		uint32 res[ISO_NUM_PRIMES], step[ISO_NUM_PRIMES];
		uint32 c1m[ISO_NUM_PRIMES];
		iso_point_t best[ISO_PER_LINE];
		uint32 nbest = 0;

		if ((double)c1 > pl->c1hi)
			continue;
		b3[0] = 0;
		b3[1] = (double)c1;
		b3[2] = (double)z;
		if (!ell_region_range(R, b3, dir, &lo, &hi))
			continue;
		jlo = (int64)ceil((lo - (double)r0) / Ld);
		jhi = (int64)floor((hi - (double)r0) / Ld);
		if (jlo > jhi)
			continue;
		n = MIN(jhi - jlo + 1, ISO_MAX_LINE_PTS);
		j0 = jlo;
		if (n < jhi - jlo + 1) {
			/* centered on the line's middle */
			j0 = jlo + (jhi - jlo) / 2 - n / 2;
		}

		for (i = 0; i < ISO_NUM_PRIMES; i++) {
			uint32 m = I->P[i].m;

			step[i] = (uint32)(L % m);
			res[i] = (uint32)((r0 % m + (uint64)iso_mod(j0, m) *
					step[i]) % m);
			c1m[i] = iso_mod(c1, m);
		}

		for (t = 0; t < n; t++) {
			double alpha = I->const_term;
			uint32 worst;

			for (i = 0; i < ISO_NUM_PRIMES; i++) {
				uint32 m = I->P[i].m;

				alpha += I->P[i].grid[res[i] * m + c1m[i]];
				res[i] += step[i];
				if (res[i] >= m)
					res[i] -= m;
			}

			/* the line's ISO_PER_LINE best by alpha */

			if (nbest < ISO_PER_LINE) {
				worst = nbest++;
			}
			else {
				for (i = 1, worst = 0; i < ISO_PER_LINE; i++) {
					if (best[i].alpha > best[worst].alpha)
						worst = i;
				}
				if (alpha >= best[worst].alpha)
					continue;
			}
			best[worst].alpha = alpha;
			best[worst].j = j0 + t;
		}

		for (i = 0; i < nbest; i++) {
			iso_point_t *p = best + i;
			double c[3], u, tt, f;

			p->r0 = r0;
			p->c1 = c1;
			p->z = z;
			p->cap = cap;
			c[0] = (double)r0 + (double)p->j * Ld;
			c[1] = (double)c1;
			c[2] = (double)z;
			f = ell_region_size(R, c, &u, &tt);
			p->score = I->weight * 0.5 * log(f) + p->alpha;
			iso_add_point(I, p);
			added++;
		}
	}

	free(heap);
	free(A);
	free(B);
	return added;
}

/*-------------------------------------------------------------------------*/
static void
iso_run_cap(iso_t *I, poly_rootopt_t *data, curr_poly_t *c,
		double initial_norm, double cap)
{
	uint32 i, num, chosen;
	msieve_obj *obj = data->obj;
	double bound = cap * cap * initial_norm * initial_norm;
	double t0 = get_cpu_time();
	ell_region_t R;
	iso_plane_t *pl;
	int64 z;
	int32 glo, ghi, x1;
	double *cnt, sum;

	memset(&R, 0, sizeof(R));
	ell_region_grow(&R, c, initial_norm, bound, 256);
	if (R.num == 0 || R.zhi < R.zlo) {
		ell_region_free(&R);
		return;
	}

	/* every plane's area and distribution */

	pl = (iso_plane_t *)xcalloc(R.zhi - R.zlo + 1, sizeof(iso_plane_t));
	for (z = R.zlo, num = 0; z <= R.zhi; z++) {
		iso_plane_t *p = pl + num;

		p->z = z;
		if (!iso_plane_geom(I, &R, p))
			continue;
		iso_plane_dist(I, z, &p->d);
		num++;
	}
	if (num == 0) {
		free(pl);
		ell_region_free(&R);
		return;
	}

	/* the count-1 level: where the expected counts summed
	   over the planes reach 1 */

	glo = pl[0].d.lo;
	ghi = pl[0].d.lo + (int32)pl[0].d.n;
	for (i = 1; i < num; i++) {
		glo = MIN(glo, pl[i].d.lo);
		ghi = MAX(ghi, pl[i].d.lo + (int32)pl[i].d.n);
	}
	cnt = (double *)xcalloc(ghi - glo, sizeof(double));
	for (i = 0; i < num; i++) {
		iso_plane_t *p = pl + i;
		uint32 t;

		for (t = 0; t < p->d.n; t++)
			cnt[p->d.lo - glo + t] += p->area * p->d.pmf[t];
	}
	for (x1 = 0, sum = 0; x1 < ghi - glo - 1; x1++) {
		sum += cnt[x1];
		if (sum >= 1.0)
			break;
	}
	x1 += glo;
	free(cnt);

	for (i = 0; i < num; i++) {
		iso_plane_t *p = pl + i;
		int32 t;

		for (t = 0, sum = 0; t < (int32)p->d.n &&
				p->d.lo + t <= x1; t++)
			sum += p->d.pmf[t];
		p->mass = p->area * sum;
		free(p->d.pmf);
	}
	qsort(pl, num, sizeof(iso_plane_t), iso_cmp_plane_mass);
	chosen = MIN(num, MAX(data->isolated_planes, 1));

	logprintf(obj, "isolated search: cap %g, c2 in [%" PRId64 ", %"
			PRId64 "], %u planes, %u ellipsoids, count-1 "
			"alpha %.3f; ranking %.1fs\n", cap, R.zlo, R.zhi,
			num, R.num, I->const_term + x1 * ISO_GRID,
			get_cpu_time() - t0);

	for (i = 0; i < chosen; i++) {
		iso_plane_t *p = pl + i;
		double ts = get_cpu_time();
		uint32 n0 = I->num_pts, pairs = 0, beam = 0, added;
		double best = 1e300;

		added = iso_search_plane(I, &R, p, cap, &pairs, &beam);
		if (added == (uint32)(-1)) {
			logprintf(obj, "   plane %" PRId64 ": %u pairs, "
				"too many; skipped\n", p->z, pairs);
			continue;
		}
		for (; n0 < I->num_pts; n0++)
			best = MIN(best, I->pts[n0].score);
		logprintf(obj, "   plane %" PRId64 ": c1 width 2^%.1f, "
			"beam %u, %u pairs, %u points, best approx "
			"score %.3f; %.1fs\n", p->z,
			log2(MAX(p->c1hi - p->c1lo, 1)), beam, pairs,
			added, added ? best : 0, get_cpu_time() - ts);
		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;
	}

	free(pl);
	ell_region_free(&R);
}

/*-------------------------------------------------------------------------*/
void
isolated_search_run(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm)
{
	uint32 i, num;
	msieve_obj *obj = data->obj;
	iso_t I;
	double t0 = get_cpu_time();
	double best_score = 1e300, best_size = 0, best_alpha = 0;
	mpz_t tmp;

	if (data->degree != 6 || data->num_isolated_caps == 0)
		return;

	iso_init(&I, data, c);
	for (i = 0; i < data->num_isolated_caps; i++) {
		iso_run_cap(&I, data, c, initial_norm,
				data->isolated_caps[i]);
		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;
	}

	/* the best distinct points, sized exactly, to the root
	   heap */

	mpz_init(tmp);
	qsort(I.pts, I.num_pts, sizeof(iso_point_t), iso_cmp_point);
	for (i = num = 0; i < I.num_pts && num < ISO_KEEP; i++) {
		iso_point_t *p = I.pts + i;
		dpoly_t apoly = rs->apoly;
		double c0d, size, score, alpha, best_skew, best_xlate;
		uint32 j, dup = 0;

		for (j = 0; j < i && !dup; j++) {
			iso_point_t *o = I.pts + j;

			dup = (o->r0 == p->r0 && o->j == p->j &&
				o->c1 == p->c1 && o->z == p->z);
		}
		if (dup)
			continue;
		num++;

		c0d = (double)p->r0 + (double)p->j * (double)I.L;
		apoly.coeff[3] += rs->dbl_p * (double)p->z;
		apoly.coeff[2] -= rs->dbl_d * (double)p->z;
		apoly.coeff[2] += rs->dbl_p * (double)p->c1;
		apoly.coeff[1] -= rs->dbl_d * (double)p->c1;
		apoly.coeff[1] += rs->dbl_p * c0d;
		apoly.coeff[0] -= rs->dbl_d * c0d;
		size = size_min(&apoly, &best_skew, &best_xlate);

		int64_2gmp(p->j, rs->curr_x);
		uint64_2gmp(I.L, tmp);
		mpz_mul(rs->curr_x, rs->curr_x, tmp);
		uint64_2gmp(p->r0, tmp);
		mpz_add(rs->curr_x, rs->curr_x, tmp);
		int64_2gmp(p->c1, rs->curr_y);

		/* the heap's scores carry alpha to ROOT_RESCORE_BOUND
		   (about 2 below alpha to 100), so the points get the
		   same; c->gmp_b is scratch, as in rescore_heap */

		for (j = 0; j <= 6; j++)
			mpz_set(c->gmp_b[j], c->gmp_a[j]);
		int64_2gmp(p->z, tmp);
		mpz_addmul(c->gmp_b[3], c->gmp_p, tmp);
		mpz_submul(c->gmp_b[2], c->gmp_d, tmp);
		mpz_addmul(c->gmp_b[2], c->gmp_p, rs->curr_y);
		mpz_submul(c->gmp_b[1], c->gmp_d, rs->curr_y);
		mpz_addmul(c->gmp_b[1], c->gmp_p, rs->curr_x);
		mpz_submul(c->gmp_b[0], c->gmp_d, rs->curr_x);
		if (stage2_root_score(6, c->gmp_b, ROOT_RESCORE_BOUND,
				&alpha, 0) != 0)
			alpha = p->alpha;
		score = I.weight * log(size) + alpha;

		save_rotation(&rs->root_heap, rs->curr_x, rs->curr_y, p->z,
				score, log(size));
		if (score < best_score) {
			best_score = score;
			best_size = log(size) - log(initial_norm);
			best_alpha = alpha;
		}
	}
	mpz_clear(tmp);

	logprintf(obj, "isolated search: %u points, %u to the root heap, "
			"best score %.3f (%.1fx, alpha to %u %.3f); %.1fs\n",
			I.num_pts, num, num ? best_score : 0,
			exp(best_size), ROOT_RESCORE_BOUND, best_alpha,
			get_cpu_time() - t0);
	iso_free(&I);
}
