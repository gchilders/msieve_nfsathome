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

/*--------------------------------------------------------------------*/
/* Joint search over translation and the rotation coefficient
   c_{d-3} of a degree d polynomial pair: c3 for degree 6, c2 for
   degree 5, c1 for degree 4. The lower rotation coefficients are 
   left to the CVP pass (optimize_cvp.c). The weights below were 
   fitted for degree 6 only.

   With q = c_{d-3} and a_k'(u) the coefficient k of f(x+u), the
   coefficients d-2 and d-3 of f(x+u) + q*x^(d-3)*g(x+u) are 
   a_{d-2}'(u) + q*g1 and a_{d-3}'(u) + q*(g0 + g1*u), of degree 2
   and 3 in u for any d, and the values of q that make both vanish
   for some u are the real roots of their resultant, a cubic in q
   in practice. The resultant usually has a close pair of roots
   q*, either real or complex with a tiny imaginary part, and the
   real part is the target either way. A rational q = n/d is used
   by rotating d*f instead; an offset k = n - d*q* changes the two
   coefficients by about k*g whatever d is, while scaling f by d 
   costs d^2 in the norm. So the candidates for q are all small
   fractions, and above that only the few numerators n near d*q* 
   for each d, plus the continued fraction convergents of q* for 
   still larger d. 

   For each candidate n/d the translation is solved for again: it
   is a real root of the equation that cancels coefficient d-3 of
   d*f(x+u) + n*x^(d-3)*g(x+u), including the carry from reducing 
   coefficient d-4 mod g0. The joint root itself is only right for
   the irrational q, and using it with n/d leaves an error of 
   order g0 / d in that coefficient.

   Integer translations near each root are scored after reducing 
   the low coefficients greedily, which is exact and cheap, and the
   best JOINT_HEAP_SIZE candidates get the CVP pass. The heap is
   ordered by a cheap version of the final score below.

   The candidate finally chosen is not the one with the smallest
   norm. The norm can be made smallest by cancelling coefficients
   at a small skew, where any rotation is expensive and the root
   sieve then finds little; after root optimization a polynomial
   with a somewhat larger norm but far more room to rotate does
   much better. So the candidates are ranked by

   	log(norm) - JOINT_ROOM_WEIGHT * log(room) + 
   		JOINT_PROJ_WEIGHT * alpha_proj

   where room is the number of integer rotations c0..c(d-4) within
   a factor joint_room_budget() of the norm (cvp_log_room). The
   weight was fitted to trunk -npr results on RSA-768 stage 1 hits:
   in Murphy E one unit of alpha is worth about 2.67 in log(norm),
   and the alpha the root sieve achieves falls by about 0.083 per
   factor of e in room. 

   alpha_proj is the contribution of projective roots to alpha, 
   for primes up to JOINT_PROJ_BOUND. Rotation cannot change it,
   but the candidates differ in it, because using q = n/d scales
   the leading coefficient by d. Its weight is the one implied by 
   CADO-NFS's exp_E, where alpha is added to half of log(norm); 
   on the same -npr results it ranks a hit's candidates slightly
   better than the fitted 2.67.

   The greedy norm predicts the norm after the CVP pass very well,
   but by itself it predicts the final score poorly, and the best
   candidates by final score would mostly not make it into a heap 
   ordered by the greedy norm. With n = d-3 rotation coefficients
   in the CVP, det A(s) is proportional to g0^(2n) s^(n(n-1)-dn), 
   so at a fixed skew s the room is about 
   (norm)^(n/2) * s^((dn-n(n-1))/2) times a constant that is the
   same for every candidate: norm^(3/2) * s^6 for degree 6, 
   norm * s^4 for degree 5. So the heap instead uses

   	log(norm) - JOINT_ROOM_WEIGHT * 
   		(room_norm_exp*log(norm) + room_skew_exp*log(s)) +
		JOINT_PROJ_WEIGHT * alpha_proj

   with the greedy norm and its optimal skew. alpha_proj does not
   change in the CVP pass, and is cheap to compute because only 
   the primes dividing the leading coefficient contribute */

/* the candidates for q are 
   - all fractions n/d with |n/d| <= 1 and d <= JOINT_FAREY_MAX
   - for JOINT_FAREY_MAX < d <= JOINT_BAND_DMAX, all n with
     |n - d*q*| <= JOINT_BAND_K, for each root q* of the resultant
     with |q*| <= JOINT_MAX_Q and imaginary part at most 
     JOINT_Q_IM_TOL
   - the convergents of each q* with JOINT_BAND_DMAX < d <= 
     JOINT_CF_DMAX

   A fraction n/d makes the leading coefficient d times larger,
   and in degree 4 the root sieve has too few rotations to make 
   up for that unless d is tiny; there the candidates are only
   the fractions with d <= JOINT_FAREY_MAX_DEG4, and the roots
   of the resultant are not needed */

#define JOINT_FAREY_MAX 20
#define JOINT_FAREY_MAX_DEG4 3
#define JOINT_BAND_DMAX 200
#define JOINT_BAND_K 5
#define JOINT_CF_DMAX 20000
#define JOINT_MAX_Q 1e6
#define JOINT_Q_IM_TOL 0.02
#define JOINT_CF_TERMS 40
#define JOINT_FRAC_WORDS 3
#define JOINT_CAND_WORDS 5

/* integer translations within JOINT_XLATE_WIDTH of each root.
   At the skews involved (10^4 and up) translations that close
   together have practically the same norm, room and alpha, so the
   heap keeps only the best of the candidates with the same n/d
   whose translations are within JOINT_DUP_DIST */

#define JOINT_XLATE_WIDTH 1
#define JOINT_DUP_DIST (2 * JOINT_XLATE_WIDTH)

/* the root sieve room adjustment (see above) */

#define JOINT_ROOM_WEIGHT 0.22
#define JOINT_PROJ_BOUND 100
#define JOINT_PROJ_WEIGHT 2.0

/* The heap uses a fast approximation to alpha_proj that only 
   counts p = 2, 3, 5, 7 and powers up to 2^8, 3^5, 5^3, 7^2
   (analyze_poly_roots_projective_approx); the final score uses 
   the full alpha_proj */


/*--------------------------------------------------------------------*/
/* boilerplate code for managing heaps. This is a max-heap on the 
   score, so the root is the worst of the candidates kept */

#define HEAP_SWAP(a,b) { tmp = a; a = b; b = tmp; }
#define HEAP_PARENT(i)  (((i)-1) >> 1)
#define HEAP_LEFT(i)    (2 * (i) + 1)
#define HEAP_RIGHT(i)   (2 * (i) + 2)

static void
heapify(joint_cand_t *h, uint32 index, uint32 size) {

	uint32 c;
	joint_cand_t tmp;
	for (c = HEAP_LEFT(index); c < (size-1); 
			index = c, c = HEAP_LEFT(index)) {

		if (h[c].score < h[c+1].score)
			c++;

		if (h[index].score < h[c].score) {
			HEAP_SWAP(h[index], h[c]);
		}
		else {
			return;
		}
	}
	if (c == (size-1) && h[index].score < h[c].score) {
		HEAP_SWAP(h[index], h[c]);
	}
}

static void
make_heap(joint_cand_t *h, uint32 size) {

	int32 i;
	for (i = HEAP_PARENT(size); i >= 0; i--)
		heapify(h, (uint32)i, size);
}

static void
save_joint_cand(joint_heap_t *heap, int64 n, uint32 d, int64 u,
		double score, double skew)
{
	uint32 i;
	joint_cand_t *h = heap->entries;

	if (heap->num_entries == JOINT_HEAP_SIZE && h->score <= score)
		return;

	/* a translate of a candidate already in the heap
	   replaces it only if it scores better; lowering the
	   score of an entry in a max-heap moves it down */

	for (i = 0; i < heap->num_entries; i++) {
		joint_cand_t *e = h + i;
		int64 du = e->u - u;

		if (e->n != n || e->d != d ||
				du < -JOINT_DUP_DIST || du > JOINT_DUP_DIST)
			continue;

		if (e->score <= score)
			return;

		e->u = u;
		e->score = score;
		e->skew = skew;
		if (heap->num_entries == JOINT_HEAP_SIZE)
			heapify(h, i, JOINT_HEAP_SIZE);
		return;
	}

	if (heap->num_entries <= JOINT_HEAP_SIZE - 1) {
		joint_cand_t *s = h + heap->num_entries++;
		s->n = n;
		s->d = d;
		s->u = u;
		s->score = score;
		s->skew = skew;
		if (heap->num_entries == JOINT_HEAP_SIZE)
			make_heap(h, JOINT_HEAP_SIZE);
	}
	else {
		h->n = n;
		h->d = d;
		h->u = u;
		h->score = score;
		h->skew = skew;
		heapify(h, 0, JOINT_HEAP_SIZE);
	}
}

/*--------------------------------------------------------------------*/
static uint32
joint_gcd(uint32 a, uint32 b)
{
	while (b) {
		uint32 t = a % b;
		a = b;
		b = t;
	}
	return a;
}

static void
joint_add_frac(optimize_joint_t *j, int64 n, uint32 d)
{
	/* the different sources of fractions overlap, and the
	   hashtable keeps only the first copy of each */

	uint32 key[JOINT_FRAC_WORDS];

	key[0] = d;
	key[1] = (uint32)((uint64)n);
	key[2] = (uint32)((uint64)n >> 32);
	hashtable_find(&j->fracs, key, NULL, NULL);
}

static void
joint_get_frac(uint32 *entry, int64 *n, uint32 *d)
{
	*d = entry[0];
	*n = (int64)(((uint64)entry[2] << 32) | entry[1]);
}

static uint32
joint_cand_seen(optimize_joint_t *j, int64 n, uint32 d, int64 u)
{
	/* nonzero if candidate (n, d, u) was already scored, 
	   which happens when roots of the translation equation 
	   are close together. It does not matter whether the 
	   earlier copy is still in the heap: once the heap is 
	   full its worst score only decreases, so a candidate 
	   that was bumped from it would be rejected again */

	uint32 key[JOINT_CAND_WORDS];
	uint32 present;

	key[0] = d;
	key[1] = (uint32)((uint64)n);
	key[2] = (uint32)((uint64)n >> 32);
	key[3] = (uint32)((uint64)u);
	key[4] = (uint32)((uint64)u >> 32);
	hashtable_find(&j->cands, key, NULL, &present);
	return present;
}

/*--------------------------------------------------------------------*/
static uint32
joint_real_roots(double *poly, uint32 degree, double scale,
		double abs_tol, double rel_tol, double *roots)
{
	/* real roots x of sum poly[i] x^i with |x| <= scale. The 
	   root finder works on x = scale * z, normalized; a root 
	   counts as real if the magnitude of its imaginary part is 
	   at most abs_tol + rel_tol * |x| */

	uint32 i, num_roots = 0;
	double p[MAX_ROOTFINDER_DEGREE + 1];
	double re[MAX_ROOTFINDER_DEGREE + 1];
	double im[MAX_ROOTFINDER_DEGREE + 1];
	double pmax = 0, sp = 1;

	while (degree > 0 && poly[degree] == 0)
		degree--;
	if (degree == 0)
		return 0;

	for (i = 0; i <= degree; i++, sp *= scale) {
		p[i] = poly[i] * sp;
		pmax = MAX(pmax, fabs(p[i]));
	}
	for (i = 0; i <= degree; i++)
		p[i] /= pmax;

	if (find_poly_roots_d(p, degree, re, im) != 0)
		return 0;

	for (i = 0; i < degree; i++) {
		double x = re[i] * scale;

		if (fabs(re[i]) <= 1.0 && 
				fabs(im[i]) * scale <= abs_tol + rel_tol * fabs(x))
			roots[num_roots++] = x;
	}
	return num_roots;
}

/*--------------------------------------------------------------------*/
static uint32
joint_binom(uint32 n, uint32 r)
{
	uint32 i, b = 1;

	for (i = 1; i <= r; i++)
		b = b * (n - r + i) / i;
	return b;
}

static void
joint_coeff_u(mpz_t *out, mpz_t *f, uint32 deg, uint32 k, uint32 mult)
{
	/* out[i] = mult * (coefficient of u^i in coefficient k of 
	   f(x+u)) = mult * C(k+i, i) * f[k+i], for i = 0..deg-k */

	uint32 i;

	for (i = 0; i <= deg - k; i++)
		mpz_mul_ui(out[i], f[k + i], mult * joint_binom(k + i, i));
}

static void
joint_det5(mpz_t m[5][5], mpz_t det, mpz_t tmp, mpz_t prev)
{
	/* determinant of a 5x5 integer matrix (destroyed), by 
	   fraction-free (Bareiss) elimination; row swaps flip 
	   the sign, so every evaluation has the same convention.
	   tmp and prev are scratch */

	uint32 i, j, k;
	int32 sign = 1;

	mpz_set_ui(prev, 1);
	for (k = 0; k < 4; k++) {
		if (mpz_sgn(m[k][k]) == 0) {
			for (i = k + 1; i < 5 && mpz_sgn(m[i][k]) == 0; i++)
				;
			if (i == 5) {
				mpz_set_ui(det, 0);
				return;
			}
			for (j = 0; j < 5; j++)
				mpz_swap(m[k][j], m[i][j]);
			sign = -sign;
		}
		for (i = k + 1; i < 5; i++) {
			for (j = k + 1; j < 5; j++) {
				mpz_mul(m[i][j], m[i][j], m[k][k]);
				mpz_mul(tmp, m[i][k], m[k][j]);
				mpz_sub(m[i][j], m[i][j], tmp);
				mpz_divexact(m[i][j], m[i][j], prev);
			}
		}
		mpz_set(prev, m[k][k]);
	}
	mpz_set(det, m[4][4]);
	if (sign < 0)
		mpz_neg(det, det);
}

static uint32
joint_q_roots(curr_poly_t *c, optimize_joint_t *j, double *roots)
{
	/* real roots of the resultant with respect to u of 
	   E1 = a_{d-2}'(u) + q*g1 (degree 2 in u) and 
	   E2 = a_{d-3}'(u) + q*(g0 + g1*u) (degree 3), where a_k'(u)
	   is coefficient k of f(x+u). The resultant is the
	   determinant of the 5x5 Sylvester matrix of E1 and E2, a
	   polynomial in q of degree at most JOINT_RES_DEGREE; it is 
	   evaluated exactly at q = 0..JOINT_RES_DEGREE and 
	   interpolated by forward differences, scaled by 
	   JOINT_RES_DEGREE! to stay in integers */

	uint32 i, k, q;
	uint32 deg = c->cvp.degree;
	mpz_t *f = j->in_poly;
	mpz_t *g = j->in_lin;
	mpz_t *e1 = j->res_e1;
	mpz_t *e2 = j->res_e2;
	mpz_t (*m)[5] = j->res_syl;
	mpz_t *val = j->res_val;
	mpz_t *coef = j->res_coef;
	int64 fall[JOINT_RES_DEGREE + 1];
	int64 fact = 1;
	uint32 rdeg, maxbits = 0;
	double res[JOINT_RES_DEGREE + 1];

	for (i = 0; i <= JOINT_RES_DEGREE; i++)
		mpz_set_ui(coef[i], 0);

	for (q = 0; q <= JOINT_RES_DEGREE; q++) {

		joint_coeff_u(e1, f, deg, deg - 2, 1);
		joint_coeff_u(e2, f, deg, deg - 3, 1);
		mpz_addmul_ui(e1[0], g[1], q);
		mpz_addmul_ui(e2[0], g[0], q);
		mpz_addmul_ui(e2[1], g[1], q);

		/* three shifted rows of E1, two of E2, leading
		   coefficients first */

		for (i = 0; i < 5; i++) {
			for (k = 0; k < 5; k++)
				mpz_set_ui(m[i][k], 0);
		}
		for (i = 0; i < 3; i++) {
			for (k = 0; k < 3; k++)
				mpz_set(m[i][i + k], e1[2 - k]);
		}
		for (i = 0; i < 2; i++) {
			for (k = 0; k < 4; k++)
				mpz_set(m[3 + i][i + k], e2[3 - k]);
		}
		joint_det5(m, val[q], j->tmp, j->tmp2);
	}

	/* forward differences: val[k] becomes the k-th difference
	   at q = 0, and the resultant is sum_k val[k] * C(q, k) */

	for (k = 1; k <= JOINT_RES_DEGREE; k++) {
		for (i = JOINT_RES_DEGREE; i >= k; i--)
			mpz_sub(val[i], val[i], val[i - 1]);
	}

	/* fall[] holds the coefficients of q(q-1)..(q-k+1); 
	   C(q, k) * JOINT_RES_DEGREE! = fall * (JOINT_RES_DEGREE!/k!) */

	for (i = 1; i <= JOINT_RES_DEGREE; i++)
		fact *= i;
	fall[0] = 1;
	for (i = 1; i <= JOINT_RES_DEGREE; i++)
		fall[i] = 0;

	for (k = 0; k <= JOINT_RES_DEGREE; k++) {
		int64 kfact = 1;

		for (i = 2; i <= k; i++)
			kfact *= i;
		if (k > 0) {
			for (i = k; i > 0; i--)
				fall[i] = fall[i - 1] - (int64)(k - 1) * fall[i];
			fall[0] = -(int64)(k - 1) * fall[0];
		}
		for (i = 0; i <= k; i++) {
			int64 w = fall[i] * (fact / kfact);

			if (w == 0)
				continue;
			mpz_set_si(j->tmp, (long)w);
			mpz_addmul(coef[i], val[k], j->tmp);
		}
	}

	/* convert to double with a common power of 2 */

	for (rdeg = JOINT_RES_DEGREE; rdeg > 0 && 
				mpz_sgn(coef[rdeg]) == 0; rdeg--)
		;
	for (i = 0; i <= rdeg; i++)
		maxbits = MAX(maxbits, mpz_sizeinbase(coef[i], 2));
	for (i = 0; i <= rdeg; i++) {
		if (maxbits > 900)
			mpz_tdiv_q_2exp(coef[i], coef[i], maxbits - 900);
		res[i] = mpz_get_d(coef[i]);
	}

	/* a complex root with a small imaginary part counts, 
	   since its real part is just as good a target */

	return joint_real_roots(res, rdeg, JOINT_MAX_Q, 
				JOINT_Q_IM_TOL, 0.0, roots);
}

/*--------------------------------------------------------------------*/
static void
joint_add_convergents(optimize_joint_t *j, double q)
{
	/* continued fraction convergents of q with denominators
	   above the band of fractions near q; the ones below are
	   all in the band already */

	uint32 i;
	int64 h0 = 1, h1 = (int64)floor(q);
	int64 k0 = 0, k1 = 1;
	double frac = q - floor(q);

	for (i = 0; i < JOINT_CF_TERMS; i++) {
		if (k1 > JOINT_BAND_DMAX)
			joint_add_frac(j, h1, (uint32)k1);

		if (fabs(frac) < 1e-12)
			break;
		q = 1.0 / frac;
		frac = q - floor(q);
		{
			int64 a = (int64)floor(q);
			int64 h2 = a * h1 + h0;
			int64 k2 = a * k1 + k0;

			if (k2 > JOINT_CF_DMAX)
				break;
			h0 = h1;
			h1 = h2;
			k0 = k1;
			k1 = k2;
		}
	}
}

/*--------------------------------------------------------------------*/
static void
joint_add_band(optimize_joint_t *j, double q)
{
	/* fractions n/d near q, with JOINT_FAREY_MAX < d <= 
	   JOINT_BAND_DMAX and |n - d*q| <= JOINT_BAND_K */

	uint32 d;

	for (d = JOINT_FAREY_MAX + 1; d <= JOINT_BAND_DMAX; d++) {
		int64 n;
		int64 lo = (int64)ceil(d * q - JOINT_BAND_K);
		int64 hi = (int64)floor(d * q + JOINT_BAND_K);

		for (n = lo; n <= hi; n++) {
			if (joint_gcd((uint32)(n < 0 ? -n : n), d) == 1)
				joint_add_frac(j, n, d);
		}
	}
}

/*--------------------------------------------------------------------*/
static uint32
joint_xlate_roots(curr_poly_t *c, optimize_joint_t *j,
		int64 n, uint32 d, double *roots)
{
	/* real roots u (|u| <= kmax) of the equation that cancels
	   coefficient k = d-3 of d*f(x+u) + n*x^k*g(x+u) after 
	   coefficient k-1 is reduced mod g0(u) = g0 + g1*u, i.e. 
	   g0(u) * A_k(u) - g1 * A_{k-1}(u) = 0 with A_k, A_{k-1} 
	   those coefficients as polynomials in u. The coefficient 
	   of u^i in coefficient m of f(x+u) is C(m+i, i) * a_{m+i},
	   so A_k has degree 3 and A_{k-1} degree 4 in u; the g1*u
	   part of g0(u) cancels, leaving a quartic */

	uint32 i;
	uint32 deg = c->cvp.degree;
	uint32 k = deg - 3;
	double eq[5];
	mpz_t *f = j->in_poly;
	mpz_t *g = j->in_lin;

	for (i = 0; i < 5; i++) {

		/* g0 * (coefficient of u^i in A_k) */

		mpz_set_ui(j->tmp2, 0);
		if (k + i <= deg) {
			mpz_mul_ui(j->tmp2, f[k + i], joint_binom(k + i, i));
			mpz_mul_ui(j->tmp2, j->tmp2, d);
		}
		if (i < 2) {
			int64_2gmp(n, j->tmp);
			mpz_addmul(j->tmp2, j->tmp, g[i]);
		}
		mpz_mul(j->tmp2, j->tmp2, g[0]);

		/* - g1 * (coefficient of u^i in A_{k-1}) */

		mpz_mul_ui(j->tmp, f[k - 1 + i], joint_binom(k - 1 + i, i));
		mpz_mul_ui(j->tmp, j->tmp, d);
		mpz_submul(j->tmp2, j->tmp, g[1]);

		eq[i] = mpz_get_d(j->tmp2);
	}

	/* an imaginary part below one unit of translation 
	   does not matter */

	return joint_real_roots(eq, 4, j->kmax, 1.0, 0.0, roots);
}

/*--------------------------------------------------------------------*/
static void
joint_translate(optimize_joint_t *j, mpz_t *poly, uint32 deg,
		mpz_t *lin, int64 u)
{
	/* replace poly(x) and lin(x) by poly(x+u) and lin(x+u),
	   by repeated synthetic division (a Taylor shift) */

	uint32 i, k;

	int64_2gmp(u, j->tmp3);
	for (i = 0; i < deg; i++) {
		for (k = deg - 1; (int32)k >= (int32)i; k--)
			mpz_addmul(poly[k], poly[k + 1], j->tmp3);
	}
	mpz_addmul(lin[0], lin[1], j->tmp3);
}

/*--------------------------------------------------------------------*/
static void
joint_make_poly(curr_poly_t *c, optimize_joint_t *j,
		int64 n, uint32 d, int64 u)
{
	/* j->poly, j->lin = d*f(x+u) + n*x^(deg-3)*g(x+u), g(x+u) */

	uint32 i;
	uint32 deg = c->cvp.degree;

	for (i = 0; i <= deg; i++)
		mpz_set(j->poly[i], j->in_poly[i]);
	for (i = 0; i <= 1; i++)
		mpz_set(j->lin[i], j->in_lin[i]);

	joint_translate(j, j->poly, deg, j->lin, u);

	for (i = 0; i <= deg; i++)
		mpz_mul_ui(j->poly[i], j->poly[i], d);

	int64_2gmp(n, j->tmp);
	mpz_addmul(j->poly[deg - 3], j->tmp, j->lin[0]);
	mpz_addmul(j->poly[deg - 2], j->tmp, j->lin[1]);
}

/*--------------------------------------------------------------------*/
static double
joint_greedy_score(curr_poly_t *c, double *skew, uint32 fast,
		double skew_hint)
{
	/* reduce coefficients 0..d-4 of j->poly mod g0 in turn, 
	   carrying into the next coefficient, and return the 
	   norm at the optimal skew; with fast nonzero, the skew
	   comes from cvp_best_skew_fast, as is good enough for 
	   ordering the heap. A nonzero skew_hint is a skew close 
	   to the answer, which speeds up the search */

	uint32 i;
	optimize_joint_t *j = &c->joint;
	uint32 deg = c->cvp.degree;
	double a0, ad, s0;

	for (i = 0; i < deg - 3; i++) {

		/* nearest integer to poly[i] / g0: with floor division
		   the remainder has the sign of g0 */

		mpz_fdiv_qr(j->tmp, j->tmp2, j->poly[i], j->lin[0]);
		mpz_mul_2exp(j->tmp2, j->tmp2, 1);
		if (mpz_cmpabs(j->tmp2, j->lin[0]) > 0)
			mpz_add_ui(j->tmp, j->tmp, 1);

		mpz_submul(j->poly[i], j->tmp, j->lin[0]);
		mpz_submul(j->poly[i + 1], j->tmp, j->lin[1]);
	}

	/* the skew search is global, so the starting skew only 
	   sets the scaling and where the root search starts */

	if (skew_hint > 0) {
		s0 = skew_hint;
	}
	else {
		a0 = fabs(mpz_get_d(j->poly[0]));
		ad = fabs(mpz_get_d(j->poly[deg]));
		s0 = (a0 > 0 && ad > 0) ? pow(a0 / ad, 1.0 / deg) : 1.0;
	}

	if (fast)
		return cvp_best_skew_fast(&c->cvp, j->poly, s0, skew);
	return cvp_best_skew(&c->cvp, j->poly, s0, skew);
}

/*--------------------------------------------------------------------*/
static double
joint_proj_alpha(optimize_joint_t *j, mpz_t *poly, uint32 deg,
		uint32 approx)
{
	/* the projective part of alpha for the degree deg poly[], 
	   or a fast approximation to it if approx is nonzero */

	uint32 i;
	double alpha;

	for (i = 0; i <= deg; i++)
		mpz_set(j->proj_poly.coeff[i], poly[i]);
	j->proj_poly.degree = deg;

	if (approx)
		analyze_poly_roots_projective_approx(&j->proj_poly, &alpha);
	else
		analyze_poly_roots_projective(&j->proj_poly, 
					JOINT_PROJ_BOUND, &alpha);
	return alpha;
}

/*--------------------------------------------------------------------*/
static double
joint_room_budget(uint32 degree, double *offset)
{
	/* the room budget, a factor of the norm (the square of
	   the radial size). In degree 6 it matches the largest
	   root sieve bound (ROOT_NORM_CAP = 100 times the size,
	   so 10^4 times the norm): refitting against -npr results
	   from the radial root sieve, room measured that far out
	   ranks candidates better (Spearman 0.935 against 0.906
	   at 100), with the same weight. Degrees 4 and 5 keep
	   100: degree 5 does no better at any other budget, and
	   degree 4 ranks a little better at smaller ones.

	   The larger budget makes the room about 19.8 larger in
	   every candidate (sd 2.4 on the refit corpus), so that
	   much is subtracted to keep J on the scale the stage 2
	   bounds in poly_param.c were calibrated to */

	if (degree == 6) {
		*offset = 19.8;
		return 1e4;
	}
	*offset = 0;
	return 100.0;
}

/*--------------------------------------------------------------------*/
double
optimize_joint_score(curr_poly_t *c, mpz_t *poly, mpz_t *lin,
		double norm, double skew, double *room, double *proj)
{
	/* the norm adjusted for what the root sieve can 
	   be expected to do with the polynomial (see above) */

	optimize_joint_t *j = &c->joint;

	double offset;
	double budget = joint_room_budget(c->cvp.degree, &offset);

	*room = cvp_log_room(&c->cvp, poly, lin, norm, skew, budget) -
			offset;
	*proj = joint_proj_alpha(j, poly, c->cvp.degree, 0);

	return log(norm) - JOINT_ROOM_WEIGHT * *room + 
			JOINT_PROJ_WEIGHT * *proj;
}

/*--------------------------------------------------------------------*/
static double
joint_heap_score(curr_poly_t *c, double norm, double skew)
{
	/* the cheap version of the final score that orders
	   the heap (see above) */

	optimize_joint_t *j = &c->joint;

	return log(norm) - JOINT_ROOM_WEIGHT * 
			(j->room_norm_exp * log(norm) + 
			 j->room_skew_exp * log(skew)) +
			JOINT_PROJ_WEIGHT * 
			joint_proj_alpha(j, j->poly, c->cvp.degree, 1);
}

/*--------------------------------------------------------------------*/
void
optimize_joint_init(optimize_joint_t *j)
{
	uint32 i, k;

	memset(j, 0, sizeof(optimize_joint_t));
	for (i = 0; i <= MAX_POLY_DEGREE; i++) {
		mpz_init(j->in_poly[i]);
		mpz_init(j->poly[i]);
	}
	mpz_init(j->in_lin[0]);
	mpz_init(j->in_lin[1]);
	mpz_init(j->lin[0]);
	mpz_init(j->lin[1]);
	mpz_init(j->tmp);
	mpz_init(j->tmp2);
	mpz_init(j->tmp3);

	for (i = 0; i < 3; i++)
		mpz_init(j->res_e1[i]);
	for (i = 0; i < 4; i++)
		mpz_init(j->res_e2[i]);
	for (i = 0; i < 5; i++) {
		for (k = 0; k < 5; k++)
			mpz_init(j->res_syl[i][k]);
	}
	for (i = 0; i <= JOINT_RES_DEGREE; i++) {
		mpz_init(j->res_val[i]);
		mpz_init(j->res_coef[i]);
	}

	hashtable_init(&j->fracs, JOINT_FRAC_WORDS, 0);
	hashtable_init(&j->cands, JOINT_CAND_WORDS, 0);

	mpz_poly_init(&j->proj_poly);
}

/*--------------------------------------------------------------------*/
void
optimize_joint_free(optimize_joint_t *j)
{
	uint32 i, k;

	for (i = 0; i <= MAX_POLY_DEGREE; i++) {
		mpz_clear(j->in_poly[i]);
		mpz_clear(j->poly[i]);
	}
	mpz_clear(j->in_lin[0]);
	mpz_clear(j->in_lin[1]);
	mpz_clear(j->lin[0]);
	mpz_clear(j->lin[1]);
	mpz_clear(j->tmp);
	mpz_clear(j->tmp2);
	mpz_clear(j->tmp3);
	for (i = 0; i < 3; i++)
		mpz_clear(j->res_e1[i]);
	for (i = 0; i < 4; i++)
		mpz_clear(j->res_e2[i]);
	for (i = 0; i < 5; i++) {
		for (k = 0; k < 5; k++)
			mpz_clear(j->res_syl[i][k]);
	}
	for (i = 0; i <= JOINT_RES_DEGREE; i++) {
		mpz_clear(j->res_val[i]);
		mpz_clear(j->res_coef[i]);
	}

	hashtable_free(&j->fracs);
	hashtable_free(&j->cands);

	mpz_poly_free(&j->proj_poly);
}

/*--------------------------------------------------------------------*/
/* The joint search can return several polynomials, since the score
   only predicts what the root sieve will find. Candidates with the
   same c_{d-3} = n/d differ only by a translation and a rotation by
   at most x^(d-4) * g(x), which the root sieve searches over anyway
   (its size bounds already allow for translation), so the outputs
   are the best candidate for each n/d, up to JOINT_NUM_OUTPUTS of 
   them, and only those whose score is within JOINT_OUTPUT_MARGIN 
   of the best. On stage 1 hits of 100 to 232 digits the best 
   scoring candidate gave the best root sieve result only about 
   40% of the time; a second output within 0.5 of the best raised 
   the best E by 1-6.5% on average, for 1.3-1.6 times the root 
   sieve time per hit. More outputs gain less for their time */

#define JOINT_NUM_OUTPUTS 2
#define JOINT_OUTPUT_MARGIN 0.5

#if JOINT_NUM_OUTPUTS > MAX_SIZEOPT_OUT
#error "JOINT_NUM_OUTPUTS exceeds MAX_SIZEOPT_OUT"
#endif

static void
joint_add_output(curr_poly_t *c, mpz_t *poly, mpz_t *lin,
		int64 n, uint32 d, double norm, double skew, 
		double score, double room, double proj)
{
	/* insert a candidate into c->out[], which is kept sorted 
	   by score, keeping the best one for each n/d */

	uint32 i, k;
	uint32 deg = c->cvp.degree;
	sizeopt_out_t tmp;

	for (k = 0; k < c->num_out; k++) {
		if (c->out[k].n == n && c->out[k].d == d)
			break;
	}

	if (k < c->num_out) {
		if (score >= c->out[k].score)
			return;
	}
	else if (c->num_out < JOINT_NUM_OUTPUTS) {
		k = c->num_out++;
	}
	else {
		k = c->num_out - 1;
		if (score >= c->out[k].score)
			return;
	}

	for (i = 0; i <= deg; i++)
		mpz_set(c->out[k].poly[i], poly[i]);
	for (i = 0; i <= 1; i++)
		mpz_set(c->out[k].lin[i], lin[i]);
	c->out[k].norm = norm;
	c->out[k].skew = skew;
	c->out[k].score = score;
	c->out[k].room = room;
	c->out[k].alpha_proj = proj;
	c->out[k].n = n;
	c->out[k].d = d;

	/* move it up to its place; the structs only hold 
	   pointers to the mpz data, so swapping is cheap */

	for (; k > 0 && c->out[k].score < c->out[k - 1].score; k--) {
		tmp = c->out[k];
		c->out[k] = c->out[k - 1];
		c->out[k - 1] = tmp;
	}
}

/*--------------------------------------------------------------------*/
uint32
optimize_joint(curr_poly_t *c)
{
	/* search over (c_{d-3}, translation) for the polynomial 
	   pair in c->gmp_a and c->gmp_lina; see stage2.h. c->cvp 
	   sets the degree */

	uint32 i, k, w;
	int32 du;
	int64 n;
	optimize_joint_t *j = &c->joint;
	uint32 deg = c->cvp.degree;
	uint32 nrot = deg - 3;
	double qroots[JOINT_RES_DEGREE];
	uint32 num_qroots;
	uint32 farey_max;
	uint32 num_cand = 0;
	uint32 num_fracs;
	uint32 *entry;
	double best, best_norm, best_skew, best_room, best_proj;
	double g0, g1, ad;

	j->heap.num_entries = 0;
	j->room_norm_exp = 0.5 * nrot;
	j->room_skew_exp = 0.5 * (deg * nrot - nrot * (nrot - 1));
	hashtable_reset(&j->fracs);
	hashtable_reset(&j->cands);

	/* save the input; it is also an output, with c_{d-3} = 0 */

	for (i = 0; i <= deg; i++)
		mpz_set(j->in_poly[i], c->gmp_a[i]);
	for (i = 0; i <= 1; i++)
		mpz_set(j->in_lin[i], c->gmp_lina[i]);

	c->num_out = 0;
	best_norm = cvp_best_skew(&c->cvp, c->gmp_a, 1e5, &best_skew);
	best = optimize_joint_score(c, c->gmp_a, c->gmp_lina, best_norm,
				best_skew, &best_room, &best_proj);
	joint_add_output(c, c->gmp_a, c->gmp_lina, 0, 1, best_norm,
			best_skew, best, best_room, best_proj);

	/* translations beyond kmax make the leading coefficients
	   too large; C(d,2)*a_d is the leading coefficient's 
	   contribution to coefficient d-2. This was derived for
	   degree 6, but it is only a safety bound: on stage 1 hits
	   of degrees 4 to 6 no root of the translation equation
	   was found beyond 0.21*kmax (0.06*kmax for degree 6),
	   and 100 times this kmax changed no output */

	g0 = fabs(mpz_get_d(j->in_lin[0]));
	g1 = fabs(mpz_get_d(j->in_lin[1]));
	ad = fabs(mpz_get_d(j->in_poly[deg]));
	j->kmax = pow(g0 * g0 / (joint_binom(deg, 2) * ad * g1), 0.25);

	/* list the candidates for q */

	farey_max = (deg == 4) ? JOINT_FAREY_MAX_DEG4 : JOINT_FAREY_MAX;
	for (k = 1; k <= farey_max; k++) {
		for (n = -(int64)k; n <= (int64)k; n++) {
			if (joint_gcd((uint32)(n < 0 ? -n : n), k) == 1)
				joint_add_frac(j, n, k);
		}
	}
	joint_add_frac(j, 0, 1);

	num_qroots = 0;
	if (deg > 4)
		num_qroots = joint_q_roots(c, j, qroots);
	for (i = 0; i < num_qroots; i++) {
		joint_add_band(j, qroots[i]);
		joint_add_convergents(j, qroots[i]);
	}

	/* score the translations for each one */

	entry = (uint32 *)hashtable_get_first(&j->fracs);
	num_fracs = hashtable_get_num(&j->fracs);
	for (i = 0; i < num_fracs; i++, 
			entry = (uint32 *)hashtable_get_next(&j->fracs, 
							entry)) {
		double uroots[4];
		uint32 num_uroots;
		uint32 d;

		joint_get_frac(entry, &n, &d);
		num_uroots = joint_xlate_roots(c, j, n, d, uroots);

		for (k = 0; k < num_uroots; k++) {
			int64 u0 = (int64)floor(uroots[k] + 0.5);
			double s_prev = 0;

			/* the candidates for one root are translations
			   by neighboring u, so each one's skew starts
			   the search for the next */

			for (du = -JOINT_XLATE_WIDTH; 
					du <= JOINT_XLATE_WIDTH; du++) {
				double score, s;

				if (joint_cand_seen(j, n, d, u0 + du))
					continue;

				joint_make_poly(c, j, n, d, u0 + du);
				score = joint_greedy_score(c, &s, 1, s_prev);
				s_prev = s;
				score = joint_heap_score(c, score, s);
				save_joint_cand(&j->heap, n, d, 
						u0 + du, score, s);
				num_cand++;
			}
		}
	}

	/* the CVP pass on the best candidates */

	for (w = 0; w < j->heap.num_entries; w++) {
		joint_cand_t *h = j->heap.entries + w;
		double norm, room, proj, score, s = h->skew;

		/* start from the greedy reduction, whose skew is
		   close to the final one; from the unreduced
		   polynomial the skew walk in the CVP pass needs
		   several times as many lattice reductions */

		joint_make_poly(c, j, h->n, h->d, h->u);
		joint_greedy_score(c, &s, 0, 0);
		for (i = 0; i <= deg; i++)
			mpz_set(c->gmp_a[i], j->poly[i]);
		for (i = 0; i <= 1; i++)
			mpz_set(c->gmp_lina[i], j->lin[i]);

		norm = optimize_cvp(c, &s);
		score = optimize_joint_score(c, c->gmp_a, c->gmp_lina, norm,
					s, &room, &proj);
		joint_add_output(c, c->gmp_a, c->gmp_lina, h->n, h->d,
				norm, s, score, room, proj);
#if 0
		printf("joint cand %d/%u u %" PRId64 ": greedy %le "
			"cvp %le room %lf proj %lf\n", (int32)h->n, h->d,
			h->u, h->score, norm, room, proj);
#endif
	}

	/* drop the outputs too far behind the best, and fill 
	   in the derived norms */

	for (w = 1; w < c->num_out; w++) {
		if (c->out[w].score > c->out[0].score + JOINT_OUTPUT_MARGIN)
			break;
	}
	c->num_out = w;
	for (w = 0; w < c->num_out; w++) {
		sizeopt_out_t *o = c->out + w;

		o->eff_norm = exp(0.5 * o->score);
		o->norm = sqrt(o->norm);
	}

#if 1
	printf("joint: %u q roots, %u fractions, %u candidates, "
		"%u outputs, best %le skew %le room %lf proj %lf\n", 
		num_qroots, num_fracs, num_cand, c->num_out,
		c->out[0].norm, c->out[0].skew, c->out[0].room, 
		c->out[0].alpha_proj);
#endif

	for (i = 0; i <= deg; i++)
		mpz_set(c->gmp_a[i], c->out[0].poly[i]);
	for (i = 0; i <= 1; i++)
		mpz_set(c->gmp_lina[i], c->out[0].lin[i]);
	mpz_neg(c->gmp_d, c->gmp_lina[0]);

	return c->num_out;
}
