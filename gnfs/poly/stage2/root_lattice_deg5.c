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
#ifdef ROOT_LATTICE_DEBUG
#include <stdarg.h>
#endif

/*-------------------------------------------------------------------------*/
/* A degree 5 lattice root sieve. For one polynomial and each of a
   few caps, the region of rotations to sieve is tabulated and a
   ranked corpus of coset lattices is chosen to sieve it with
   (lat_run_cap). Two entry points use them:

   - lattice_corpus_run (-npr "lattice_corpus ..."): no sieve; the
     region and the cosets go out as one JSON record per
     polynomial, for experiments. Only built with
     ROOT_LATTICE_DEBUG defined.
   - lattice_sieve_run (-npr "lattice_sieve ..."): the first
     lattice_mix[i] cosets of each cap are sieved (the second half
     of this file), and the best rotations fill the root heap.
     By default root_sieve_run then adds the line sieve's
     rotations beyond lattice_ring times the input's size, and
     the hybrid's heap finishes as the line sieve's does.

   The multiple precision state for building cosets is a coset_t
   in the root sieve (stage2.h), set up once with it.

   Rotations are f + (c0 + c1*x) * g, with g = lin[1]*x + lin[0], in
   the coordinates of the input polynomial. The region for a cap is
   the set of (c0, c1) whose radial size, minimized over skew and
   translation, is at most cap times the input's size (the same units
   as the root sieve's ROOT_NORM_CAP).

   Region. The region is a curved valley: along it the best c0 goes
   like c1^2 and the best skew like sqrt(c1), and a quadratic model
   of the size only holds within ~2x of the valley floor. So the
   region is tabulated per c1 line: at Chebyshev samples of c1 the
   true c0 interval(s) are found by minimizing over (log skew,
   translation/skew) the size with c0 projected out (the valley
   floor), then bisecting on c0 with the size minimized over skew
   and translation at each step. Some lines meet two disjoint
   islands, so the samples are grouped into branches that are
   followed outward from the optimum, refined where neighboring
   samples disagree, and closed off where each branch's floor
   reaches the bound. Between samples each branch's center is
   interpolated linearly and its squared half width linearly, so
   the width goes to zero like a square root at the branch ends.
   Local minima in skew are seeded from a coarse grid as well as
   from the neighboring sample, since far along the valley the
   best skew is many times the optimum's.

   Cosets. A coset is the set of rotations for which the rotated
   polynomial has prescribed roots: one root r mod p^k imposes
   c0 + r*c1 = C mod p^k (index p^k), and two roots mod p fix the
   class of (c0, c1) mod p (index p^2). Per prime up to 31 the
   options are no condition, one root mod p^j (j up to the score
   table's power), or a class fixed by two roots; each option keeps
   its LAT_MAX_CANDS best candidates (roots, or distinct classes)
   by the mean over their cells of the root sieve's per-prime
   score. For each set of primes fixed to a class whose c1 period
   (their product) leaves at least LAT_MIN_LINES lines, a dynamic
   program (DP; a knapsack over the other primes, in bins of
   LAT_BIT_STEP bits of index) picks the options with the best
   summed mean gain whose index leaves about 'target' points per
   coset. The
   best LAT_TOP_SETS sets are reranked by the predicted best score
   among a coset's points (the 1/N quantile of the convolution of
   the per-prime score distributions, all primes below 100). The
   chosen set's cosets, one candidate per option, are enumerated
   in order of summed mean score (at most LAT_MAX_COMBOS), ranked
   by the predicted best at their estimated point counts, and the
   best 2 * max_cosets are counted exactly over the per-line
   bounds and ranked again.

   A coset with c1 period P (classes mod the product P) and c0
   step S = L/P is c1 = o1 + k*P, c0 = o0 + k*delta + j*S (mod S
   arithmetic for the line offset); its basis is (S, 0), (delta, P),
   Gauss-reduced in the size metric at the optimum */

#define LAT_D 5
#define LAT_N (LAT_D + 1)
#define LAT_NMAX 7	/* coefficients, up to degree 6 */

/* bounds table */

#define LAT_SAMPLES 48
#define LAT_MAX_BRANCH 16
#define LAT_MAX_IV 16
#define LAT_MAX_SOLS 24
#define LAT_GRID_SEEDS 4
#define LAT_REFINE_DEPTH 8
#define LAT_END_SAMPLES 8
#define LAT_AREA_POINTS 20001
#define LAT_ELL_AREA_POINTS 1025

/* Nelder-Mead */

#define LAT_NM_ITER 5000
#define LAT_NM_RESTARTS 8
#define LAT_NM_XTOL 1e-12
#define LAT_NM_FTOL 1e-14

/* cosets */

#define LAT_NUM_PRIMES 25
#define LAT_NUM_OPT 11
#define LAT_MAX_POWER 6
#define LAT_MAX_CANDS 6
#define LAT_HIST_STEP 0.002
#define LAT_BIT_STEP 0.05
#define LAT_MIN_LINES 8
#define LAT_TOP_SETS 8
#define LAT_MAX_COMBOS 200

static const uint32 lat_primes[LAT_NUM_PRIMES] = {
	2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
	53, 59, 61, 67, 71, 73, 79, 83, 89, 97
};

/* the powers of each prime that the score tables resolve */

static const uint32 lat_powers[LAT_NUM_PRIMES] = {
	6, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
	1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

#ifdef ROOT_LATTICE_DEBUG
/*-------------------------------------------------------------------------*/
/* a growable string for the JSON record */

typedef struct {
	char *buf;
	size_t len;
	size_t alloc;
} lat_str_t;

static void
lat_printf(lat_str_t *s, const char *fmt, ...)
{
	va_list ap;
	int n;

	while (1) {
		size_t room = s->alloc - s->len;

		va_start(ap, fmt);
		n = vsnprintf(s->buf + s->len, room, fmt, ap);
		va_end(ap);
		if (n >= 0 && (size_t)n < room)
			break;
		s->alloc = 2 * s->alloc + (n > 0 ? n : 0) + 1;
		s->buf = (char *)xrealloc(s->buf, s->alloc);
	}
	s->len += n;
}

static void
lat_num(lat_str_t *s, double x)
{
	if (x != x || x > 1e308 || x < -1e308)
		lat_printf(s, "null");
	else
		lat_printf(s, "%.17g", x);
}

static void
lat_mpz(lat_str_t *s, mpz_t x)
{
	char *str = mpz_get_str(NULL, 10, x);
	lat_printf(s, "\"%s\"", str);
	free(str);
}
#endif /* ROOT_LATTICE_DEBUG */

/*-------------------------------------------------------------------------*/
/* the size of a rotation. With W = L'L the radial weights, the
   squared size at skew s and translation t is |v|^2, v = L *
   (coefficients of the rotated polynomial at x + t, scaled by
   s^(i - d/2)). The degree d is 5, or 6 on one plane c2 = z of the
   degree 6 rotations (a = f + z*x^2*g) */

typedef struct {
	uint32 d, n;		/* degree, number of coefficients */
	double a[LAT_NMAX];
	double g0[LAT_NMAX];
	double g1[LAT_NMAX];
	double g2[LAT_NMAX];	/* x^2 * g (degree 6 ellipsoids) */
	double lt[LAT_NMAX][LAT_NMAX];
	double F0;		/* squared size the cap multiplies */
	double u_opt;		/* the continuous optimum over */
	double tau_opt;		/* (c0, c1, skew, translation) */
	double c_opt[2];
	double F_opt;
	double Q[2][2];		/* Gram matrix of the rotations there */
} lat_size_t;

static void
lat_size_init(lat_size_t *z, mpz_t *poly, mpz_t *lin, double norm,
		uint32 d)
{
	uint32 i, j, k;

	memset(z, 0, sizeof(lat_size_t));
	z->d = d;
	z->n = d + 1;
	for (i = 0; i < z->n; i++)
		z->a[i] = mpz_get_d(poly[i]);
	z->g0[0] = mpz_get_d(lin[0]);
	z->g0[1] = mpz_get_d(lin[1]);
	z->g1[1] = z->g0[0];
	z->g1[2] = z->g0[1];
	z->g2[2] = z->g0[0];
	z->g2[3] = z->g0[1];
	z->F0 = norm * norm;

	for (i = 0; i < z->n; i++) {
		for (j = i; j < z->n; j++) {
			double sum = cvp_radial_weight(z->d, i, j);

			for (k = 0; k < i; k++)
				sum -= z->lt[k][i] * z->lt[k][j];
			if (j == i)
				z->lt[i][i] = sqrt(sum);
			else
				z->lt[i][j] = sum / z->lt[i][i];
		}
	}
}

static void
lat_scaled(lat_size_t *z, const double *in, double s, double t,
		double *out)
{
	uint32 i, j;
	double b[LAT_NMAX];
	double sp;

	for (i = 0; i < z->n; i++)
		b[i] = in[i];
	for (i = 0; i < z->d; i++) {
		for (j = z->d - 1; (int32)j >= (int32)i; j--)
			b[j] += t * b[j + 1];
	}
	if (z->d == 5)
		sp = 1.0 / (s * s * sqrt(s));
	else if (z->d == 6)
		sp = 1.0 / (s * s * s);
	else
		sp = pow(s, -0.5 * z->d);
	for (i = 0; i < z->n; i++, sp *= s)
		b[i] *= sp;
	for (i = 0; i < z->n; i++) {
		double sum = 0;
		for (j = i; j < z->n; j++)
			sum += z->lt[i][j] * b[j];
		out[i] = sum;
	}
}

static double
lat_dot(const lat_size_t *z, const double *x, const double *y)
{
	uint32 i;
	double sum = 0;

	for (i = 0; i < z->n; i++)
		sum += x[i] * y[i];
	return sum;
}

static double
lat_floor_point(lat_size_t *z, double c1, double u, double tau,
		double *c0_out, double *m2_out)
{
	/* the squared size at (c1, s = e^u, t = tau*s) minimized
	   over c0, with the minimizing c0 and the curvature in c0 */

	uint32 i;
	double s = exp(u);
	double h[LAT_NMAX] = {0}, v[LAT_NMAX], m[LAT_NMAX];
	double m2, al;

	for (i = 0; i < z->n; i++)
		h[i] = z->a[i] + c1 * z->g1[i];
	lat_scaled(z, h, s, tau * s, v);
	lat_scaled(z, z->g0, s, tau * s, m);
	m2 = lat_dot(z, m, m);
	al = -lat_dot(z, m, v) / m2;
	for (i = 0; i < z->n; i++)
		v[i] += al * m[i];
	if (c0_out)
		*c0_out = al;
	if (m2_out)
		*m2_out = m2;
	return lat_dot(z, v, v);
}

static double
lat_size_point(lat_size_t *z, double c0, double c1, double u,
		double tau)
{
	uint32 i;
	double s = exp(u);
	double h[LAT_NMAX] = {0}, v[LAT_NMAX];

	for (i = 0; i < z->n; i++)
		h[i] = z->a[i] + c0 * z->g0[i] + c1 * z->g1[i];
	lat_scaled(z, h, s, tau * s, v);
	return lat_dot(z, v, v);
}

static double
lat_opt_point(lat_size_t *z, double u, double tau, double c[2])
{
	/* the squared size minimized over both rotations, by
	   Gram-Schmidt on the two rotation vectors */

	uint32 i;
	double s = exp(u);
	double v[LAT_NMAX], m0[LAT_NMAX], m1[LAT_NMAX];
	double n0, r01, n1, x0, x1;

	lat_scaled(z, z->a, s, tau * s, v);
	lat_scaled(z, z->g0, s, tau * s, m0);
	lat_scaled(z, z->g1, s, tau * s, m1);
	n0 = sqrt(lat_dot(z, m0, m0));
	for (i = 0; i < z->n; i++)
		m0[i] /= n0;
	r01 = lat_dot(z, m0, m1);
	for (i = 0; i < z->n; i++)
		m1[i] -= r01 * m0[i];
	n1 = sqrt(lat_dot(z, m1, m1));
	for (i = 0; i < z->n; i++)
		m1[i] /= n1;
	x0 = lat_dot(z, m0, v);
	x1 = lat_dot(z, m1, v);
	for (i = 0; i < z->n; i++)
		v[i] -= x0 * m0[i] + x1 * m1[i];
	if (c) {
		/* v + c0*M0 + c1*M1 = residual: solve the triangle */
		c[1] = -x1 / n1;
		c[0] = (-x0 - r01 * c[1]) / n0;
	}
	return lat_dot(z, v, v);
}

/*-------------------------------------------------------------------------*/
/* Nelder-Mead in 2 dimensions (the scipy defaults), minimizing
   log sizes over x = (log skew, translation / skew) */

typedef double (*lat_obj_t)(void *extra, const double x[2]);

static double
lat_nm_core(lat_obj_t f, void *extra, double x[2])
{
	uint32 i, j, iter;
	double p[3][2], fv[3];

	for (i = 0; i < 3; i++) {
		p[i][0] = x[0];
		p[i][1] = x[1];
	}
	for (i = 0; i < 2; i++) {
		if (x[i] != 0)
			p[i + 1][i] *= 1.05;
		else
			p[i + 1][i] = 0.00025;
	}
	for (i = 0; i < 3; i++)
		fv[i] = f(extra, p[i]);

	for (iter = 0; iter < LAT_NM_ITER; iter++) {
		double c[2], xr[2], xe[2], xc[2];
		double fr, fe, fc, dx, df;
		uint32 shrink = 0;

		/* sort */
		for (i = 0; i < 3; i++) {
			for (j = i + 1; j < 3; j++) {
				if (fv[j] < fv[i]) {
					double t0 = p[i][0], t1 = p[i][1];
					double tf = fv[i];
					p[i][0] = p[j][0]; p[i][1] = p[j][1];
					fv[i] = fv[j];
					p[j][0] = t0; p[j][1] = t1;
					fv[j] = tf;
				}
			}
		}
		dx = MAX(MAX(fabs(p[1][0] - p[0][0]), fabs(p[2][0] - p[0][0])),
				MAX(fabs(p[1][1] - p[0][1]), 
				fabs(p[2][1] - p[0][1])));
		df = MAX(fabs(fv[1] - fv[0]), fabs(fv[2] - fv[0]));
		if (dx <= LAT_NM_XTOL && df <= LAT_NM_FTOL)
			break;

		for (i = 0; i < 2; i++) {
			c[i] = 0.5 * (p[0][i] + p[1][i]);
			xr[i] = 2 * c[i] - p[2][i];
		}
		fr = f(extra, xr);
		if (fr < fv[0]) {
			for (i = 0; i < 2; i++)
				xe[i] = 3 * c[i] - 2 * p[2][i];
			fe = f(extra, xe);
			if (fe < fr) {
				p[2][0] = xe[0]; p[2][1] = xe[1]; fv[2] = fe;
			}
			else {
				p[2][0] = xr[0]; p[2][1] = xr[1]; fv[2] = fr;
			}
		}
		else if (fr < fv[1]) {
			p[2][0] = xr[0]; p[2][1] = xr[1]; fv[2] = fr;
		}
		else if (fr < fv[2]) {
			for (i = 0; i < 2; i++)
				xc[i] = 1.5 * c[i] - 0.5 * p[2][i];
			fc = f(extra, xc);
			if (fc <= fr) {
				p[2][0] = xc[0]; p[2][1] = xc[1]; fv[2] = fc;
			}
			else {
				shrink = 1;
			}
		}
		else {
			for (i = 0; i < 2; i++)
				xc[i] = 0.5 * c[i] + 0.5 * p[2][i];
			fc = f(extra, xc);
			if (fc < fv[2]) {
				p[2][0] = xc[0]; p[2][1] = xc[1]; fv[2] = fc;
			}
			else {
				shrink = 1;
			}
		}
		if (shrink) {
			for (j = 1; j < 3; j++) {
				for (i = 0; i < 2; i++)
					p[j][i] = p[0][i] + 0.5 * (p[j][i] - p[0][i]);
				fv[j] = f(extra, p[j]);
			}
		}
	}

	j = 0;
	for (i = 1; i < 3; i++) {
		if (fv[i] < fv[j])
			j = i;
	}
	x[0] = p[j][0];
	x[1] = p[j][1];
	return fv[j];
}

static double
lat_nm(lat_obj_t f, void *extra, double x[2])
{
	/* restarted until a restart stops improving */

	uint32 i;
	double prev = 1e300;
	double fx = 1e300;

	for (i = 0; i < LAT_NM_RESTARTS; i++) {
		fx = lat_nm_core(f, extra, x);
		if (prev - fx < 1e-12)
			break;
		prev = fx;
	}
	return fx;
}

typedef struct {
	lat_size_t *z;
	double c0, c1;
} lat_obj_data_t;

static double
lat_floor_obj(void *extra, const double x[2])
{
	lat_obj_data_t *o = (lat_obj_data_t *)extra;
	double f = lat_floor_point(o->z, o->c1, x[0], x[1], NULL, NULL);
	return log(MAX(f, 1e-300));
}

static double
lat_size_obj(void *extra, const double x[2])
{
	lat_obj_data_t *o = (lat_obj_data_t *)extra;
	double f = lat_size_point(o->z, o->c0, o->c1, x[0], x[1]);
	return log(MAX(f, 1e-300));
}

static double
lat_floor(lat_size_t *z, double c1, double st[2], double *c0_out,
		double *m2_out)
{
	/* the valley floor at c1: the size minimized over c0, skew
	   and translation, locally from st (updated) */

	lat_obj_data_t o;

	o.z = z;
	o.c0 = 0;
	o.c1 = c1;
	lat_nm(lat_floor_obj, &o, st);
	return lat_floor_point(z, c1, st[0], st[1], c0_out, m2_out);
}

static double
lat_size_min(lat_size_t *z, double c0, double c1, const double st[2])
{
	/* the size of (c0, c1) minimized over skew and translation,
	   locally from st */

	lat_obj_data_t o;
	double x[2];

	o.z = z;
	o.c0 = c0;
	o.c1 = c1;
	x[0] = st[0];
	x[1] = st[1];
	return exp(lat_nm(lat_size_obj, &o, x));
}

static void
lat_find_opt(lat_size_t *z)
{
	/* the continuous optimum near the input, and the Gram
	   matrix of the two rotations there */

	dpoly_t apoly;
	lat_obj_data_t o;
	double skew, xlate;
	double x[2];
	double s, m0[LAT_NMAX], m1[LAT_NMAX];
	uint32 i;

	apoly.degree = z->d;
	for (i = 0; i < z->n; i++)
		apoly.coeff[i] = z->a[i];
	size_min(&apoly, &skew, &xlate);

	/* the skew and (continuous) translation of the unrotated
	   input; minimizing over the rotations as well finds
	   spurious minima at skews far below 1, where both
	   rotations cancel a0 and a1 */

	o.z = z;
	o.c0 = 0;
	o.c1 = 0;
	x[0] = log(skew);
	x[1] = xlate / skew;
	lat_nm(lat_size_obj, &o, x);
	z->u_opt = x[0];
	z->tau_opt = x[1];
	z->F_opt = lat_opt_point(z, x[0], x[1], z->c_opt);

	s = exp(x[0]);
	lat_scaled(z, z->g0, s, x[1] * s, m0);
	lat_scaled(z, z->g1, s, x[1] * s, m1);
	z->Q[0][0] = lat_dot(z, m0, m0);
	z->Q[0][1] = z->Q[1][0] = lat_dot(z, m0, m1);
	z->Q[1][1] = lat_dot(z, m1, m1);
}

static double
lat_opt_obj(void *extra, const double x[2])
{
	lat_obj_data_t *o = (lat_obj_data_t *)extra;
	double f = lat_opt_point(o->z, x[0], x[1], NULL);
	return log(MAX(f, 1e-300));
}

static double
lat_plane_opt(lat_size_t *z, double u_in)
{
	/* a degree 6 plane's floor: the size minimized over both
	   rotations, skew and translation, from the best point of a
	   grid in (log skew, translation / skew) starting just
	   below the input's log skew u_in. Far from the input's
	   plane the best skew is many times the input's, so
	   lat_find_opt's fixed skew doesn't apply. Sets the optimum
	   and the Gram matrix there, and returns the floor */

	uint32 i, j;
	double best = 1e300;
	double x[2] = {u_in, 0};
	double s, m0[LAT_NMAX], m1[LAT_NMAX];
	lat_obj_data_t o;

	for (i = 0; i < 80; i++) {
		for (j = 0; j < 13; j++) {
			double u = u_in + 0.25 * ((int32)i - 8);
			double tau = -3.0 + 0.5 * j;
			double f = lat_opt_point(z, u, tau, NULL);

			if (f < best) {
				best = f;
				x[0] = u;
				x[1] = tau;
			}
		}
	}
	o.z = z;
	o.c0 = 0;
	o.c1 = 0;
	lat_nm(lat_opt_obj, &o, x);
	z->u_opt = x[0];
	z->tau_opt = x[1];
	z->F_opt = lat_opt_point(z, x[0], x[1], z->c_opt);

	s = exp(x[0]);
	lat_scaled(z, z->g0, s, x[1] * s, m0);
	lat_scaled(z, z->g1, s, x[1] * s, m1);
	z->Q[0][0] = lat_dot(z, m0, m0);
	z->Q[0][1] = z->Q[1][0] = lat_dot(z, m0, m1);
	z->Q[1][1] = lat_dot(z, m1, m1);
	return z->F_opt;
}

/*-------------------------------------------------------------------------*/
/* the per-line bounds */

typedef struct {
	double c1, lo, hi;
	double st[2];
} lat_sample_t;

typedef struct {
	lat_sample_t *s;
	uint32 n, alloc;
	double end_lo, end_hi;

	/* for interpolation, n + 2 entries with the ends */
	double *x, *cen, *hw2;
} lat_branch_t;

/* Degree 6: the region of a cap as a union of ellipsoids. At fixed
   (skew, translation) the squared size of f + (c0 + c1*x + c2*x^2)*g
   is |v + c0*m0 + c1*m1 + c2*m2|^2, a quadratic in c, so the points
   within the bound form an exact ellipsoid inside the region, and
   the region is the union of these over all (skew, translation).
   Ellipsoids at the optima of the planes and of lines across them,
   each added only where its point is not yet covered (15-16 at cap
   10 on RSA-768 inputs with 70-94 planes), cover all but slivers at
   the cap's edge (in a Python check, everything missed lay above
   0.98 times the cap). A line's interval in one
   ellipsoid is closed form, so the line's bounds are the union of
   those, with no optimizer; each plane's c1 extent and area come
   from the same set. The residuals are formed as vectors, since
   expanded dot products cancel badly */

typedef struct {
	double lo, hi;
	double st[2];
} lat_sspan_t;

typedef ell_t lat_ell_t;		/* stage2.h */
typedef ell_region_t lat_ellreg_t;

static double
lat_proj_out(const double *u, const double *w, uint32 n, double *out,
		double *coef)
{
	/* out = u minus its projection on w; returns |w|^2 */

	uint32 i;
	double ww = 0, uw = 0;

	for (i = 0; i < n; i++) {
		ww += w[i] * w[i];
		uw += u[i] * w[i];
	}
	*coef = (ww > 0) ? uw / ww : 0;
	for (i = 0; i < n; i++)
		out[i] = u[i] - *coef * w[i];
	return ww;
}

static uint32
lat_ell_iv1(const double *h, const double *m, uint32 n, double bound,
		double *lo, double *hi)
{
	/* where |h + c*m|^2 <= bound, as an interval in c */

	uint32 i;
	double r[LAT_NMAX], coef, mm, f = 0, half;

	mm = lat_proj_out(h, m, n, r, &coef);
	for (i = 0; i < n; i++)
		f += r[i] * r[i];
	if (!(f <= bound) || !(mm > 0))
		return 0;
	half = sqrt((bound - f) / mm);
	*lo = -coef - half;
	*hi = -coef + half;
	return 1;
}

static void
lat_ell_form(const lat_ell_t *e, uint32 n, double bound, double c2,
		double *form)
{
	/* on the plane c2, the ellipsoid's c0 interval at c1 has
	   center a + b*c1 and squared half width (bound - fmin -
	   q*(c1 - c1min)^2) / mm, with the residuals formed as
	   vectors */

	uint32 i;
	double h[LAT_NMAX], rp[LAT_NMAX], rq[LAT_NMAX], r[LAT_NMAX];
	double ca, cb, mm, q = 0, rpq = 0, c1min, fmin = 0;

	for (i = 0; i < n; i++)
		h[i] = e->v[i] + c2 * e->m[2][i];
	mm = lat_proj_out(h, e->m[0], n, rp, &ca);
	lat_proj_out(e->m[1], e->m[0], n, rq, &cb);
	for (i = 0; i < n; i++) {
		q += rq[i] * rq[i];
		rpq += rp[i] * rq[i];
	}
	c1min = (q > 0) ? -rpq / q : 0;
	for (i = 0; i < n; i++) {
		r[i] = rp[i] + c1min * rq[i];
		fmin += r[i] * r[i];
	}
	form[0] = -ca;
	form[1] = -cb;
	form[2] = c1min;
	form[3] = (bound - fmin) / mm;
	form[4] = q / mm;
}

static uint32
lat_ell_c1range(const lat_ell_t *e, uint32 n, double bound, double c2,
		double *lo, double *hi)
{
	/* the ellipsoid's c1 extent on the plane c2 (c0 free) */

	uint32 i;
	double h[LAT_NMAX], hp[LAT_NMAX], mp[LAT_NMAX], coef;

	for (i = 0; i < n; i++)
		h[i] = e->v[i] + c2 * e->m[2][i];
	lat_proj_out(h, e->m[0], n, hp, &coef);
	lat_proj_out(e->m[1], e->m[0], n, mp, &coef);
	return lat_ell_iv1(hp, mp, n, bound, lo, hi);
}

static uint32
lat_ellreg_covers(const lat_ellreg_t *R, double c0, double c1, double c2)
{
	/* is c inside one of the ellipsoids? */

	uint32 i, k;

	for (i = 0; i < R->num; i++) {
		const lat_ell_t *e = R->e + i;
		double f = 0;

		if (c2 < e->zlo || c2 > e->zhi)
			continue;
		for (k = 0; k < R->n; k++) {
			double w = e->v[k] + c0 * e->m[0][k] +
					c1 * e->m[1][k] + c2 * e->m[2][k];
			f += w * w;
		}
		if (f <= R->bound)
			return 1;
	}
	return 0;
}

static uint32
lat_ellreg_c1range(const lat_ellreg_t *R, double c2, double *lo,
		double *hi)
{
	/* the union of the ellipsoids' c1 ranges on the plane c2 */

	uint32 i, n = 0;

	*lo = 1e300;
	*hi = -1e300;
	for (i = 0; i < R->num; i++) {
		double a, b;

		if (c2 < R->e[i].zlo || c2 > R->e[i].zhi ||
		    !lat_ell_c1range(R->e + i, R->n, R->bound, c2, &a, &b))
			continue;
		*lo = MIN(*lo, a);
		*hi = MAX(*hi, b);
		n++;
	}
	return n;
}

static void
lat_ellreg_init(lat_ellreg_t *R, uint32 n, double bound)
{
	memset(R, 0, sizeof(lat_ellreg_t));
	R->n = n;
	R->bound = bound;
}

static void
lat_ellreg_free(lat_ellreg_t *R)
{
	free(R->e);
	free(R->form);
	memset(R, 0, sizeof(lat_ellreg_t));
}

void
ell_region_free(ell_region_t *R)
{
	lat_ellreg_free(R);
}

static uint32
lat_ell_zrange(lat_ell_t *e, uint32 n, double bound)
{
	/* the ellipsoid's c2 range: c0 and c1 projected out
	   (Gram-Schmidt); zero if it is empty at this bound */

	double hp[LAT_NMAX], m2p[LAT_NMAX], m1p[LAT_NMAX], t[LAT_NMAX];
	double coef;

	lat_proj_out(e->m[1], e->m[0], n, m1p, &coef);
	lat_proj_out(e->v, e->m[0], n, t, &coef);
	lat_proj_out(t, m1p, n, hp, &coef);
	lat_proj_out(e->m[2], e->m[0], n, t, &coef);
	lat_proj_out(t, m1p, n, m2p, &coef);
	if (!lat_ell_iv1(hp, m2p, n, bound, &e->zlo, &e->zhi)) {
		e->zlo = 1;
		e->zhi = 0;
		return 0;
	}
	return 1;
}

void
ell_region_set_bound(ell_region_t *R, double bound)
{
	uint32 i;

	R->bound = bound;
	R->form_valid = 0;
	for (i = 0; i < R->num; i++)
		lat_ell_zrange(R->e + i, R->n, bound);
}

static uint32
lat_ellreg_add(lat_ellreg_t *R, lat_size_t *z, const double st[2])
{
	/* the ellipsoid at (log skew, translation / skew) st of the
	   input polynomial (whose rotations g0, g1, g2 z holds);
	   returns 0 if no rotation there is within the bound */

	double s = exp(st[0]);
	lat_ell_t *e;

	if (R->num == R->alloc) {
		R->alloc = MAX(32, 2 * R->alloc);
		R->e = (lat_ell_t *)xrealloc(R->e,
				R->alloc * sizeof(lat_ell_t));
	}
	e = R->e + R->num;
	memset(e, 0, sizeof(lat_ell_t));
	e->st[0] = st[0];
	e->st[1] = st[1];
	lat_scaled(z, z->a, s, st[1] * s, e->v);
	lat_scaled(z, z->g0, s, st[1] * s, e->m[0]);
	lat_scaled(z, z->g1, s, st[1] * s, e->m[1]);
	lat_scaled(z, z->g2, s, st[1] * s, e->m[2]);
	if (!lat_ell_zrange(e, R->n, R->bound))
		return 0;
	R->num++;
	R->form_valid = 0;
	return 1;
}

typedef struct {
	double cap;
	double bound;
	double c1min, c1max;	/* extent of the valley from the optimum */
	double ylo, yhi;	/* hull of the branch ends */
	double area;
	uint32 num_branches;
	uint32 overflow;
	lat_branch_t br[LAT_MAX_BRANCH];
	double seconds;

	/* ellipsoid mode (degree 6): the plane c2 of a union of
	   ellipsoids, those covering it listed in eidx, in place of
	   the branches */
	lat_ellreg_t *ell;
	double c2;
	uint32 num_eidx;
	uint32 *eidx;
	double *form;		/* per ellipsoid on the plane: the c0
				   interval's center a + b*c1, and its
				   (bound - f(c1)) / m0.m0 with f(c1) =
				   fmin + q*(c1 - c1min)^2, as (a, b,
				   c1min, (bound - fmin) / mm, q / mm) */
	lat_sspan_t *tmp;	/* num_eidx raw intervals */
} lat_table_t;

typedef struct {
	double lo, hi, c0c;
	double st[2];
} lat_iv_t;

typedef struct {
	double fv, c0, m2;
	double st[2];
} lat_sol_t;

static void
lat_branch_push(lat_branch_t *b, double c1, double lo, double hi,
		const double st[2], uint32 front)
{
	lat_sample_t *r;

	if (b->n == b->alloc) {
		b->alloc = MAX(16, 2 * b->alloc);
		b->s = (lat_sample_t *)xrealloc(b->s,
				b->alloc * sizeof(lat_sample_t));
	}
	if (front) {
		memmove(b->s + 1, b->s, b->n * sizeof(lat_sample_t));
		r = b->s;
	}
	else {
		r = b->s + b->n;
	}
	b->n++;
	r->c1 = c1;
	r->lo = lo;
	r->hi = hi;
	r->st[0] = st[0];
	r->st[1] = st[1];
}

static int
lat_cmp_sample(const void *x, const void *y)
{
	const lat_sample_t *a = (const lat_sample_t *)x;
	const lat_sample_t *b = (const lat_sample_t *)y;
	return (a->c1 > b->c1) - (a->c1 < b->c1);
}

static int
lat_cmp_sol(const void *x, const void *y)
{
	const lat_sol_t *a = (const lat_sol_t *)x;
	const lat_sol_t *b = (const lat_sol_t *)y;
	return (a->fv > b->fv) - (a->fv < b->fv);
}

static int
lat_cmp_iv(const void *x, const void *y)
{
	const lat_iv_t *a = (const lat_iv_t *)x;
	const lat_iv_t *b = (const lat_iv_t *)y;
	return (a->lo > b->lo) - (a->lo < b->lo);
}

static uint32
lat_floor_minima(lat_size_t *z, double c1, double (*starts)[2],
		uint32 num_starts, lat_sol_t *sols)
{
	/* the valley floor's local minima at c1 found from the starts
	   and from the best local minima of a coarse grid in (log
	   skew, translation / skew) */

#define GRID_U 80
#define GRID_T 13
	lat_sol_t seeds[GRID_U * GRID_T];
	uint32 i, j, n = 0, num_seeds = 0;
	int32 di, dj;

	{
		double g[GRID_U][GRID_T];

		for (i = 0; i < GRID_U; i++) {
			for (j = 0; j < GRID_T; j++) {
				double u = z->u_opt + 0.25 * ((int32)i - 8);
				double tau = -3.0 + 0.5 * j;
				g[i][j] = lat_floor_point(z, c1, u, tau,
							NULL, NULL);
			}
		}
		for (i = 0; i < GRID_U; i++) {
			for (j = 0; j < GRID_T; j++) {
				uint32 is_min = 1;

				for (di = -1; di <= 1 && is_min; di++) {
					for (dj = -1; dj <= 1; dj++) {
						int32 ii = (int32)i + di;
						int32 jj = (int32)j + dj;
						if (ii < 0 || ii >= GRID_U ||
								jj < 0 || jj >= GRID_T)
							continue;
						if (g[ii][jj] < g[i][j]) {
							is_min = 0;
							break;
						}
					}
				}
				if (is_min) {
					lat_sol_t *sd = seeds + num_seeds++;
					sd->fv = g[i][j];
					sd->st[0] = z->u_opt + 0.25 * ((int32)i - 8);
					sd->st[1] = -3.0 + 0.5 * j;
				}
			}
		}
	}
	qsort(seeds, num_seeds, sizeof(lat_sol_t), lat_cmp_sol);

	for (i = 0; i < num_starts + MIN(num_seeds, LAT_GRID_SEEDS) &&
			n < LAT_MAX_SOLS; i++) {
		lat_sol_t *s = sols + n++;

		if (i < num_starts) {
			s->st[0] = starts[i][0];
			s->st[1] = starts[i][1];
		}
		else {
			s->st[0] = seeds[i - num_starts].st[0];
			s->st[1] = seeds[i - num_starts].st[1];
		}
		s->fv = lat_floor(z, c1, s->st, &s->c0, &s->m2);
	}
	return n;
#undef GRID_U
#undef GRID_T
}

static void
lat_interval_at(lat_size_t *z, double c1, lat_sol_t *s, double bound,
		double *lo_out, double *hi_out)
{
	/* the c0 interval around a floor minimum, by bisection
	   with the size minimized over skew and translation from
	   the minimum's (skew, translation) */

	int32 side;
	uint32 i;
	double lim[2];

	for (side = -1; side <= 1; side += 2) {
		double lo = 0;
		double hi = MAX(1.0, sqrt(MAX(bound - s->fv,
					z->F0 * 1e-9) / s->m2));

		while (lat_size_min(z, s->c0 + side * hi, c1, s->st) <=
				bound && hi < 1e300) {
			lo = hi;
			hi *= 2;
		}
		for (i = 0; i < 50; i++) {
			double mid = 0.5 * (lo + hi);
			if (lat_size_min(z, s->c0 + side * mid, c1,
					s->st) <= bound)
				lo = mid;
			else
				hi = mid;
		}
		lim[(side + 1) / 2] = s->c0 + side * lo;
	}
	*lo_out = lim[0];
	*hi_out = lim[1];
}

static uint32
lat_line_intervals(lat_size_t *z, double c1, double (*starts)[2],
		uint32 num_starts, double bound, lat_iv_t *ivs)
{
	/* the disjoint c0 intervals of the region on line c1, each
	   with the (skew, translation) of its floor minimum */

	uint32 i, j, n = 0, m;
	lat_sol_t sols[LAT_MAX_SOLS];
	uint32 num_sols = lat_floor_minima(z, c1, starts, num_starts, sols);

	for (i = 0; i < num_sols && n < LAT_MAX_IV; i++) {
		lat_sol_t *s = sols + i;
		uint32 inside = 0;

		if (s->fv > bound)
			continue;
		for (j = 0; j < n; j++) {
			if (ivs[j].lo <= s->c0 && s->c0 <= ivs[j].hi)
				inside = 1;
		}
		if (inside)
			continue;
		lat_interval_at(z, c1, s, bound, &ivs[n].lo, &ivs[n].hi);
		ivs[n].c0c = s->c0;
		ivs[n].st[0] = s->st[0];
		ivs[n].st[1] = s->st[1];
		n++;
	}

	/* merge overlaps */
	qsort(ivs, n, sizeof(lat_iv_t), lat_cmp_iv);
	for (i = m = 0; i < n; i++) {
		if (m > 0 && ivs[i].lo <= ivs[m - 1].hi)
			ivs[m - 1].hi = MAX(ivs[m - 1].hi, ivs[i].hi);
		else
			ivs[m++] = ivs[i];
	}
	return m;
}

static uint32
lat_closest_iv(lat_iv_t *ivs, uint32 n, double center)
{
	uint32 i, best = 0;

	for (i = 1; i < n; i++) {
		if (fabs(0.5 * (ivs[i].lo + ivs[i].hi) - center) <
				fabs(0.5 * (ivs[best].lo + ivs[best].hi) - center))
			best = i;
	}
	return best;
}

static void
lat_c1_extent(lat_size_t *z, double bound, double *c1min, double *c1max)
{
	/* where the valley floor reaches the bound on each side
	   of the optimum, by continuation along the valley */

	int32 sgn;
	uint32 i;
	double ends[2];
	double cs = z->c_opt[1];

	for (sgn = 1; sgn >= -1; sgn -= 2) {
		double st[2] = {z->u_opt, z->tau_opt};
		double st_last[2] = {z->u_opt, z->tau_opt};
		double d = 1.0, last = 0, lo, hi;

		while (1) {
			double st2[2] = {st[0], st[1]};
			double fv = lat_floor(z, cs + sgn * d, st2, NULL, NULL);

			if (fv > bound || d > 1e30)
				break;
			st[0] = st_last[0] = st2[0];
			st[1] = st_last[1] = st2[1];
			last = d;
			d *= 1.3;
		}
		lo = last;
		hi = d;
		for (i = 0; i < 50; i++) {
			double mid = 0.5 * (lo + hi);
			double st2[2] = {st_last[0], st_last[1]};

			if (lat_floor(z, cs + sgn * mid, st2, NULL, NULL) <=
					bound) {
				lo = mid;
				st_last[0] = st2[0];
				st_last[1] = st2[1];
			}
			else {
				hi = mid;
			}
		}
		ends[(sgn + 1) / 2] = cs + sgn * lo;
	}
	*c1min = ends[0];
	*c1max = ends[1];
}

static void
lat_refine_pair(lat_size_t *z, lat_table_t *tab, lat_sample_t *r0,
		lat_sample_t *r1, uint32 depth, double span,
		lat_branch_t *out)
{
	/* append to out the samples after r0 up to r1, inserting
	   midpoints where r0 and r1 disagree */

	double c0_ = 0.5 * (r0->lo + r0->hi);
	double c1_ = 0.5 * (r1->lo + r1->hi);
	double h0 = 0.5 * (r0->hi - r0->lo);
	double h1 = 0.5 * (r1->hi - r1->lo);
	uint32 bad = fabs(c1_ - c0_) > 0.25 * MAX(h0, h1) ||
			MAX(h0, h1) > 1.5 * MIN(h0, h1);

	if (bad && depth < LAT_REFINE_DEPTH &&
			r1->c1 - r0->c1 > 1e-6 * span) {
		double ym = 0.5 * (r0->c1 + r1->c1);
		double starts[2][2];
		lat_iv_t ivs[LAT_MAX_IV];
		uint32 n;

		starts[0][0] = r0->st[0]; starts[0][1] = r0->st[1];
		starts[1][0] = r1->st[0]; starts[1][1] = r1->st[1];
		n = lat_line_intervals(z, ym, starts, 2, tab->bound, ivs);
		if (n > 0) {
			lat_sample_t mid;
			lat_iv_t *iv = ivs + lat_closest_iv(ivs, n,
						0.5 * (c0_ + c1_));

			mid.c1 = ym;
			mid.lo = iv->lo;
			mid.hi = iv->hi;
			mid.st[0] = iv->st[0];
			mid.st[1] = iv->st[1];
			lat_refine_pair(z, tab, r0, &mid, depth + 1, span, out);
			lat_refine_pair(z, tab, &mid, r1, depth + 1, span, out);
			return;
		}
	}
	lat_branch_push(out, r1->c1, r1->lo, r1->hi, r1->st, 0);
}

static void
lat_table_build(lat_size_t *z, lat_table_t *tab, double cap,
		uint32 num_samples)
{
	uint32 i, k, n;
	uint32 nx = num_samples + 1;
	double *xs = (double *)xmalloc(nx * sizeof(double));
	double span, lo_s, hi_s;
	uint32 i0 = 0;
	uint32 center_live[LAT_MAX_BRANCH];
	uint32 num_center = 0;
	uint32 have_center = 0;
	int32 walk;
	double t0 = get_cpu_time();

	memset(tab, 0, sizeof(lat_table_t));
	tab->cap = cap;
	tab->bound = cap * cap * z->F0;
	lat_c1_extent(z, tab->bound, &tab->c1min, &tab->c1max);
	span = tab->c1max - tab->c1min;
	lo_s = tab->c1min - 0.1 * span;
	hi_s = tab->c1max + 0.1 * span;

	for (k = 0; k < num_samples; k++) {
		xs[k] = 0.5 * (lo_s + hi_s) + 0.5 * (hi_s - lo_s) *
				cos(M_PI * (k + 0.5) / num_samples);
	}
	xs[num_samples] = z->c_opt[1];
	for (i = 0; i < nx; i++) {	/* insertion sort */
		for (k = i; k > 0 && xs[k] < xs[k - 1]; k--) {
			double t = xs[k];
			xs[k] = xs[k - 1];
			xs[k - 1] = t;
		}
	}
	for (i = 1; i < nx; i++) {
		if (fabs(xs[i] - z->c_opt[1]) < fabs(xs[i0] - z->c_opt[1]))
			i0 = i;
	}

	/* walk outward from the optimum in each direction,
	   continuing the branches present at the optimum */

	for (walk = 1; walk >= -1; walk -= 2) {
		uint32 live[LAT_MAX_BRANCH];
		uint32 num_live = 0;
		lat_sample_t last[LAT_MAX_BRANCH];
		int32 ii;
		uint32 first = 1;

		if (have_center) {
			for (i = 0; i < num_center; i++) {
				uint32 b = center_live[i];
				live[num_live++] = b;
				last[b] = tab->br[b].s[0];
			}
		}

		for (ii = i0; ii >= 0 && ii < (int32)nx; ii += walk) {
			double y = xs[ii];
			double starts[LAT_MAX_BRANCH][2];
			uint32 num_starts = 0;
			lat_iv_t ivs[LAT_MAX_IV];
			uint32 num_ivs;
			uint32 new_live[LAT_MAX_BRANCH];
			uint32 num_new = 0;
			uint32 used[LAT_MAX_BRANCH] = {0};

			if (first && have_center) {
				first = 0;
				continue;
			}
			first = 0;

			for (i = 0; i < num_live; i++) {
				starts[num_starts][0] = last[live[i]].st[0];
				starts[num_starts][1] = last[live[i]].st[1];
				num_starts++;
			}
			if (num_starts == 0) {
				starts[0][0] = z->u_opt;
				starts[0][1] = z->tau_opt;
				num_starts = 1;
			}
			num_ivs = lat_line_intervals(z, y, starts, num_starts,
						tab->bound, ivs);

			for (k = 0; k < num_ivs; k++) {
				lat_iv_t *iv = ivs + k;
				double best_d = 1e300;
				uint32 best_b = 0, b;

				for (i = 0; i < num_live; i++) {
					lat_sample_t *l;
					double d;

					b = live[i];
					if (used[b])
						continue;
					l = last + b;
					d = fabs(iv->c0c - 0.5 * (l->lo + l->hi)) /
						MAX(l->hi - l->lo, iv->hi - iv->lo);
					if (d < best_d) {
						best_d = d;
						best_b = b;
					}
				}
				if (best_d < 1.0) {
					b = best_b;
					used[b] = 1;
				}
				else {
					if (tab->num_branches == LAT_MAX_BRANCH) {
						tab->overflow = 1;
						continue;
					}
					b = tab->num_branches++;
				}
				lat_branch_push(tab->br + b, y, iv->lo, iv->hi,
						iv->st, 0);
				last[b] = tab->br[b].s[tab->br[b].n - 1];
				new_live[num_new++] = b;
			}
			num_live = num_new;
			memcpy(live, new_live, num_new * sizeof(uint32));
			if (!have_center) {
				have_center = 1;
				num_center = num_new;
				memcpy(center_live, new_live,
						num_new * sizeof(uint32));
			}
		}
	}

	for (k = 0; k < tab->num_branches; k++) {
		lat_branch_t *b = tab->br + k;
		lat_branch_t out;
		int32 side;

		qsort(b->s, b->n, sizeof(lat_sample_t), lat_cmp_sample);

		/* refinement where neighboring samples disagree */

		memset(&out, 0, sizeof(out));
		lat_branch_push(&out, b->s[0].c1, b->s[0].lo, b->s[0].hi,
				b->s[0].st, 0);
		for (i = 0; i + 1 < b->n; i++)
			lat_refine_pair(z, tab, b->s + i, b->s + i + 1, 0,
					span, &out);
		free(b->s);
		b->s = out.s;
		b->n = out.n;
		b->alloc = out.alloc;

		/* the ends, where the floor reaches the bound, between
		   the outer sample and the next sample of the walk */

		for (side = -1; side <= 1; side += 2) {
			lat_sample_t *r = (side < 0) ? b->s : b->s + b->n - 1;
			double y0 = r->c1, y1 = 0;
			double st[2] = {r->st[0], r->st[1]};
			double lo, hi;
			uint32 found = 0;

			for (i = 0; i < nx; i++) {
				if (side < 0 && xs[i] < y0) {
					y1 = xs[i];
					found = 1;
				}
				if (side > 0 && xs[i] > y0 && !found) {
					y1 = xs[i];
					found = 1;
				}
			}
			if (!found)
				y1 = y0 + side * 0.05 * span;
			lo = y0;
			hi = y1;
			for (i = 0; i < 40; i++) {
				double mid = 0.5 * (lo + hi);
				double st2[2] = {st[0], st[1]};

				if (lat_floor(z, mid, st2, NULL, NULL) <=
						tab->bound) {
					lo = mid;
					st[0] = st2[0];
					st[1] = st2[1];
				}
				else {
					hi = mid;
				}
			}
			if (side < 0)
				b->end_lo = lo;
			else
				b->end_hi = lo;
		}

		/* samples toward each end, where the center keeps
		   moving and the width goes to zero */

		for (side = -1; side <= 1; side += 2) {
			for (i = 0; i < LAT_END_SAMPLES; i++) {
				lat_sample_t r = (side < 0) ? b->s[0] :
							b->s[b->n - 1];
				double end = (side < 0) ? b->end_lo : b->end_hi;
				double gap = side * (end - r.c1);
				double ym, starts[1][2];
				lat_iv_t ivs[LAT_MAX_IV];
				lat_iv_t *iv;

				if (gap <= 2e-3 * span)
					break;
				ym = 0.5 * (r.c1 + end);
				starts[0][0] = r.st[0];
				starts[0][1] = r.st[1];
				n = lat_line_intervals(z, ym, starts, 1,
							tab->bound, ivs);
				if (n == 0)
					break;
				iv = ivs + lat_closest_iv(ivs, n,
						0.5 * (r.lo + r.hi));
				lat_branch_push(b, ym, iv->lo, iv->hi, iv->st,
						side < 0);
			}
		}

		/* interpolation arrays; the centers at the ends are
		   extrapolated from the outer samples */

		n = b->n + 2;
		b->x = (double *)xmalloc(n * sizeof(double));
		b->cen = (double *)xmalloc(n * sizeof(double));
		b->hw2 = (double *)xmalloc(n * sizeof(double));
		for (i = 0; i < b->n; i++) {
			double h = 0.5 * (b->s[i].hi - b->s[i].lo);
			b->x[i + 1] = b->s[i].c1;
			b->cen[i + 1] = 0.5 * (b->s[i].hi + b->s[i].lo);
			b->hw2[i + 1] = h * h;
		}
		b->x[0] = b->end_lo;
		b->x[n - 1] = b->end_hi;
		b->hw2[0] = b->hw2[n - 1] = 0;
		if (b->n > 1) {
			double *c = b->cen, *x = b->x;
			c[0] = c[1] + (c[1] - c[2]) * (x[1] - x[0]) /
					MAX(x[2] - x[1], 1e-300);
			c[n - 1] = c[n - 2] + (c[n - 2] - c[n - 3]) *
					(x[n - 1] - x[n - 2]) /
					MAX(x[n - 2] - x[n - 3], 1e-300);
		}
		else {
			b->cen[0] = b->cen[n - 1] = b->cen[1];
		}
	}

	tab->ylo = 1e300;
	tab->yhi = -1e300;
	for (k = 0; k < tab->num_branches; k++) {
		tab->ylo = MIN(tab->ylo, tab->br[k].end_lo);
		tab->yhi = MAX(tab->yhi, tab->br[k].end_hi);
	}
	free(xs);
	tab->seconds = get_cpu_time() - t0;
}

static void
lat_table_free(lat_table_t *tab)
{
	free(tab->eidx);
	free(tab->tmp);
	free(tab->form);
	tab->eidx = NULL;
	tab->tmp = NULL;
	tab->form = NULL;
	uint32 k;

	for (k = 0; k < tab->num_branches; k++) {
		free(tab->br[k].s);
		free(tab->br[k].x);
		free(tab->br[k].cen);
		free(tab->br[k].hw2);
	}
}

static uint32
lat_branch_at(lat_branch_t *b, double y, uint32 *hint,
		double *lo, double *hi)
{
	/* the interpolated interval of a branch at y; zero if y is
	   beyond the branch's ends. *hint is the segment of the
	   last call, for queries in increasing y */

	uint32 j = *hint;
	uint32 n = b->n + 2;
	double f, c, h2;

	if (y < b->end_lo || y > b->end_hi)
		return 0;
	if (j > n - 2)
		j = n - 2;
	while (j + 2 < n && b->x[j + 1] < y)
		j++;
	while (j > 0 && b->x[j] > y)
		j--;
	*hint = j;

	f = (b->x[j + 1] > b->x[j]) ?
		(y - b->x[j]) / (b->x[j + 1] - b->x[j]) : 0;
	c = b->cen[j] + f * (b->cen[j + 1] - b->cen[j]);
	h2 = b->hw2[j] + f * (b->hw2[j + 1] - b->hw2[j]);
	h2 = sqrt(MAX(h2, 0));
	*lo = c - h2;
	*hi = c + h2;
	return 1;
}

typedef struct {
	double lo, hi;
} lat_span_t;

static int
lat_cmp_span(const void *x, const void *y)
{
	const lat_span_t *a = (const lat_span_t *)x;
	const lat_span_t *b = (const lat_span_t *)y;
	return (a->lo > b->lo) - (a->lo < b->lo);
}

static uint32
lat_ell_spans(lat_table_t *tab, double y, lat_sspan_t *out)
{
	/* ellipsoid mode: the merged intervals of the ellipsoids
	   covering the plane, at most LAT_MAX_BRANCH; each with the
	   (skew, translation) of its widest member, for the size
	   model */

	uint32 k, n = 0, m;
	lat_ellreg_t *R = tab->ell;
	lat_sspan_t *t = tab->tmp;
	double wmax[LAT_MAX_BRANCH];

	for (k = 0; k < tab->num_eidx; k++) {
		const double *fm = tab->form + 5 * k;
		double d = y - fm[2];
		double h2 = fm[3] - fm[4] * d * d;
		double c, h;

		if (!(h2 >= 0))
			continue;
		c = fm[0] + fm[1] * y;
		h = sqrt(h2);
		t[n].lo = c - h;
		t[n].hi = c + h;
		t[n].st[0] = R->e[tab->eidx[k]].st[0];
		t[n].st[1] = R->e[tab->eidx[k]].st[1];
		n++;
	}
	for (k = 1; k < n; k++) {
		lat_sspan_t x = t[k];
		uint32 i = k;

		while (i > 0 && t[i - 1].lo > x.lo) {
			t[i] = t[i - 1];
			i--;
		}
		t[i] = x;
	}
	for (k = m = 0; k < n; k++) {
		double w = t[k].hi - t[k].lo;

		if (m > 0 && t[k].lo <= out[m - 1].hi) {
			out[m - 1].hi = MAX(out[m - 1].hi, t[k].hi);
			if (w > wmax[m - 1]) {
				wmax[m - 1] = w;
				out[m - 1].st[0] = t[k].st[0];
				out[m - 1].st[1] = t[k].st[1];
			}
		}
		else if (m < LAT_MAX_BRANCH) {
			out[m] = t[k];
			wmax[m++] = w;
		}
	}
	return m;
}

static uint32
lat_table_at(lat_table_t *tab, double y, uint32 *hints, lat_span_t *out)
{
	/* the merged intervals of all branches at y */

	uint32 k, n = 0, m;

	if (tab->ell) {
		lat_sspan_t sp[LAT_MAX_BRANCH];

		n = lat_ell_spans(tab, y, sp);
		for (k = 0; k < n; k++) {
			out[k].lo = sp[k].lo;
			out[k].hi = sp[k].hi;
		}
		return n;
	}

	for (k = 0; k < tab->num_branches; k++) {
		if (lat_branch_at(tab->br + k, y, hints + k,
				&out[n].lo, &out[n].hi))
			n++;
	}
	if (n > 1)
		qsort(out, n, sizeof(lat_span_t), lat_cmp_span);
	for (k = m = 0; k < n; k++) {
		if (m > 0 && out[k].lo <= out[m - 1].hi)
			out[m - 1].hi = MAX(out[m - 1].hi, out[k].hi);
		else
			out[m++] = out[k];
	}
	return m;
}

static void
lat_table_area(lat_table_t *tab)
{
	uint32 i, k, n;
	uint32 hints[LAT_MAX_BRANCH] = {0};
	lat_span_t sp[LAT_MAX_BRANCH];
	uint32 npts = tab->ell ? LAT_ELL_AREA_POINTS : LAT_AREA_POINTS;
	double h = (tab->yhi - tab->ylo) / (npts - 1);
	double area = 0;

	if (tab->num_branches == 0 || !(h > 0)) {
		tab->area = 0;
		return;
	}
	for (i = 0; i < npts; i++) {
		double y = tab->ylo + i * h;
		double len = 0;

		n = lat_table_at(tab, y, hints, sp);
		for (k = 0; k < n; k++)
			len += sp[k].hi - sp[k].lo;
		area += (i == 0 || i == npts - 1) ? 0.5 * len : len;
	}
	tab->area = area * h;
}

static void
lat_table_from_ell(lat_table_t *tab, lat_ellreg_t *R, double c2, double cap)
{
	/* ellipsoid mode: the plane c2 of the union of ellipsoids R
	   as a table, with its c1 range and area */

	uint32 i;
	double t0 = get_cpu_time();

	memset(tab, 0, sizeof(lat_table_t));
	tab->cap = cap;
	tab->bound = R->bound;
	tab->ell = R;
	tab->c2 = c2;
	tab->ylo = 1e300;
	tab->yhi = -1e300;
	tab->eidx = (uint32 *)xmalloc(MAX(R->num, 1) * sizeof(uint32));
	tab->form = (double *)xmalloc(5 * MAX(R->num, 1) * sizeof(double));
	for (i = 0; i < R->num; i++) {
		lat_ell_t *e = R->e + i;
		double lo, hi;

		if (c2 < e->zlo || c2 > e->zhi ||
		    !lat_ell_c1range(e, R->n, R->bound, c2, &lo, &hi))
			continue;
		lat_ell_form(e, R->n, R->bound, c2,
				tab->form + 5 * tab->num_eidx);
		tab->eidx[tab->num_eidx++] = i;
		tab->ylo = MIN(tab->ylo, lo);
		tab->yhi = MAX(tab->yhi, hi);
	}
	tab->tmp = (lat_sspan_t *)xmalloc(MAX(tab->num_eidx, 1) *
					sizeof(lat_sspan_t));
	if (tab->num_eidx == 0) {
		tab->ylo = tab->yhi = 0;
	}
	else {
		tab->num_branches = 1;
		tab->c1min = tab->ylo;
		tab->c1max = tab->yhi;
	}
	lat_table_area(tab);
	tab->seconds = get_cpu_time() - t0;
}

/*-------------------------------------------------------------------------*/
/* per-prime root scores and their distributions. The score of a
   cell (c0, c1) mod p^k is the root sieve's: -log(p) p/(p+1) times
   the expected number of roots counted with multiplicity to p^k,
   so alpha = sum over p of (log(p)/(p-1) + score) */

typedef struct {
	int32 lo;		/* bin of pmf[0] */
	uint32 n;
	double *pmf;
} lat_dist_t;

typedef struct {
	uint32 n;
	int32 *bin;
	double *w;
} lat_hist_t;

typedef struct {
	double mean;
	uint32 num_conds;
	uint32 q, r[2];		/* root(s) r mod q */
	uint32 C;		/* c0 + r*c1 = C mod q (one root) */
	uint32 a, b;		/* class (c0, c1) mod q (two roots) */
	uint32 nroots;		/* roots mod p of the class (two roots) */
	lat_hist_t hist;
} lat_cand_t;

typedef struct {
	uint32 num;
	lat_cand_t c[LAT_MAX_CANDS];
} lat_option_t;

typedef struct {
	uint32 p, k, m;
	double *score;		/* m*m, cell (c0, c1) at c0*m + c1 */
	double mean;
	lat_hist_t hist;
	uint32 d;		/* degree of f */
	uint32 fm[LAT_NMAX];	/* f mod m */
	uint32 lm[2];		/* g mod m */

	/* options (primes up to 31): one root mod p^j at opt[j-1],
	   two roots at opt[k] */
	lat_option_t opt[LAT_MAX_POWER + 1];
} lat_prime_t;

typedef struct {
	lat_prime_t primes[LAT_NUM_PRIMES];
	lat_dist_t base;	/* the primes without options */
	double const_term;
	uint32 shared;		/* primes belong to a lat_rcache_t */
} lat_roots_t;

static uint32
lat_eval_mod(const uint32 *c, uint32 deg, uint32 x, uint32 q)
{
	int32 i;
	uint64 acc = 0;

	for (i = deg; i >= 0; i--)
		acc = (acc * x + c[i] % q) % q;
	return (uint32)acc;
}

static int
lat_cmp_int(const void *x, const void *y)
{
	int32 a = *(const int32 *)x;
	int32 b = *(const int32 *)y;
	return (a > b) - (a < b);
}

/* scratch for building root tables, sized for the largest
   modulus and allocated once per lat_roots_init call or per
   degree 6 cache */

typedef struct {
	uint32 *cnt;		/* m*m root counts */
	uint32 *nq;		/* q*q line counts for one power q */
	double *score;		/* m*m cell scores */
	double *vals;		/* m*m scores of one candidate's cells */
	int32 *bins;		/* m*m histogram bins */
	lat_cand_t *cands;	/* m*m option candidates */
} lat_scratch_t;

static void
lat_hist_build(lat_hist_t *h, const double *vals, uint32 n, int32 *bins)
{
	/* bins is scratch for n entries; h keeps only the distinct
	   bins */

	uint32 i, m;

	for (i = 0; i < n; i++)
		bins[i] = (int32)floor(vals[i] / LAT_HIST_STEP + 0.5);
	qsort(bins, n, sizeof(int32), lat_cmp_int);
	for (i = m = 0; i < n; i++)
		m += (i == 0 || bins[i] != bins[i - 1]);
	h->bin = (int32 *)xmalloc(m * sizeof(int32));
	h->w = (double *)xmalloc(m * sizeof(double));
	for (i = m = 0; i < n; i++) {
		if (m > 0 && h->bin[m - 1] == bins[i]) {
			h->w[m - 1] += 1;
		}
		else {
			h->bin[m] = bins[i];
			h->w[m++] = 1;
		}
	}
	for (i = 0; i < m; i++)
		h->w[i] /= n;
	h->n = m;
}

static void
lat_hist_free(lat_hist_t *h)
{
	free(h->bin);
	free(h->w);
	memset(h, 0, sizeof(lat_hist_t));
}

static void
lat_dist_conv(lat_dist_t *d, const lat_hist_t *h)
{
	/* d = d convolved with h */

	uint32 i, j;
	int32 hlo = h->bin[0];
	uint32 hspan = h->bin[h->n - 1] - hlo;
	uint32 n = d->n + hspan;
	double *pmf = (double *)xcalloc(n, sizeof(double));

	for (j = 0; j < h->n; j++) {
		uint32 off = h->bin[j] - hlo;
		double w = h->w[j];
		double *out = pmf + off;

		for (i = 0; i < d->n; i++)
			out[i] += w * d->pmf[i];
	}
	free(d->pmf);
	d->pmf = pmf;
	d->n = n;
	d->lo += hlo;
}

static uint32
lat_cand_cells(lat_prime_t *P, lat_cand_t *c, double *vals)
{
	/* the scores of the cells mod m in the candidate's coset */

	uint32 i, j, n = 0;
	uint32 m = P->m, q = c->q;

	if (c->num_conds == 1) {
		for (j = 0; j < m; j++) {
			uint32 c0 = (uint32)((c->C + (uint64)(q - c->r[0]) *
						(j % q)) % q);
			for (i = c0; i < m; i += q)
				vals[n++] = P->score[i * m + j];
		}
	}
	else {
		for (i = c->a; i < m; i += q) {
			for (j = c->b; j < m; j += q)
				vals[n++] = P->score[i * m + j];
		}
	}
	return n;
}

static void
lat_cand_finish(lat_prime_t *P, lat_cand_t *c, lat_scratch_t *S,
		uint32 want_hist)
{
	double *vals = S->vals;
	uint32 i, n = lat_cand_cells(P, c, vals);
	double sum = 0;

	for (i = 0; i < n; i++)
		sum += vals[i];
	c->mean = sum / n;
	if (want_hist)
		lat_hist_build(&c->hist, vals, n, S->bins);
}

static int
lat_cmp_cand(const void *x, const void *y)
{
	const lat_cand_t *a = (const lat_cand_t *)x;
	const lat_cand_t *b = (const lat_cand_t *)y;
	return (a->mean > b->mean) - (a->mean < b->mean);
}

static uint32
lat_root_coset(lat_prime_t *P, uint32 r, uint32 q)
{
	/* C with c0 + r*c1 = C mod q for root r: C = -f(r)/g(r) */

	uint32 fr = lat_eval_mod(P->fm, P->d, r, q);
	uint32 gr = lat_eval_mod(P->lm, 1, r, q);
	uint32 inv = mp_modinv_1(gr, q);

	return (uint32)((uint64)(q - fr) % q * inv % q);
}

static void
lat_prime_options(lat_prime_t *P, lat_scratch_t *S)
{
	uint32 j, r, r2;
	uint32 p = P->p;
	lat_cand_t *all = S->cands;
	uint32 num_all;
	uint32 q;

	for (j = 1, q = p; j <= P->k; j++, q *= p) {
		lat_option_t *o = P->opt + j - 1;

		num_all = 0;
		for (r = 0; r < q; r++) {
			lat_cand_t *c;

			if (lat_eval_mod(P->lm, 1, r, p) == 0)
				continue;
			c = all + num_all++;
			memset(c, 0, sizeof(lat_cand_t));
			c->num_conds = 1;
			c->q = q;
			c->r[0] = r;
			c->C = lat_root_coset(P, r, q);
			lat_cand_finish(P, c, S, 0);
		}
		qsort(all, num_all, sizeof(lat_cand_t), lat_cmp_cand);
		o->num = MIN(num_all, LAT_MAX_CANDS);
		for (r = 0; r < o->num; r++) {
			o->c[r] = all[r];
			lat_cand_finish(P, o->c + r, S, 1);
		}
	}

	/* two roots fix the class mod p; pairs from the same
	   many-rooted class give the same coset */

	num_all = 0;
	for (r = 0; r < p; r++) {
		if (lat_eval_mod(P->lm, 1, r, p) == 0)
			continue;
		for (r2 = r + 1; r2 < p; r2++) {
			uint32 C1, C2, a, b, x, i, dup = 0;
			uint32 fc[LAT_NMAX];
			lat_cand_t *c;

			if (lat_eval_mod(P->lm, 1, r2, p) == 0)
				continue;
			C1 = lat_root_coset(P, r, p);
			C2 = lat_root_coset(P, r2, p);
			b = (uint32)((uint64)((C1 + p - C2) % p) *
					mp_modinv_1(r + p - r2, p) % p);
			a = (C1 + p * p - r * b % p) % p;
			for (i = 0; i < num_all; i++) {
				if (all[i].a == a && all[i].b == b)
					dup = 1;
			}
			if (dup)
				continue;

			c = all + num_all++;
			memset(c, 0, sizeof(lat_cand_t));
			c->num_conds = 2;
			c->q = p;
			c->r[0] = r;
			c->r[1] = r2;
			c->a = a;
			c->b = b;

			/* f + (a + b x) g mod p */
			for (i = 0; i <= P->d; i++)
				fc[i] = P->fm[i] % p;
			fc[0] = (fc[0] + a * (P->lm[0] % p)) % p;
			fc[1] = (fc[1] + a * (P->lm[1] % p) +
					b * (P->lm[0] % p)) % p;
			fc[2] = (fc[2] + b * (P->lm[1] % p)) % p;
			for (x = 0; x < p; x++) {
				if (lat_eval_mod(fc, P->d, x, p) == 0)
					c->nroots++;
			}
			lat_cand_finish(P, c, S, 0);
		}
	}
	qsort(all, num_all, sizeof(lat_cand_t), lat_cmp_cand);
	P->opt[P->k].num = MIN(num_all, LAT_MAX_CANDS);
	for (r = 0; r < P->opt[P->k].num; r++) {
		P->opt[P->k].c[r] = all[r];
		lat_cand_finish(P, P->opt[P->k].c + r, S, 1);
	}
}

static uint32
lat_prime_modulus(uint32 i)
{
	uint32 j, m = lat_primes[i];

	for (j = 1; j < lat_powers[i]; j++)
		m *= lat_primes[i];
	return m;
}

static void
lat_scratch_init(lat_scratch_t *S)
{
	uint32 i, n = 0;

	for (i = 0; i < LAT_NUM_PRIMES; i++)
		n = MAX(n, lat_prime_modulus(i));
	n *= n;
	S->cnt = (uint32 *)xmalloc(n * sizeof(uint32));
	S->nq = (uint32 *)xmalloc(n * sizeof(uint32));
	S->score = (double *)xmalloc(n * sizeof(double));
	S->vals = (double *)xmalloc(n * sizeof(double));
	S->bins = (int32 *)xmalloc(n * sizeof(int32));
	S->cands = (lat_cand_t *)xmalloc(n * sizeof(lat_cand_t));
}

static void
lat_scratch_free(lat_scratch_t *S)
{
	free(S->cnt);
	free(S->nq);
	free(S->score);
	free(S->vals);
	free(S->bins);
	free(S->cands);
}

void
lat_score_grid(uint32 p, uint32 k, const uint32 *fm, uint32 d,
		const uint32 *lm, uint32 *cnt, uint32 *nq, double *score)
{
	/* score[c0*m + c1], m = p^k: dlog times the mean over x mod
	   m of the number of j <= k with p^j | (f + (c0 + c1 x) g)(x),
	   with f mod m in fm[0..d] and g mod m in lm[0..1]; cnt
	   (m*m) and nq (m*m) are scratch.

	   Whether p^j divides depends only on x, c0, c1 mod
	   q = p^j, so the count is the sum over j of (m/q)
	   times the number of x mod q whose condition the
	   class (c0, c1) mod q meets. For each x that
	   condition is a line a = t - b x mod q/p^v(g(x)), or
	   every class if g(x) and f(x) are both 0 mod q */

	uint32 j, x, c0, c1, q, m;
	double dlog = -log((double)p) * p / (p + 1);

	for (j = 1, m = p; j < k; j++)
		m *= p;

	memset(cnt, 0, m * m * sizeof(uint32));
	for (j = 1, q = p; j <= k; j++, q *= p) {
		uint32 mult = m / q;
		uint32 all = 0;
		uint32 a, b, a0, aq;

		memset(nq, 0, q * q * sizeof(uint32));
		for (x = 0; x < q; x++) {
			uint32 G = lat_eval_mod(lm, 1, x, q);
			uint32 F = lat_eval_mod(fm, d, x, q);
			uint32 pv = 1, qq, u, t, xq;

			if (G == 0) {
				all += (F == 0);
				continue;
			}
			while (G % (pv * p) == 0)
				pv *= p;
			if (F % pv != 0)
				continue;
			qq = q / pv;
			u = (G / pv) % qq;
			t = (uint32)((uint64)((qq - (F / pv) % qq) % qq) *
					mp_modinv_1(u, qq) % qq);
			xq = x % qq;
			for (b = 0; b < q; b++) {
				a0 = (uint32)((t + qq - (uint64)b * xq % qq)
						% qq);
				for (a = a0; a < q; a += qq)
					nq[a * q + b]++;
			}
		}

		for (c0 = aq = 0; c0 < m; c0++) {
			uint32 *row = cnt + c0 * m;
			const uint32 *src = nq + aq * q;

			for (c1 = b = 0; c1 < m; c1++) {
				row[c1] += mult * (src[b] + all);
				if (++b == q)
					b = 0;
			}
			if (++aq == q)
				aq = 0;
		}
	}

	for (c1 = 0; c1 < m; c1++) {
		for (c0 = 0; c0 < m; c0++)
			score[c0 * m + c1] = dlog * cnt[c0 * m + c1] / m;
	}
}

static void
lat_prime_build(lat_prime_t *P, uint32 i, mpz_t *poly, mpz_t *lin, uint32 d,
		lat_scratch_t *S)
{
	/* prime i's score grid (lat_score_grid), its distribution
	   and (for the option primes) its options; the grid lives
	   in S and is only needed while building */

	uint32 j, c0, c1;
	uint32 p = lat_primes[i];
	uint32 m = lat_prime_modulus(i);
	double sum = 0;

	memset(P, 0, sizeof(lat_prime_t));
	P->p = p;
	P->k = lat_powers[i];
	P->m = m;
	P->d = d;
	for (j = 0; j <= d; j++)
		P->fm[j] = mpz_fdiv_ui(poly[j], m);
	P->lm[0] = mpz_fdiv_ui(lin[0], m);
	P->lm[1] = mpz_fdiv_ui(lin[1], m);

	lat_score_grid(p, P->k, P->fm, d, P->lm, S->cnt, S->nq, S->score);
	P->score = S->score;
	for (c1 = 0; c1 < m; c1++) {
		for (c0 = 0; c0 < m; c0++)
			sum += P->score[c0 * m + c1];
	}
	P->mean = sum / ((double)m * m);
	lat_hist_build(&P->hist, P->score, m * m, S->bins);

	if (i < LAT_NUM_OPT)
		lat_prime_options(P, S);
	P->score = NULL;
}

static void
lat_prime_free(lat_prime_t *P)
{
	uint32 j, k;

	for (j = 0; j <= LAT_MAX_POWER; j++) {
		for (k = 0; k < P->opt[j].num; k++)
			lat_hist_free(&P->opt[j].c[k].hist);
	}
	lat_hist_free(&P->hist);
}

static void
lat_roots_start(lat_roots_t *R)
{
	memset(R, 0, sizeof(lat_roots_t));
	R->base.lo = 0;
	R->base.n = 1;
	R->base.pmf = (double *)xmalloc(sizeof(double));
	R->base.pmf[0] = 1;
}

static void
lat_roots_add(lat_roots_t *R, uint32 i)
{
	/* fold prime i (already in R->primes[i]) into the
	   constant term and, past the option primes, into the
	   base distribution */

	uint32 p = lat_primes[i];

	R->const_term += log((double)p) / (p - 1);
	if (i >= LAT_NUM_OPT)
		lat_dist_conv(&R->base, &R->primes[i].hist);
}

static void
lat_roots_init(lat_roots_t *R, mpz_t *poly, mpz_t *lin, uint32 d)
{
	uint32 i;
	lat_scratch_t S;

	lat_scratch_init(&S);
	lat_roots_start(R);
	for (i = 0; i < LAT_NUM_PRIMES; i++) {
		lat_prime_build(R->primes + i, i, poly, lin, d, &S);
		lat_roots_add(R, i);
	}
	lat_scratch_free(&S);
}

static void
lat_roots_free(lat_roots_t *R)
{
	uint32 i;

	if (!R->shared) {
		for (i = 0; i < LAT_NUM_PRIMES; i++)
			lat_prime_free(R->primes + i);
	}
	free(R->base.pmf);
}

/* Degree 6 planes f + z x^2 g: prime i's tables depend on z only
   through z mod m_i, so they are built once per residue and
   shared (read only) by every plane's lat_roots_t */

typedef struct {
	uint32 m[LAT_NUM_PRIMES];
	lat_prime_t **slot[LAT_NUM_PRIMES];
	lat_scratch_t S;
} lat_rcache_t;

static void
lat_rcache_init(lat_rcache_t *C)
{
	uint32 i;

	for (i = 0; i < LAT_NUM_PRIMES; i++) {
		C->m[i] = lat_prime_modulus(i);
		C->slot[i] = (lat_prime_t **)xcalloc(C->m[i],
						sizeof(lat_prime_t *));
	}
	lat_scratch_init(&C->S);
}

static void
lat_rcache_free(lat_rcache_t *C)
{
	uint32 i, j;

	for (i = 0; i < LAT_NUM_PRIMES; i++) {
		for (j = 0; j < C->m[i]; j++) {
			if (C->slot[i][j] != NULL) {
				lat_prime_free(C->slot[i][j]);
				free(C->slot[i][j]);
			}
		}
		free(C->slot[i]);
	}
	lat_scratch_free(&C->S);
}

static void
lat_roots_init_cached(lat_roots_t *R, lat_rcache_t *C, mpz_t *poly,
			mpz_t *lin, uint32 d, int64 z)
{
	/* poly is the plane z's polynomial */

	uint32 i;

	lat_roots_start(R);
	R->shared = 1;
	for (i = 0; i < LAT_NUM_PRIMES; i++) {
		int64 m = C->m[i];
		uint32 key = (uint32)(((z % m) + m) % m);
		lat_prime_t **P = C->slot[i] + key;

		if (*P == NULL) {
			*P = (lat_prime_t *)xmalloc(sizeof(lat_prime_t));
			lat_prime_build(*P, i, poly, lin, d, &C->S);
		}
		R->primes[i] = **P;
		lat_roots_add(R, i);
	}
}

static double
lat_tail(lat_roots_t *R, lat_cand_t **picks, double N, double *mean)
{
	/* the predicted best score of N points of a coset (the 1/N
	   quantile of the score distribution), with picks[i] the
	   candidate for option prime i or NULL; also the mean */

	uint32 i;
	lat_dist_t d;
	double cdf = 0, mu = 0;
	double best = 0;
	uint32 found = 0;

	d.lo = R->base.lo;
	d.n = R->base.n;
	d.pmf = (double *)xmalloc(d.n * sizeof(double));
	memcpy(d.pmf, R->base.pmf, d.n * sizeof(double));
	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_dist_conv(&d, picks[i] ? &picks[i]->hist :
					&R->primes[i].hist);
	}
	for (i = 0; i < d.n; i++) {
		double x = (d.lo + (int32)i) * LAT_HIST_STEP + R->const_term;

		cdf += d.pmf[i];
		mu += x * d.pmf[i];
		if (!found && cdf >= 1.0 / N) {
			best = x;
			found = 1;
		}
	}
	if (!found)
		best = (d.lo + (int32)d.n - 1) * LAT_HIST_STEP + R->const_term;
	free(d.pmf);
	*mean = mu;
	return best;
}

/*-------------------------------------------------------------------------*/
/* choosing the conditions */

#define LAT_NONE 0xff

typedef struct {
	double gain;		/* summed mean gain */
	double bits;
	double period;		/* product of the primes with 2 roots */
	uint8 choice[LAT_NUM_OPT];	/* j-1 for 1 root mod p^j, k for 2 */
	double tail;
	double mean;
} lat_set_t;

static double
lat_choice_bits(lat_prime_t *P, uint32 c)
{
	if (c == LAT_NONE)
		return 0;
	if (c == P->k)
		return 2 * log2((double)P->p);
	return (c + 1) * log2((double)P->p);
}

typedef struct {
	lat_set_t *sets;
	uint32 num, alloc;
} lat_setlist_t;

/* The dynamic program: the best summed mean gain (lowest, i.e.
   most roots) per LAT_BIT_STEP-bit bin of coset index, adding the
   option primes one at a time, each either fixed to two roots or
   free to take one root at any power or nothing. The sets of
   primes with two roots are enumerated prime by prime, and the DP
   takes one step per level of that recursion, so sets sharing a
   prefix share its steps. Level i keeps, per bin, the choice and
   previous bin of its best path; at each leaf the bins within 1
   bit of 'want' become sets */

typedef struct {
	lat_roots_t *R;
	lat_setlist_t *out;
	double want;
	double pmax;
	uint32 nb;
	double *gain[LAT_NUM_OPT + 1];
	uint8 *ch[LAT_NUM_OPT];
	uint32 *prev[LAT_NUM_OPT];

	/* per prime: the free choices, then the two-root choice
	   at index nfree, with their bin shifts and gains */
	uint32 nfree[LAT_NUM_OPT];
	uint8 choice[LAT_NUM_OPT][LAT_MAX_POWER + 2];
	uint32 shift[LAT_NUM_OPT][LAT_MAX_POWER + 2];
	double dg[LAT_NUM_OPT][LAT_MAX_POWER + 2];
} lat_dp_t;

static void
lat_dp_init(lat_dp_t *D, lat_roots_t *R, double want, double pmax,
		lat_setlist_t *out)
{
	uint32 i, j;

	D->R = R;
	D->out = out;
	D->want = want;
	D->pmax = pmax;
	D->nb = (uint32)((want + 2) / LAT_BIT_STEP) + 1;
	for (i = 0; i <= LAT_NUM_OPT; i++)
		D->gain[i] = (double *)xmalloc(D->nb * sizeof(double));
	for (i = 0; i < LAT_NUM_OPT; i++) {
		D->ch[i] = (uint8 *)xmalloc(D->nb);
		D->prev[i] = (uint32 *)xmalloc(D->nb * sizeof(uint32));
	}
	for (i = 0; i < D->nb; i++)
		D->gain[0][i] = 1e300;
	D->gain[0][0] = 0;

	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_prime_t *P = R->primes + i;
		uint32 n = 0;

		D->choice[i][n++] = LAT_NONE;
		for (j = 0; j < P->k; j++) {
			if (P->opt[j].num > 0)
				D->choice[i][n++] = j;
		}
		D->nfree[i] = n;
		D->choice[i][n++] = P->k;
		for (j = 0; j < n; j++) {
			uint32 c = D->choice[i][j];

			D->shift[i][j] = (uint32)floor(lat_choice_bits(P, c) /
						LAT_BIT_STEP + 0.5);
			D->dg[i][j] = (c == LAT_NONE) ? 0 :
					P->opt[c].c[0].mean - P->mean;
		}
	}
}

static void
lat_dp_free(lat_dp_t *D)
{
	uint32 i;

	for (i = 0; i <= LAT_NUM_OPT; i++)
		free(D->gain[i]);
	for (i = 0; i < LAT_NUM_OPT; i++) {
		free(D->ch[i]);
		free(D->prev[i]);
	}
}

static void
lat_dp_step(lat_dp_t *D, uint32 i, uint32 first, uint32 num)
{
	/* level i to level i + 1 with choices first..first+num-1 */

	uint32 b, j, nb = D->nb;
	const double *gain = D->gain[i];
	double *ngain = D->gain[i + 1];
	uint8 *ch = D->ch[i];
	uint32 *prev = D->prev[i];
	const uint8 *choice = D->choice[i] + first;
	const uint32 *shift = D->shift[i] + first;
	const double *dg = D->dg[i] + first;

	for (b = 0; b < nb; b++)
		ngain[b] = 1e300;
	for (b = 0; b < nb; b++) {
		if (gain[b] >= 1e300)
			continue;
		for (j = 0; j < num; j++) {
			uint32 bb = b + shift[j];
			double g = gain[b];

			if (bb >= nb)
				continue;
			if (choice[j] != LAT_NONE)
				g += dg[j];
			if (g < ngain[bb]) {
				ngain[bb] = g;
				ch[bb] = choice[j];
				prev[bb] = b;
			}
		}
	}
}

static void
lat_dp_emit(lat_dp_t *D, double period)
{
	uint32 i, b, nb = D->nb;
	const double *gain = D->gain[LAT_NUM_OPT];
	double want = D->want;
	lat_setlist_t *out = D->out;

	for (b = 0; b < nb; b++) {
		double bits = b * LAT_BIT_STEP;
		lat_set_t *s;
		uint32 bp;

		if (gain[b] >= 1e300)
			continue;
		if (!((bits >= want - 1.0 && bits <= want + 1.0) ||
				(want < 1.0 && bits <= 1.0)))
			continue;
		if (out->num == out->alloc) {
			out->alloc = MAX(64, 2 * out->alloc);
			out->sets = (lat_set_t *)xrealloc(out->sets,
					out->alloc * sizeof(lat_set_t));
		}
		s = out->sets + out->num++;
		memset(s, 0, sizeof(lat_set_t));
		s->gain = gain[b];
		s->period = period;
		for (i = LAT_NUM_OPT, bp = b; i-- > 0; ) {
			s->choice[i] = D->ch[i][bp];
			bp = D->prev[i][bp];
		}
		for (i = 0; i < LAT_NUM_OPT; i++)
			s->bits += lat_choice_bits(D->R->primes + i,
						s->choice[i]);
	}
}

static void
lat_subsets(lat_dp_t *D, uint32 i, double period, double bits)
{
	/* every set of primes with two roots whose c1 period leaves
	   enough lines and whose index is not already too large */

	lat_prime_t *P;

	if (i == LAT_NUM_OPT) {
		lat_dp_emit(D, period);
		return;
	}
	P = D->R->primes + i;
	lat_dp_step(D, i, 0, D->nfree[i]);
	lat_subsets(D, i + 1, period, bits);
	if (P->opt[P->k].num > 0) {
		double p = P->p;
		double b2 = bits + 2 * log2(p);

		if (period * p <= D->pmax && b2 < D->want + 2) {
			lat_dp_step(D, i, D->nfree[i], 1);
			lat_subsets(D, i + 1, period * p, b2);
		}
	}
}

static int
lat_cmp_set_gain(const void *x, const void *y)
{
	const lat_set_t *a = (const lat_set_t *)x;
	const lat_set_t *b = (const lat_set_t *)y;
	return (a->gain > b->gain) - (a->gain < b->gain);
}

/*-------------------------------------------------------------------------*/
/* cosets */

typedef struct {
	uint8 idx[LAT_NUM_OPT];	/* candidate index per option prime */
	double key;		/* summed mean, for enumeration */
	double tail, mean;
	double est_points;
	double bits;
	int64 period, step, delta;
	int64 o0, o1;
	int64 basis[2][2];
	uint32 counted;
	uint64 lines, nonempty;
	double points;
} lat_coset_t;

/*-------------------------------------------------------------------------*/
void
coset_init(coset_t *cs)
{
	coset_scratch_t *s = &cs->scratch;
	coset_work_t *w = &cs->work;

	mpz_init(s->x);
	mpz_init(s->m);
	mpz_init(s->inv);
	mpz_init(s->tmp);

	mpz_init(w->Q1);
	mpz_init(w->Rr);
	mpz_init(w->Cc);
	mpz_init(w->P2);
	mpz_init(w->A);
	mpz_init(w->B);
	mpz_init(w->step);
	mpz_init(w->base);
	mpz_init(w->delta);
}

/*-------------------------------------------------------------------------*/
void
coset_free(coset_t *cs)
{
	coset_scratch_t *s = &cs->scratch;
	coset_work_t *w = &cs->work;

	mpz_clear(s->x);
	mpz_clear(s->m);
	mpz_clear(s->inv);
	mpz_clear(s->tmp);

	mpz_clear(w->Q1);
	mpz_clear(w->Rr);
	mpz_clear(w->Cc);
	mpz_clear(w->P2);
	mpz_clear(w->A);
	mpz_clear(w->B);
	mpz_clear(w->step);
	mpz_clear(w->base);
	mpz_clear(w->delta);
}

/*-------------------------------------------------------------------------*/
static void
lat_crt(coset_scratch_t *s, mpz_t x, mpz_t m, mpz_t x2, mpz_t m2)
{
	/* x mod m and x2 mod m2 (coprime) -> x mod m*m2. m is left
	   alone, and x2 and m2 may be s->x and s->m */

	mpz_sub(s->tmp, x2, x);
	mpz_mod(s->tmp, s->tmp, m2);
	mpz_invert(s->inv, m, m2);
	mpz_mul(s->tmp, s->tmp, s->inv);
	mpz_mod(s->tmp, s->tmp, m2);
	mpz_mul(s->tmp, s->tmp, m);
	mpz_add(x, x, s->tmp);
	mpz_mul(s->tmp, m, m2);
	mpz_mod(x, x, s->tmp);
}

static void
lat_crt_ui(coset_scratch_t *s, mpz_t x, mpz_t m, uint32 r, uint32 q)
{
	/* x mod m and r mod q -> x mod m*q */

	mpz_set_ui(s->x, (unsigned long)r);
	mpz_set_ui(s->m, (unsigned long)q);
	lat_crt(s, x, m, s->x, s->m);
}

static int64
lat_line_base(coset_scratch_t *s, lat_coset_t *cs, int64 k)
{
	/* the c0 offset of line k of a coset, (o0 + k*delta) mod
	   step; the product needs more than 64 bits */

	int64_2gmp(k, s->x);
	int64_2gmp(cs->delta, s->tmp);
	mpz_mul(s->x, s->x, s->tmp);
	int64_2gmp(cs->o0, s->tmp);
	mpz_add(s->x, s->x, s->tmp);
	int64_2gmp(cs->step, s->m);
	mpz_fdiv_r(s->x, s->x, s->m);
	return gmp2int64(s->x);
}

static int64
lat_floordiv(int64 a, int64 b)
{
	int64 q = a / b;
	if ((a % b != 0) && ((a < 0) != (b < 0)))
		q--;
	return q;
}

static uint32
lat_coset_build(coset_t *cw, lat_roots_t *R, lat_set_t *set,
		lat_coset_t *cs, double Q[2][2])
{
	/* the line structure and reduced basis of a coset; returns
	   zero if it does not fit in 63 bits */

	uint32 i;
	coset_scratch_t *s = &cw->scratch;
	coset_work_t *w = &cw->work;

	mpz_set_ui(w->Q1, 1);
	mpz_set_ui(w->Rr, 0);
	mpz_set_ui(w->Cc, 0);
	mpz_set_ui(w->P2, 1);
	mpz_set_ui(w->A, 0);
	mpz_set_ui(w->B, 0);

	cs->bits = 0;
	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_cand_t *c;

		if (set->choice[i] == LAT_NONE)
			continue;
		c = R->primes[i].opt[set->choice[i]].c + cs->idx[i];
		cs->bits += log2((double)c->q) * c->num_conds;
		if (c->num_conds == 1) {
			lat_crt_ui(s, w->Rr, w->Q1, c->r[0], c->q);
			lat_crt_ui(s, w->Cc, w->Q1, c->C, c->q);
			mpz_mul_ui(w->Q1, w->Q1, (unsigned long)c->q);
		}
		else {
			lat_crt_ui(s, w->A, w->P2, c->a, c->q);
			lat_crt_ui(s, w->B, w->P2, c->b, c->q);
			mpz_mul_ui(w->P2, w->P2, (unsigned long)c->q);
		}
	}

	/* c1 = B + k*P2; c0 = Cc - Rr*c1 mod Q1 and A mod P2 */

	mpz_mul(w->step, w->Q1, w->P2);
	mpz_mul(w->base, w->Rr, w->B);
	mpz_sub(w->base, w->Cc, w->base);
	mpz_mod(w->base, w->base, w->Q1);
	lat_crt(s, w->base, w->Q1, w->A, w->P2);
	mpz_mul(w->delta, w->Rr, w->P2);
	mpz_neg(w->delta, w->delta);
	mpz_mod(w->delta, w->delta, w->Q1);
	mpz_set_ui(s->x, 0);
	lat_crt(s, w->delta, w->Q1, s->x, w->P2);

	if (mpz_sizeinbase(w->step, 2) > 62)
		return 0;

	/* P2 divides step, and the others are reduced */
	{
		int64 b[2][2];
		uint32 iter;

		cs->period = gmp2int64(w->P2);
		cs->step = gmp2int64(w->step);
		cs->delta = gmp2int64(w->delta);
		cs->o0 = gmp2int64(w->base);
		cs->o1 = gmp2int64(w->B);

		/* Gauss reduction of (step, 0), (delta, period) */

		b[0][0] = cs->step; b[0][1] = 0;
		b[1][0] = cs->delta; b[1][1] = cs->period;
		for (iter = 0; iter < 200; iter++) {
#define IP(x, y) ((double)(x)[0] * Q[0][0] * (double)(y)[0] + \
		(double)(x)[0] * Q[0][1] * (double)(y)[1] + \
		(double)(x)[1] * Q[1][0] * (double)(y)[0] + \
		(double)(x)[1] * Q[1][1] * (double)(y)[1])
			double mu;
			int64 imu;

			if (IP(b[0], b[0]) > IP(b[1], b[1])) {
				int64 t0 = b[0][0], t1 = b[0][1];
				b[0][0] = b[1][0]; b[0][1] = b[1][1];
				b[1][0] = t0; b[1][1] = t1;
			}
			mu = floor(IP(b[0], b[1]) / IP(b[0], b[0]) + 0.5);
			if (mu == 0 || fabs(mu) > 4e15)
				break;
			imu = (int64)mu;
			b[1][0] -= imu * b[0][0];
			b[1][1] -= imu * b[0][1];
			if (IP(b[1], b[1]) >= IP(b[0], b[0]))
				break;
#undef IP
		}
		memcpy(cs->basis, b, sizeof(b));
	}
	return 1;
}

static void
lat_coset_count(coset_t *cw, lat_table_t *tab, lat_coset_t *cs)
{
	/* exact count of the coset's points over the per-line
	   bounds */

	int64 k, kmin, kmax;
	int64 step = cs->step, base;
	uint32 hints[LAT_MAX_BRANCH] = {0};
	lat_span_t sp[LAT_MAX_BRANCH];
	double pts = 0;
	uint64 nonempty = 0;

	cs->counted = 1;
	cs->lines = 0;
	cs->nonempty = 0;
	cs->points = 0;
	if (tab->num_branches == 0)
		return;
	kmin = (int64)ceil((tab->ylo - (double)cs->o1) / cs->period);
	kmax = (int64)floor((tab->yhi - (double)cs->o1) / cs->period);
	if (kmax < kmin)
		return;

	base = lat_line_base(&cw->scratch, cs, kmin);
	for (k = kmin; k <= kmax; k++) {
		double y = (double)cs->o1 + (double)k * cs->period;
		uint32 i, n = lat_table_at(tab, y, hints, sp);
		int64 cnt = 0;

		for (i = 0; i < n; i++) {
			int64 lo = (int64)ceil(sp[i].lo);
			int64 hi = (int64)floor(sp[i].hi);
			int64 c;

			if (hi < lo)
				continue;
			c = lat_floordiv(hi - base, step) -
				(-lat_floordiv(-(lo - base), step)) + 1;
			if (c > 0)
				cnt += c;
		}
		pts += cnt;
		nonempty += (cnt > 0);

		base += cs->delta;
		if (base >= step)
			base -= step;
	}
	cs->lines = kmax - kmin + 1;
	cs->nonempty = nonempty;
	cs->points = pts;
}

static int
lat_cmp_coset_tail(const void *x, const void *y)
{
	const lat_coset_t *a = (const lat_coset_t *)x;
	const lat_coset_t *b = (const lat_coset_t *)y;
	return (a->tail > b->tail) - (a->tail < b->tail);
}

static void
lat_picks(lat_roots_t *R, lat_set_t *set, const uint8 *idx,
		lat_cand_t **picks)
{
	uint32 i;

	for (i = 0; i < LAT_NUM_OPT; i++) {
		if (set->choice[i] == LAT_NONE)
			picks[i] = NULL;
		else
			picks[i] = R->primes[i].opt[set->choice[i]].c +
					(idx ? idx[i] : 0);
	}
}

static uint32
lat_enum_cosets(lat_roots_t *R, lat_set_t *set, lat_coset_t *out,
		uint32 max_out)
{
	/* the cosets of a set in order of summed mean score, best
	   first (a best-first walk over the candidate indices) */

	uint32 i, j, n = 0;
	uint32 num_open = 0, num_seen = 0;
	uint32 max_open = max_out * LAT_NUM_OPT + 1;
	lat_coset_t *open = (lat_coset_t *)xmalloc(max_open *
						sizeof(lat_coset_t));
	uint8 (*seen)[LAT_NUM_OPT] = (uint8 (*)[LAT_NUM_OPT])xmalloc(
					max_open * LAT_NUM_OPT);

	memset(open, 0, sizeof(lat_coset_t));
	for (i = 0; i < LAT_NUM_OPT; i++) {
		if (set->choice[i] != LAT_NONE)
			open[0].key += R->primes[i].opt[set->choice[i]].c[0].mean;
	}
	memcpy(seen[num_seen++], open[0].idx, LAT_NUM_OPT);
	num_open = 1;

	while (num_open > 0 && n < max_out) {
		uint32 best = 0;
		lat_coset_t cur;

		for (i = 1; i < num_open; i++) {
			if (open[i].key < open[best].key)
				best = i;
		}
		cur = open[best];
		open[best] = open[--num_open];
		out[n++] = cur;

		for (i = 0; i < LAT_NUM_OPT; i++) {
			lat_option_t *o;
			lat_coset_t nx;
			uint32 dup = 0;

			if (set->choice[i] == LAT_NONE)
				continue;
			o = R->primes[i].opt + set->choice[i];
			if ((uint32)cur.idx[i] + 1 >= o->num)
				continue;
			nx = cur;
			nx.idx[i]++;
			nx.key += o->c[nx.idx[i]].mean - o->c[cur.idx[i]].mean;
			for (j = 0; j < num_seen && !dup; j++) {
				if (memcmp(seen[j], nx.idx, LAT_NUM_OPT) == 0)
					dup = 1;
			}
			if (dup || num_seen == max_open || num_open == max_open)
				continue;
			memcpy(seen[num_seen++], nx.idx, LAT_NUM_OPT);
			open[num_open++] = nx;
		}
	}
	free(open);
	free(seen);
	return n;
}

/*-------------------------------------------------------------------------*/
/* one cap: the bounds table, the condition sets and the cosets */

typedef struct {
	lat_table_t tab;
	double want;
	uint32 num_sets;
	lat_set_t sets[LAT_TOP_SETS];
	uint32 chosen;
	uint32 num_cosets;
	lat_coset_t *cosets;
	double seconds;
} lat_cap_t;

static uint32
lat_choose_sets(lat_roots_t *R, lat_cap_t *C, double area, double extent,
		double target)
{
	/* the condition sets for a region of this area and c1
	   extent, the chosen one (C->chosen) with the best
	   predicted score; returns the number of sets */

	uint32 i;
	lat_setlist_t list;
	lat_dp_t D;
	lat_cand_t *picks[LAT_NUM_OPT];
	double best_tail = 1e300;

	C->want = MAX(0.0, log2(area / target));
	memset(&list, 0, sizeof(list));
	lat_dp_init(&D, R, C->want, extent / LAT_MIN_LINES, &list);
	lat_subsets(&D, 0, 1.0, 0.0);
	lat_dp_free(&D);
	if (list.num == 0) {
		free(list.sets);
		return 0;
	}

	/* the best sets by mean gain (all distinct, since each set
	   of two-root primes has its own DP and each bin one path),
	   reranked by the predicted best of their points */

	qsort(list.sets, list.num, sizeof(lat_set_t), lat_cmp_set_gain);
	C->num_sets = MIN(list.num, LAT_TOP_SETS);
	for (i = 0; i < C->num_sets; i++) {
		lat_set_t *s = C->sets + i;
		double N;

		*s = list.sets[i];
		N = MAX(2.0, area / pow(2.0, s->bits));
		lat_picks(R, s, NULL, picks);
		s->tail = lat_tail(R, picks, MIN(N, target), &s->mean);
		if (s->tail < best_tail) {
			best_tail = s->tail;
			C->chosen = i;
		}
	}
	free(list.sets);
	return C->num_sets;
}

static void
lat_run_cap(coset_t *cw, lat_size_t *z, lat_roots_t *R, lat_cap_t *C,
		double cap, double target, uint32 max_cosets,
		lat_ellreg_t *ell, double c2)
{
	/* with ell, the region is that union of ellipsoids on the
	   plane c2 (degree 6), else the bound table of z */

	uint32 i, j, n;
	lat_table_t *tab = &C->tab;
	lat_cand_t *picks[LAT_NUM_OPT];
	lat_coset_t *all;
	double t0;

	memset(C, 0, sizeof(lat_cap_t));
	if (ell != NULL) {
		lat_table_from_ell(tab, ell, c2, cap);
	}
	else {
		lat_table_build(z, tab, cap, LAT_SAMPLES);
		lat_table_area(tab);
	}
	t0 = get_cpu_time();
	if (tab->num_branches == 0 || !(tab->area > 0))
		return;

	if (lat_choose_sets(R, C, tab->area, tab->yhi - tab->ylo,
			target) == 0)
		return;

	/* the chosen set's cosets, ranked by the predicted best
	   at the estimated number of points, then counted exactly
	   and ranked again */

	all = (lat_coset_t *)xmalloc(LAT_MAX_COMBOS * sizeof(lat_coset_t));
	n = lat_enum_cosets(R, C->sets + C->chosen, all, LAT_MAX_COMBOS);
	for (i = j = 0; i < n; i++) {
		lat_coset_t *cs = all + i;

		if (!lat_coset_build(cw, R, C->sets + C->chosen, cs, z->Q))
			continue;
		cs->est_points = tab->area / pow(2.0, cs->bits);
		lat_picks(R, C->sets + C->chosen, cs->idx, picks);
		cs->tail = lat_tail(R, picks,
				MAX(2.0, MIN(cs->est_points, target)),
				&cs->mean);
		all[j++] = *cs;
	}
	n = j;
	qsort(all, n, sizeof(lat_coset_t), lat_cmp_coset_tail);
	n = MIN(n, 2 * max_cosets);
	for (i = 0; i < n; i++) {
		lat_coset_t *cs = all + i;

		lat_coset_count(cw, tab, cs);
		lat_picks(R, C->sets + C->chosen, cs->idx, picks);
		cs->tail = lat_tail(R, picks,
				MAX(2.0, MIN(cs->points, target)), &cs->mean);
	}
	qsort(all, n, sizeof(lat_coset_t), lat_cmp_coset_tail);
	C->num_cosets = MIN(n, max_cosets);
	C->cosets = all;
	C->seconds = get_cpu_time() - t0;
}

#ifdef ROOT_LATTICE_DEBUG
/*-------------------------------------------------------------------------*/
static void
lat_write_set(lat_str_t *s, lat_roots_t *R, lat_set_t *set)
{
	uint32 i;
	uint32 first = 1;

	lat_printf(s, "{\"bits\":");
	lat_num(s, set->bits);
	lat_printf(s, ",\"c1_period\":%.0f,\"mean_gain\":", set->period);
	lat_num(s, set->gain);
	lat_printf(s, ",\"pred_best\":");
	lat_num(s, set->tail);
	lat_printf(s, ",\"pred_mean\":");
	lat_num(s, set->mean);
	lat_printf(s, ",\"opts\":\"");
	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_prime_t *P = R->primes + i;
		uint32 c = set->choice[i];

		if (c == LAT_NONE)
			continue;
		if (c == P->k)
			lat_printf(s, "%s%u:2r", first ? "" : " ", P->p);
		else
			lat_printf(s, "%s%u:1r%u", first ? "" : " ", P->p, c + 1);
		first = 0;
	}
	lat_printf(s, "\"}");
}

static void
lat_write_coset(coset_t *cw, lat_str_t *s, lat_roots_t *R,
		lat_set_t *set, lat_coset_t *cs, uint32 rank)
{
	uint32 i, first = 1;
	mpz_ptr L = cw->scratch.x;

	int64_2gmp(cs->step, L);
	int64_2gmp(cs->period, cw->scratch.tmp);
	mpz_mul(L, L, cw->scratch.tmp);

	lat_printf(s, "{\"rank\":%u,\"L\":", rank);
	lat_mpz(s, L);
	lat_printf(s, ",\"bits\":");
	lat_num(s, cs->bits);
	lat_printf(s, ",\"conds\":[");
	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_cand_t *c;
		uint32 j;

		if (set->choice[i] == LAT_NONE)
			continue;
		c = R->primes[i].opt[set->choice[i]].c + cs->idx[i];
		for (j = 0; j < c->num_conds; j++) {
			lat_printf(s, "%s[%u,%u]", first ? "" : ",",
					c->q, c->r[j]);
			first = 0;
		}
	}
	lat_printf(s, "],\"classes\":[");
	first = 1;
	for (i = 0; i < LAT_NUM_OPT; i++) {
		lat_cand_t *c;

		if (set->choice[i] == LAT_NONE)
			continue;
		c = R->primes[i].opt[set->choice[i]].c + cs->idx[i];
		if (c->num_conds != 2)
			continue;
		lat_printf(s, "%s[%u,%u,%u,%u]", first ? "" : ",",
				c->q, c->a, c->b, c->nroots);
		first = 0;
	}
	lat_printf(s, "],\"offset\":[%lld,%lld],\"basis\":[[%lld,%lld],"
			"[%lld,%lld]],\"c1_period\":%lld,\"c0_step\":%lld,"
			"\"c0_delta\":%lld",
			(long long)cs->o0, (long long)cs->o1,
			(long long)cs->basis[0][0], (long long)cs->basis[0][1],
			(long long)cs->basis[1][0], (long long)cs->basis[1][1],
			(long long)cs->period, (long long)cs->step,
			(long long)cs->delta);
	lat_printf(s, ",\"lines\":%llu,\"nonempty\":%llu,\"points\":",
			(unsigned long long)cs->lines,
			(unsigned long long)cs->nonempty);
	lat_num(s, cs->points);
	lat_printf(s, ",\"pred_mean\":");
	lat_num(s, cs->mean);
	lat_printf(s, ",\"pred_best\":");
	lat_num(s, cs->tail);
	lat_printf(s, "}");
}

static void
lat_write_cap(coset_t *cw, lat_str_t *s, lat_roots_t *R, lat_cap_t *C)
{
	uint32 i, j;
	lat_table_t *tab = &C->tab;

	lat_printf(s, "{\"cap\":");
	lat_num(s, tab->cap);
	lat_printf(s, ",\"c1min\":");
	lat_num(s, tab->c1min);
	lat_printf(s, ",\"c1max\":");
	lat_num(s, tab->c1max);
	lat_printf(s, ",\"ylo\":");
	lat_num(s, tab->ylo);
	lat_printf(s, ",\"yhi\":");
	lat_num(s, tab->yhi);
	lat_printf(s, ",\"area\":");
	lat_num(s, tab->area);
	lat_printf(s, ",\"branch_overflow\":%u,\"branches\":[",
			tab->overflow);
	for (i = 0; i < tab->num_branches; i++) {
		lat_branch_t *b = tab->br + i;
		static const char *names[5] = {"c1", "lo", "hi",
						"skew", "xlate"};
		uint32 f;

		lat_printf(s, "%s{\"end_lo\":", i ? "," : "");
		lat_num(s, b->end_lo);
		lat_printf(s, ",\"end_hi\":");
		lat_num(s, b->end_hi);
		for (f = 0; f < 5; f++) {
			lat_printf(s, ",\"%s\":[", names[f]);
			for (j = 0; j < b->n; j++) {
				lat_sample_t *r = b->s + j;
				double v = 0;

				switch (f) {
				case 0: v = r->c1; break;
				case 1: v = r->lo; break;
				case 2: v = r->hi; break;
				case 3: v = exp(r->st[0]); break;
				case 4: v = r->st[1] * exp(r->st[0]); break;
				}
				if (j)
					lat_printf(s, ",");
				lat_num(s, v);
			}
			lat_printf(s, "]");
		}
		lat_printf(s, "}");
	}
	lat_printf(s, "],\"table_seconds\":%.3f,\"target_bits\":",
			tab->seconds);
	lat_num(s, C->want);
	lat_printf(s, ",\"sets\":[");
	for (i = 0; i < C->num_sets; i++) {
		if (i)
			lat_printf(s, ",");
		lat_write_set(s, R, C->sets + i);
	}
	lat_printf(s, "],\"chosen\":%u,\"cosets\":[", C->chosen);
	for (i = 0; i < C->num_cosets; i++) {
		if (i)
			lat_printf(s, ",");
		lat_write_coset(cw, s, R, C->sets + C->chosen,
				C->cosets + i, i);
	}
	lat_printf(s, "],\"coset_seconds\":%.3f}", C->seconds);
}

/*-------------------------------------------------------------------------*/
void
lattice_corpus_run(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm,
			double alpha_proj)
{
	uint32 i;
	msieve_obj *obj = data->obj;
	lat_size_t z;
	lat_roots_t R;
	lat_cap_t *caps;
	lat_str_t s;
	double target = pow(2.0, data->lattice_log2_points);
	double t0 = get_cpu_time();

	if (data->degree != LAT_D) {
		logprintf(obj, "lattice corpus: degree %u not supported\n",
				data->degree);
		return;
	}

	lat_size_init(&z, c->gmp_a, c->gmp_lina, initial_norm, LAT_D);
	lat_find_opt(&z);
	lat_roots_init(&R, c->gmp_a, c->gmp_lina, LAT_D);

	caps = (lat_cap_t *)xmalloc(data->num_lattice_caps *
					sizeof(lat_cap_t));
	for (i = 0; i < data->num_lattice_caps; i++) {
		lat_run_cap(&rs->coset, &z, &R, caps + i,
				data->lattice_caps[i], target,
				data->lattice_cosets, NULL, 0);
	}

	memset(&s, 0, sizeof(s));
	s.alloc = 65536;
	s.buf = (char *)xmalloc(s.alloc);
	s.buf[0] = 0;

	lat_printf(&s, "{\"poly\":[");
	for (i = 0; i < LAT_N; i++) {
		if (i)
			lat_printf(&s, ",");
		lat_mpz(&s, c->gmp_a[i]);
	}
	lat_printf(&s, "],\"g\":[");
	lat_mpz(&s, c->gmp_lina[0]);
	lat_printf(&s, ",");
	lat_mpz(&s, c->gmp_lina[1]);
	lat_printf(&s, "],\"norm\":");
	lat_num(&s, initial_norm);
	lat_printf(&s, ",\"alpha_proj\":");
	lat_num(&s, alpha_proj);
	lat_printf(&s, ",\"opt\":{\"c0\":");
	lat_num(&s, z.c_opt[0]);
	lat_printf(&s, ",\"c1\":");
	lat_num(&s, z.c_opt[1]);
	lat_printf(&s, ",\"skew\":");
	lat_num(&s, exp(z.u_opt));
	lat_printf(&s, ",\"xlate\":");
	lat_num(&s, z.tau_opt * exp(z.u_opt));
	lat_printf(&s, ",\"size\":");
	lat_num(&s, sqrt(z.F_opt / z.F0));
	lat_printf(&s, ",\"Q\":[[");
	lat_num(&s, z.Q[0][0]);
	lat_printf(&s, ",");
	lat_num(&s, z.Q[0][1]);
	lat_printf(&s, "],[");
	lat_num(&s, z.Q[1][0]);
	lat_printf(&s, ",");
	lat_num(&s, z.Q[1][1]);
	lat_printf(&s, "]]},\"log2_target\":");
	lat_num(&s, data->lattice_log2_points);
	lat_printf(&s, ",\"caps\":[");
	for (i = 0; i < data->num_lattice_caps; i++) {
		lat_cap_t *C = caps + i;

		if (i)
			lat_printf(&s, ",");
		lat_write_cap(&rs->coset, &s, &R, C);

		logprintf(obj, "lattice corpus: cap %g: c1 [%.4g, %.4g], "
			"%u branches, area 2^%.1f, target %.1f bits; "
			"%u cosets of %.1f bits, best %.3f, %.3g points "
			"(%.1fs + %.1fs)\n",
			C->tab.cap, C->tab.ylo, C->tab.yhi,
			C->tab.num_branches,
			log2(MAX(C->tab.area, 1.0)), C->want,
			C->num_cosets,
			C->num_cosets ? C->cosets[0].bits : 0.0,
			C->num_cosets ? C->cosets[0].tail : 0.0,
			C->num_cosets ? C->cosets[0].points : 0.0,
			C->tab.seconds, C->seconds);
	}
	lat_printf(&s, "],\"seconds\":%.3f}", get_cpu_time() - t0);

	data->lattice_callback(data->callback_data, s.buf);

	for (i = 0; i < data->num_lattice_caps; i++) {
		lat_table_free(&caps[i].tab);
		free(caps[i].cosets);
	}
	free(caps);
	free(s.buf);
	lat_roots_free(&R);
}
#endif /* ROOT_LATTICE_DEBUG */

/*-------------------------------------------------------------------------*/
/* The lattice sieve (lattice_sieve mode): for each cap, the first
   lattice_mix[i] cosets of the cap's corpus are sieved over the
   cap's region, and the best points of all of them go to the root
   heap. The caps inside lattice_ring are sieved whole; for the
   others only the lines of highest potential holding
   lattice_line_frac of each coset's points are (lat_sieve_coset).
   The caller, root_sieve_run, then adds the line sieve's
   rotations beyond lattice_ring times the input's size and
   finishes the heap as the line sieve does.

   A coset's lines are c1 = o1 + k*P, sieved from the largest c1
   down; on a line the points are c0 = base_k + j*S over the line's
   intervals, base_k = (o0 + k*delta) mod S. Each prime p < 100
   contributes, for each root x mod p^e of the unrotated polynomial
   (p^e < 1000, the root sieve's init_sieve), its contribution on
   the progression of j with c0 = start(x) - c1*x mod step(x).
   In terms of j that is a progression mod step/gcd(S, step), empty
   unless the offset is divisible by the gcd, so each prime's
   progressions sum to one pattern in j of period M (a power of p).

   Primes whose pattern is constant on the coset (period 1) need no
   pass and enter each line's score as a constant (line_bias), and
   the others are merged into passes of one summed pattern whose
   period, the product of theirs, is at most LAT_MERGE_LIMIT:
   largest period first, with the smallest that fit (the 14 primes
   from 37 to 97 pair up at 10000). The passes are sieved by the
   pass sieve shared with the line sieve (stage2.h and
   root_sieve_line.c): for each interval of a line the wheels
   start at the interval's first point, and the interval is
   sieved in blocks of byte sums, the 8-bit prefilter, with only
   the groups that may qualify getting exact scores.

   The LAT_LINE_K best points of each interval go on, ranked by an
   estimate of log(size) - sieve score with log(size) interpolated
   from LAT_SIZE_SAMPLES evenly spaced points of the interval (the
   size varies by up to the cap along a line, and the lines are
   long). The samples come from the bound table: the squared size
   is the valley floor at the interval's skew and translation, at
   the floor's c0, rising quadratically on each side to the bound
   at the interval's ends. A group of PASS_SCAN points is skipped
   when none of them can beat the interval's current K-th best.
   Those with sieve alpha below ROOT_SCORE_COARSE_MIN are ranked
   by the model's log(size) + alpha, the best LAT_HEAP_SIZE of them
   are kept, and those get their size from size_min on the way to
   the root heap, which keeps its best */

#define LAT_LINE_K 25
#define LAT_SIZE_SAMPLES 33
#ifndef LAT_HEAP_SIZE
#define LAT_HEAP_SIZE (2 * ROOT_HEAP_SIZE * ROOT_HEAP_WIDEN)
#endif

/* the largest period of a merged pattern (0 for none). Merging is
   lossless; on the corpus, sieving was fastest at 10000 */

#ifndef LAT_MERGE_LIMIT
#define LAT_MERGE_LIMIT 10000
#endif

typedef struct {
	uint32 pk;		/* the largest power sieved */
	uint32 M;		/* the pattern period on this coset */
	uint32 num_roots;
	uint32 *x, *step, *start;
	uint32 *start0;		/* start on the plane c2 = 0 */
	uint16 *contrib;
	uint32 *g, *per, *inv;	/* per coset */
	uint16 *pat;		/* M, from j = 0 of the line */
} lat_sp_t;

typedef struct {
	double score, log_size, alpha;
	int64 c0, c1, c2;
} lat_hit_t;

typedef struct {
	uint32 num, max;
	lat_hit_t *h;		/* max-heap on score */
} lat_heap_t;

typedef struct {
	lat_size_t *z;
	int64 c2;		/* the plane sieved (degree 6), else 0 */
	coset_t *coset;
	lat_sp_t sp[MAX_SIEVE_PRIME];
	uint32 num_primes;
	double line_bias;	/* score of the primes constant on the line */
	uint32 num_groups;	/* the coset's merged passes */
	uint32 gnum[MAX_SIEVE_PRIME];
	uint32 gmem[MAX_SIEVE_PRIME][PASS_MEMBERS_MAX];
	uint32 gprod[MAX_SIEVE_PRIME];
	pass_sieve_t *ps;	/* the line's passes: the root sieve's,
				   shared with the line sieve */
	uint32 num_const;
	uint32 cst[MAX_SIEVE_PRIME];
	double alpha0;
	double rank_size_weight;	/* rank by this * log(size) + alpha */
	double bound;		/* the cap's squared size bound */
	double line_frac;	/* fraction of each coset's points sieved,
				   on its lines of highest potential */
	lat_heap_t heap;
	double groups, passed;	/* prefilter groups tested, passed */
	double points, lines;
	double t_sieve, t_size;
} lat_sieve_t;


/*-------------------------------------------------------------------------*/
static uint32
lat_inv_mod(uint32 a, uint32 m)
{
	/* a^-1 mod m, for gcd(a, m) = 1 and m > 1 */

	int64 t0 = 0, t1 = 1;
	int64 r0 = m, r1 = a % m;

	while (r1 != 0) {
		int64 q = r0 / r1, tmp;

		tmp = r0 - q * r1; r0 = r1; r1 = tmp;
		tmp = t0 - q * t1; t0 = t1; t1 = tmp;
	}
	if (t0 < 0)
		t0 += m;
	return (uint32)t0;
}

static uint32
lat_gcd(uint32 a, uint32 b)
{
	while (b) {
		uint32 t = a % b;
		a = b;
		b = t;
	}
	return a;
}

static void
lat_heap_push(lat_heap_t *H, lat_hit_t *e)
{
	lat_hit_t *h = H->h;
	uint32 i, c;

	if (H->num == H->max && e->score >= h[0].score)
		return;

	/* overlapping cosets of different caps find the same
	   points; keep one copy (the sieve scores are the same,
	   the sizes nearly so) */

	for (i = 0; i < H->num; i++) {
		if (h[i].c0 == e->c0 && h[i].c1 == e->c1 &&
				h[i].c2 == e->c2)
			return;
	}

	if (H->num < H->max) {
		i = H->num++;
		while (i > 0 && h[(i - 1) / 2].score < e->score) {
			h[i] = h[(i - 1) / 2];
			i = (i - 1) / 2;
		}
		h[i] = *e;
		return;
	}

	i = 0;
	while ((c = 2 * i + 1) < H->num) {
		if (c + 1 < H->num && h[c + 1].score > h[c].score)
			c++;
		if (h[c].score <= e->score)
			break;
		h[i] = h[c];
		i = c;
	}
	h[i] = *e;
}

static int
lat_cmp_hit_score(const void *x, const void *y)
{
	const lat_hit_t *a = (const lat_hit_t *)x;
	const lat_hit_t *b = (const lat_hit_t *)y;

	return (a->score > b->score) - (a->score < b->score);
}

/*-------------------------------------------------------------------------*/
static void
lat_sieve_init(lat_sieve_t *L, root_sieve_t *rs, lat_size_t *z,
		msieve_obj *obj)
{
	/* the roots of the unrotated polynomial from the root
	   sieve's init_sieve, flattened per prime */

	uint32 i, j, k, n;

	memset(L, 0, sizeof(lat_sieve_t));
	L->z = z;
	L->coset = &rs->coset;
	L->num_primes = MIN(rs->num_primes, MAX_SIEVE_PRIME);
	L->alpha0 = rs->random_root_score - rs->sieve_bias;
	L->rank_size_weight = rs->data->rank_size_weight;

	for (i = 0; i < L->num_primes; i++) {
		sieve_prime_t *P = rs->primes + i;
		lat_sp_t *sp = L->sp + i;

		for (j = n = 0; j < P->num_powers; j++)
			n += P->powers[j].num_roots;
		sp->pk = P->powers[P->num_powers - 1].power;
		sp->num_roots = n;
		sp->x = (uint32 *)xmalloc(MAX(n, 1) * 7 * sizeof(uint32));
		sp->step = sp->x + n;
		sp->start = sp->step + n;
		sp->start0 = sp->start + n;
		sp->g = sp->start0 + n;
		sp->per = sp->g + n;
		sp->inv = sp->per + n;
		sp->contrib = (uint16 *)xmalloc(MAX(n, 1) * sizeof(uint16));
		sp->pat = (uint16 *)xmalloc(sp->pk * sizeof(uint16));

		for (j = n = 0; j < P->num_powers; j++) {
			sieve_power_t *pw = P->powers + j;

			for (k = 0; k < pw->num_roots; k++, n++) {
				sp->x[n] = pw->roots[k].resclass;
				sp->step[n] = pw->roots[k].step;
				sp->start[n] = pw->roots[k].start;
				sp->start0[n] = pw->roots[k].start;
				sp->contrib[n] = pw->sieve_contrib;
			}
		}
	}

	L->heap.max = LAT_HEAP_SIZE;
	L->heap.h = (lat_hit_t *)xmalloc(LAT_HEAP_SIZE * sizeof(lat_hit_t));
	pass_sieve_init(&rs->pass_sieve, obj);
	L->ps = &rs->pass_sieve;
}

static void
lat_sieve_free(lat_sieve_t *L)
{
	uint32 i;

	for (i = 0; i < L->num_primes; i++) {
		free(L->sp[i].x);
		free(L->sp[i].contrib);
		free(L->sp[i].pat);
	}
	free(L->heap.h);
}

static void
lat_sieve_plane(lat_sieve_t *L, lat_size_t *z, int64 c2)
{
	/* sieve the plane c2 of the degree 6 rotations, whose
	   size is z: a root r's class c0 = start - r*(c1 + r*c2)
	   is the plane's c0 = start' - r*c1 with start' = start -
	   r^2*c2 */

	uint32 i, k;

	L->z = z;
	L->c2 = c2;
	for (i = 0; i < L->num_primes; i++) {
		lat_sp_t *sp = L->sp + i;

		for (k = 0; k < sp->num_roots; k++) {
			uint32 step = sp->step[k];
			uint32 x = sp->x[k] % step;
			uint32 zm = (uint32)(((c2 % (int64)step) + step) %
						step);
			uint32 sh = (uint32)((uint64)x * x % step * zm % step);

			sp->start[k] = (sp->start0[k] % step + step - sh) %
						step;
		}
	}
}

static void
lat_sieve_coset_init(lat_sieve_t *L, int64 S)
{
	/* the parts of each root's progression in j that depend
	   only on the coset's c0 step */

	uint32 i, k;

	for (i = 0; i < L->num_primes; i++) {
		lat_sp_t *sp = L->sp + i;
		uint32 sm = (uint32)(S % sp->pk);
		uint32 M = 1;

		for (k = 0; k < sp->num_roots; k++) {
			uint32 step = sp->step[k];
			uint32 g = lat_gcd(step, sm);
			uint32 per;

			if (g == 0)
				g = step;
			per = step / g;
			sp->g[k] = g;
			sp->per[k] = per;
			sp->inv[k] = (per > 1) ? lat_inv_mod(
					(uint32)((S / g) % per), per) : 0;
			M = MAX(M, per);
		}
		sp->M = M;
	}

	/* the passes: the primes with a constant pattern need none,
	   and the others are grouped by group_sieve_passes (largest
	   period first, each with the smallest periods that keep
	   the product within LAT_MERGE_LIMIT) */

	{
		uint32 idx[MAX_SIEVE_PRIME], per[MAX_SIEVE_PRIME];
		uint32 mem[MAX_SIEVE_PRIME], num[MAX_SIEVE_PRIME];
		uint32 prod[MAX_SIEVE_PRIME];
		uint32 n = 0, g, m, k = 0;

		L->num_const = 0;
		for (i = 0; i < L->num_primes; i++) {
			if (L->sp[i].M == 1) {
				L->cst[L->num_const++] = i;
			} else {
				idx[n] = i;
				per[n++] = L->sp[i].M;
			}
		}

		L->num_groups = group_sieve_passes(per, n, LAT_MERGE_LIMIT,
					PASS_MEMBERS_MAX, mem, num, prod);
		for (g = 0; g < L->num_groups; g++) {
			L->gnum[g] = num[g];
			L->gprod[g] = prod[g];
			for (m = 0; m < num[g]; m++)
				L->gmem[g][m] = idx[mem[k++]];
		}
	}
}

static void
lat_sieve_line_init(lat_sieve_t *L, int64 c1, int64 base)
{
	/* each prime's pattern in j on the line c1 whose j = 0
	   point is c0 = base */

	uint32 i, k;

	L->line_bias = 0;
	for (i = 0; i < L->num_primes; i++) {
		lat_sp_t *sp = L->sp + i;
		uint32 pk = sp->pk, M = sp->M;
		uint32 c1m = (uint32)(((c1 % (int64)pk) + pk) % pk);
		uint32 bm = (uint32)(base % (int64)pk);
		uint16 *pat = sp->pat;

		memset(pat, 0, M * sizeof(uint16));
		for (k = 0; k < sp->num_roots; k++) {
			uint32 step = sp->step[k];
			uint32 g = sp->g[k];
			uint32 per = sp->per[k];
			uint32 cls = (sp->start[k] + step -
					(c1m % step) * sp->x[k] % step) % step;
			uint32 d = (cls + step - bm % step) % step;
			uint32 t;
			uint16 w = sp->contrib[k];

			if (d % g)
				continue;
			t = (per > 1) ? (uint32)((uint64)(d / g) *
					sp->inv[k] % per) : 0;
			for (; t < M; t += per)
				pat[t] += w;
		}
	}

	/* the constant patterns, and the merged ones */

	for (i = 0; i < L->num_const; i++)
		L->line_bias += L->sp[L->cst[i]].pat[0];

	L->ps->num_passes = 0;
	for (i = 0; i < L->num_groups; i++) {
		const uint16 *pats[PASS_MEMBERS_MAX];
		uint32 pers[PASS_MEMBERS_MAX];

		if (L->gnum[i] == 1) {
			lat_sp_t *sp = L->sp + L->gmem[i][0];

			pass_sieve_add(L->ps, sp->pat, sp->M);
			continue;
		}
		for (k = 0; k < L->gnum[i]; k++) {
			pats[k] = L->sp[L->gmem[i][k]].pat;
			pers[k] = L->sp[L->gmem[i][k]].M;
		}
		pass_sieve_add_sum(L->ps, pats, pers, L->gnum[i],
				L->gprod[i]);
	}
}

/*-------------------------------------------------------------------------*/
static uint32
lat_table_spans(lat_table_t *tab, double y, uint32 *hints,
		lat_sspan_t *out)
{
	/* lat_table_at with each interval's (log skew, translation /
	   skew) start for size minimization: that of its branch's
	   nearest sample, the first branch's for merged intervals */

	uint32 k, n = 0, m;

	if (tab->ell)
		return lat_ell_spans(tab, y, out);

	for (k = 0; k < tab->num_branches; k++) {
		lat_branch_t *b = tab->br + k;
		uint32 j, s;

		if (!lat_branch_at(b, y, hints + k, &out[n].lo, &out[n].hi))
			continue;

		/* segment j of x[] lies between samples j-1 and j */
		j = hints[k];
		if (j == 0)
			s = 0;
		else if (j >= b->n)
			s = b->n - 1;
		else if (fabs(b->s[j].c1 - y) < fabs(b->s[j - 1].c1 - y))
			s = j;
		else
			s = j - 1;
		out[n].st[0] = b->s[s].st[0];
		out[n].st[1] = b->s[s].st[1];
		n++;
	}
	for (k = 1; k < n; k++) {
		lat_sspan_t t = out[k];
		uint32 i = k;

		while (i > 0 && out[i - 1].lo > t.lo) {
			out[i] = out[i - 1];
			i--;
		}
		out[i] = t;
	}
	for (k = m = 0; k < n; k++) {
		if (m > 0 && out[k].lo <= out[m - 1].hi)
			out[m - 1].hi = MAX(out[m - 1].hi, out[k].hi);
		else
			out[m++] = out[k];
	}
	return m;
}

/*-------------------------------------------------------------------------*/
typedef struct {
	uint32 kk, num, worst;
	double est[LAT_LINE_K];
	int64 j[LAT_LINE_K];
	uint16 sc[LAT_LINE_K];
} lat_top_t;

static void
lat_top_add(lat_top_t *T, double est, int64 j, uint16 sc)
{
	uint32 i, w;

	if (T->num < T->kk) {
		T->est[T->num] = est;
		T->j[T->num] = j;
		T->sc[T->num] = sc;
		if (T->num == 0 || est > T->est[T->worst])
			T->worst = T->num;
		T->num++;
		return;
	}
	if (est >= T->est[T->worst])
		return;
	T->est[T->worst] = est;
	T->j[T->worst] = j;
	T->sc[T->worst] = sc;
	for (w = 0, i = 1; i < T->kk; i++) {
		if (T->est[i] > T->est[w])
			w = i;
	}
	T->worst = w;
}

typedef struct {
	double c0f, F_lo, B, h_lo, h_hi;
} lat_model_t;

static void
lat_model_init(lat_model_t *m, lat_size_t *z, double c1,
		const lat_sspan_t *span, double bound)
{
	/* the size model of an interval from the bound table: the
	   squared size is the valley floor at the interval's skew
	   and translation, at the floor's c0, and rises
	   quadratically on each side to the bound at the
	   interval's ends */

	m->B = bound;
	m->F_lo = lat_floor_point(z, c1, span->st[0], span->st[1],
				&m->c0f, NULL);
	m->F_lo = MIN(m->F_lo, bound);
	m->c0f = MAX(span->lo, MIN(span->hi, m->c0f));
	m->h_lo = m->c0f - span->lo;
	m->h_hi = span->hi - m->c0f;
}

static double
lat_model_log_size(lat_model_t *m, double c0)
{
	double u;

	if (c0 < m->c0f)
		u = (m->h_lo > 0) ? (m->c0f - c0) / m->h_lo : 0;
	else
		u = (m->h_hi > 0) ? (c0 - m->c0f) / m->h_hi : 0;
	return 0.5 * log(MAX(m->F_lo + (m->B - m->F_lo) * u * u,
				1e-300));
}

static void
lat_sieve_segment(lat_sieve_t *L, int64 c1, int64 base, int64 S,
		int64 jlo, int64 n, const lat_sspan_t *span)
{
	uint32 i, t, w;
	int64 off;
	uint32 ns = 0, seg = 0;
	double sj[LAT_SIZE_SAMPLES], sz[LAT_SIZE_SAMPLES];
	lat_model_t mod;
	lat_top_t T;
	pass_sieve_t *ps = L->ps;
	double ts = get_cpu_time();

	T.kk = (uint32)MIN((int64)LAT_LINE_K, n);
	T.num = T.worst = 0;

	/* sizes at evenly spaced points (the ends included) */

	lat_model_init(&mod, L->z, (double)c1, span, L->bound);
	if (LAT_SIZE_SAMPLES > 1 && n > LAT_SIZE_SAMPLES) {
		for (i = 0; i < LAT_SIZE_SAMPLES; i++) {
			double jj = floor((double)(n - 1) * i /
					(LAT_SIZE_SAMPLES - 1) + 0.5);

			if (ns > 0 && jj <= sj[ns - 1])
				continue;
			sj[ns] = jj;
			sz[ns] = L->rank_size_weight *
				lat_model_log_size(&mod, (double)(base +
						(jlo + (int64)jj) * S));
			ns++;
		}
	}
	L->t_size += get_cpu_time() - ts;
	ts = get_cpu_time();

	pass_sieve_start(ps, jlo);

	for (off = 0; off < n; off += ps->block_size) {
		uint32 len = (uint32)MIN((int64)ps->block_size, n - off);
		uint32 groups = (len + PASS_SCAN - 1) / PASS_SCAN;
		double lz_min = 0;

		pass_sieve_block(ps, len);

		/* the smallest interpolated log(size) in the block,
		   to skip words with no score that could qualify */

		if (ns) {
			double a = (double)off, b = (double)(off + len - 1);
			uint32 s2 = seg;

			while (s2 + 2 < ns && sj[s2 + 1] < a)
				s2++;
			lz_min = sz[s2] + (a - sj[s2]) * (sz[s2 + 1] -
					sz[s2]) / (sj[s2 + 1] - sj[s2]);
			for (; s2 + 1 < ns && sj[s2 + 1] <= b; s2++)
				lz_min = MIN(lz_min, sz[s2 + 1]);
			if (s2 + 1 < ns) {
				lz_min = MIN(lz_min, sz[s2] + (b - sj[s2]) *
					(sz[s2 + 1] - sz[s2]) /
					(sj[s2 + 1] - sj[s2]));
			}
		}

		double tw = 1e300;	/* the K-th best qmin was set for */
		uint32 qmin = 256;	/* 256: no point can qualify */

		for (w = 0; w < groups; w++) {
			uint32 tmax = MIN(PASS_SCAN, len - w * PASS_SCAN);
			uint16 e[PASS_SCAN];

			if (T.num == T.kk) {

				/* the threshold changes only with the
				   K-th best: a point qualifies with an
				   exact score above thr */

				if (T.est[T.worst] != tw) {
					double thr = (lz_min - T.est[T.worst]) *
							LOG_SCALE_FACTOR;

					tw = T.est[T.worst];
					if (thr >= 32767)
						qmin = 256;
					else
						qmin = pass_sieve_qmin(ps,
							(thr < -1) ? 0 : 
							(int64)floor(thr) + 1);
				}
				if (qmin == 256)
					continue;
				L->groups++;
				if (qmin > 0 && !pass_group_any(ps->block +
						w * PASS_SCAN, qmin))
					continue;
				L->passed++;
			}
			pass_sieve_exact(ps, w * PASS_SCAN, tmax, e);

			for (t = 0; t < tmax; t++) {
				double jj = (double)(off + w * PASS_SCAN + t);
				double est = 0;

				if (ns) {
					while (seg + 2 < ns && sj[seg + 1] < jj)
						seg++;
					est = sz[seg] + (jj - sj[seg]) *
						(sz[seg + 1] - sz[seg]) /
						(sj[seg + 1] - sj[seg]);
				}
				est -= (double)e[t] / LOG_SCALE_FACTOR;
				lat_top_add(&T, est, off + w * PASS_SCAN + t,
						e[t]);
			}
		}
	}
	L->points += (double)n;
	L->t_sieve += get_cpu_time() - ts;
	ts = get_cpu_time();

	for (i = 0; i < T.num; i++) {
		lat_hit_t h;

		h.alpha = L->alpha0 - ((double)T.sc[i] + L->line_bias) /
						LOG_SCALE_FACTOR;
		if (h.alpha > ROOT_SCORE_COARSE_MIN)
			continue;
		h.c2 = L->c2;
		h.c1 = c1;
		h.c0 = base + (jlo + T.j[i]) * S;
		h.log_size = lat_model_log_size(&mod, (double)h.c0);
		h.score = L->rank_size_weight * h.log_size + h.alpha;
		lat_heap_push(&L->heap, &h);
	}
	L->t_size += get_cpu_time() - ts;
}

typedef struct {
	int64 k, base;
	double potential, points;
	uint32 keep;
} lat_lrec_t;

static int
lat_cmp_lrec(const void *x, const void *y)
{
	const lat_lrec_t *a = (const lat_lrec_t *)x;
	const lat_lrec_t *b = (const lat_lrec_t *)y;

	return (a->potential < b->potential) - (a->potential > b->potential);
}

static uint32
lat_line_spans(lat_table_t *tab, int64 c1, int64 base, int64 S,
		uint32 *hints, lat_sspan_t *sp, int64 *jl, int64 *jh)
{
	/* the line's intervals as ranges of j */

	uint32 i, n = lat_table_spans(tab, (double)c1, hints, sp);
	uint32 m = 0;

	for (i = 0; i < n; i++) {
		int64 lo = (int64)ceil(sp[i].lo);
		int64 hi = (int64)floor(sp[i].hi);

		if (hi < lo)
			continue;
		jl[m] = -lat_floordiv(-(lo - base), S);
		jh[m] = lat_floordiv(hi - base, S);
		if (jh[m] < jl[m])
			continue;
		sp[m] = sp[i];
		m++;
	}
	return m;
}

static double
lat_line_potential(lat_sieve_t *L)
{
	/* the best score any point of the line can reach (after
	   lat_sieve_line_init): each pass's best plus the constant
	   primes */

	uint32 i, t;
	double pot = L->line_bias;

	for (i = 0; i < L->ps->num_passes; i++) {
		sieve_pass_t *sp = L->ps->pass + i;
		uint16 mx = 0;

		for (t = 0; t < sp->M; t++)
			mx = MAX(mx, sp->pat[t]);
		pot += mx;
	}
	return pot;
}

static void
lat_sieve_coset(lat_sieve_t *L, lat_table_t *tab, lat_coset_t *cs)
{
	/* with L->line_frac < 1, only the lines of highest potential
	   holding that fraction of the coset's points are sieved,
	   as the line sieve keeps only its best x lines. On the
	   corpus, keeping half the lines (with the caps inside
	   lattice_ring sieved whole) was within 0.002 of all of
	   them in best, top 10 and top 200 log size + alpha */

	int64 k, kmin, kmax;
	int64 P = cs->period, S = cs->step;
	uint32 hints[LAT_MAX_BRANCH] = {0};
	lat_sspan_t sp[LAT_MAX_BRANCH];
	int64 jl[LAT_MAX_BRANCH], jh[LAT_MAX_BRANCH];
	int64 base;
	lat_lrec_t *rec = NULL;
	uint32 num_rec = 0, r;

	if (tab->num_branches == 0)
		return;
	kmin = (int64)ceil((tab->ylo - (double)cs->o1) / P);
	kmax = (int64)floor((tab->yhi - (double)cs->o1) / P);
	if (kmax < kmin)
		return;

	lat_sieve_coset_init(L, S);
	base = lat_line_base(&L->coset->scratch, cs, kmax);

	/* the lines with points, and their potential if only some
	   are kept */

	rec = (lat_lrec_t *)xmalloc((size_t)(kmax - kmin + 1) *
					sizeof(lat_lrec_t));
	for (k = kmax; k >= kmin; k--) {
		int64 c1 = cs->o1 + k * P;
		uint32 i, m = lat_line_spans(tab, c1, base, S, hints,
						sp, jl, jh);

		if (m > 0) {
			lat_lrec_t *e = rec + num_rec++;

			e->k = k;
			e->base = base;
			e->keep = 1;
			e->points = 0;
			for (i = 0; i < m; i++)
				e->points += (double)(jh[i] - jl[i] + 1);
			e->potential = 0;
			if (L->line_frac < 1) {
				lat_sieve_line_init(L, c1, base);
				e->potential = lat_line_potential(L);
			}
		}
		base -= cs->delta;
		if (base < 0)
			base += S;
	}

	if (L->line_frac < 1 && num_rec > 1) {
		double total = 0, sum = 0;

		for (r = 0; r < num_rec; r++)
			total += rec[r].points;
		qsort(rec, num_rec, sizeof(lat_lrec_t), lat_cmp_lrec);
		for (r = 0; r < num_rec; r++) {
			rec[r].keep = (sum < L->line_frac * total);
			sum += rec[r].points;
		}

		/* back to decreasing k for the table hints */

		for (r = 0; r < num_rec; r++) {
			uint32 j = r;
			lat_lrec_t t = rec[r];

			while (j > 0 && rec[j - 1].k < t.k) {
				rec[j] = rec[j - 1];
				j--;
			}
			rec[j] = t;
		}
	}

	memset(hints, 0, sizeof(hints));
	for (r = 0; r < num_rec; r++) {
		lat_lrec_t *e = rec + r;
		int64 c1 = cs->o1 + e->k * P;
		uint32 i, m;
		double ts;

		if (!e->keep)
			continue;
		m = lat_line_spans(tab, c1, e->base, S, hints, sp, jl, jh);
		ts = get_cpu_time();
		L->lines++;
		lat_sieve_line_init(L, c1, e->base);
		pass_sieve_quant(L->ps);
		L->t_sieve += get_cpu_time() - ts;
		for (i = 0; i < m; i++) {
			lat_sieve_segment(L, c1, e->base, S, jl[i],
					jh[i] - jl[i] + 1, sp + i);
		}
	}
	free(rec);
}

static void
lat_sieve_finish(lat_sieve_t *L, root_sieve_t *rs, msieve_obj *obj,
		double t_all, double t_sel, uint32 num_cosets)
{
	uint32 i, n;
	double ts_final;

	/* the best hits to the root heap, with their size from
	   size_min; the root heap keeps the best of them */

	ts_final = get_cpu_time();
	n = L->heap.num;
	qsort(L->heap.h, n, sizeof(lat_hit_t), lat_cmp_hit_score);

	for (i = 0; i < n; i++) {
		lat_hit_t *h = L->heap.h + i;
		dpoly_t apoly = rs->apoly;
		double size_score, best_skew, best_xlate;

		int64_2gmp(h->c0, rs->curr_x);
		int64_2gmp(h->c1, rs->curr_y);
		apoly.coeff[3] += rs->dbl_p * (double)h->c2;
		apoly.coeff[2] -= rs->dbl_d * (double)h->c2;
		apoly.coeff[2] += rs->dbl_p * (double)h->c1;
		apoly.coeff[1] -= rs->dbl_d * (double)h->c1;
		apoly.coeff[1] += rs->dbl_p * (double)h->c0;
		apoly.coeff[0] -= rs->dbl_d * (double)h->c0;
		size_score = size_min(&apoly, &best_skew, &best_xlate);

		save_rotation(&rs->root_heap, rs->curr_x, rs->curr_y, h->c2,
				L->rank_size_weight * log(size_score) +
				h->alpha,
				log(size_score));
	}
	L->t_size += get_cpu_time() - ts_final;

	logprintf(obj, "lattice sieve: %u cosets, %u lines, %.3g points, "
			"%u hits; %.1fs (select %.1fs, sieve %.1fs, "
			"size %.1fs), block %u\n", num_cosets,
			(uint32)L->lines, L->points, n,
			t_all + (get_cpu_time() - ts_final), t_sel,
			L->t_sieve, L->t_size, L->ps->block_size);
	logprintf(obj, "lattice sieve: 8-bit prefilter passed %.3g of "
			"%.3g groups (%.2f%%)\n", L->passed, L->groups,
			100.0 * L->passed / MAX(L->groups, 1));
}

/*-------------------------------------------------------------------------*/
/* Degree 6: the rotations (c0 + c1*x + c2*x^2) * g, sieved one plane
   c2 = z at a time. On a plane the polynomial f + z*x^2*g has the
   degree 5 problem's two rotations, so the bound table, the
   conditions (one root mod p^k, or the class of (c0, c1) mod p, the
   3D class of c mod p with c2 = z mod p) and the cosets are the
   degree 5 machinery's, per plane. For each cap:

   - the planes whose floor (the plane's smallest size) is within
     the cap are found by doubling and bisection from c2 = 0;
   - the region is a union of ellipsoids (lat_ellreg_t), one at the
     optimum of each plane (at most LAT6_ELL_PLANES of them, evenly
     spaced) and one at the floor of each of 6 lines across it;
   - every plane (at most LAT6_PLANE_CANDS, evenly spaced) is
     ranked by rank_size_weight * log(floor / input size) plus the
     predicted best of its best condition set, with its area and
     c1 extent from the ellipsoids;
   - the best lattice_planes get their cosets, and the cap's
     cosets are split evenly over them.

   On the corpus, ranking every plane and sieving 12 of them beat
   ranking 24 evenly spaced candidates (sieving more of those gained
   nothing), and the ellipsoids replace the bound tables, whose
   line bounds were most of the setup time */

#define LAT6_PLANE_CANDS 512
#define LAT6_ELL_PLANES 256

/* If even the largest cap admits only plane c2 = 0, the lattice
   sieve has no plane diversity at all and the line sieve is doing
   everything; grow that cap until it has some. On the degree 6
   corpus (8 RSA-768 and 7 RSA-896 hits) this fires on 2 and is
   worth 5-6% of E on those, 0.8% in geomean, for 1.12x the root
   sieve; on the other 13 the largest cap already spans many planes
   and the output is bit for bit what it was. A fixed 3:10:30 tier
   instead gets 1.6% for 1.8x, so the gate keeps half the gain for
   an eighth of the cost. See NOTES, 'Degree 6: a degenerate top
   cap'. */
#define LAT6_CAP_GROW 3.0
#define LAT6_CAP_GROW_MAX 2

typedef struct {
	int64 c2;
	double floor_ratio;	/* plane floor / the input's size */
	double est_area;	/* from the ellipsoids */
	double score;
	uint32 have_cap;
	lat_size_t z;
	lat_cap_t C;
} lat_plane_t;

static int
lat_cmp_plane(const void *x, const void *y)
{
	const lat_plane_t *a = (const lat_plane_t *)x;
	const lat_plane_t *b = (const lat_plane_t *)y;

	return (a->score > b->score) - (a->score < b->score);
}

static double
lat_plane_setup(lat_size_t *z, mpz_t *fz, mpz_t tmp, curr_poly_t *c,
		int64 c2, double norm, double u_in)
{
	/* the plane c2's polynomial f + c2*x^2*g in fz, its size
	   model, and its floor */

	uint32 i;

	for (i = 0; i <= 6; i++)
		mpz_set(fz[i], c->gmp_a[i]);
	int64_2gmp(c2, tmp);
	mpz_addmul(fz[2], tmp, c->gmp_lina[0]);
	mpz_addmul(fz[3], tmp, c->gmp_lina[1]);
	lat_size_init(z, fz, c->gmp_lina, norm, 6);
	return lat_plane_opt(z, u_in);
}

/*-------------------------------------------------------------------------*/
void
ell_region_grow(ell_region_t *R, curr_poly_t *c, double initial_norm,
		double bound, uint32 max_planes)
{
	/* add to R the ellipsoids for the squared bound 'bound':
	   find the planes within it (doubling and bisection on each
	   side of c2 = 0), and on at most max_planes of them, evenly
	   spaced, seed an ellipsoid at the plane's optimum and at
	   the floors of 6 lines across it, each only if its point is
	   not covered yet (what this leaves out lies at the bound's
	   edge). The lines span the plane's c1 range so far, widened
	   by a quarter */

	uint32 i, j, t, nb;
	int32 side;
	int64 ext[2], zlo, zhi, ncand;
	lat_size_t z0, zt;
	mpz_t fz[LAT_NMAX], tmp;
	double u_in;
	static const int32 lines[6] = {-3, -2, -1, 1, 2, 3};

	for (i = 0; i < LAT_NMAX; i++)
		mpz_init(fz[i]);
	mpz_init(tmp);

	lat_size_init(&z0, c->gmp_a, c->gmp_lina, initial_norm, 6);
	lat_find_opt(&z0);
	u_in = z0.u_opt;
	if (R->n == 0)
		R->n = z0.n;
	ell_region_set_bound(R, bound);

	for (side = -1; side <= 1; side += 2) {
		int64 in = 0, out = 1;

		while (out < ((int64)1 << 40) &&
			lat_plane_setup(&zt, fz, tmp, c, side * out,
				initial_norm, u_in) <= bound) {
			in = out;
			out *= 2;
		}
		while (out - in > 1) {
			int64 mid = in + (out - in) / 2;

			if (lat_plane_setup(&zt, fz, tmp, c, side * mid,
					initial_norm, u_in) <= bound)
				in = mid;
			else
				out = mid;
		}
		ext[(side + 1) / 2] = side * in;
	}
	zlo = R->zlo = ext[0];
	zhi = R->zhi = ext[1];
	ncand = zhi - zlo + 1;

	nb = (uint32)MIN(ncand, (int64)max_planes);
	for (t = 0; t < nb; t++) {
		int64 z2 = (ncand <= (int64)max_planes) ? zlo + t :
			zlo + (int64)floor((double)(zhi - zlo) *
					t / MAX(nb - 1, 1) + 0.5);
		double st[2], c1lo, c1hi, mid, half;

		if (lat_plane_setup(&zt, fz, tmp, c, z2,
				initial_norm, u_in) > bound)
			continue;
		st[0] = zt.u_opt;
		st[1] = zt.tau_opt;
		if (!lat_ellreg_covers(R, zt.c_opt[0], zt.c_opt[1],
				(double)z2))
			lat_ellreg_add(R, &z0, st);

		if (!lat_ellreg_c1range(R, (double)z2, &c1lo, &c1hi))
			continue;
		mid = 0.5 * (c1lo + c1hi);
		half = 0.625 * (c1hi - c1lo);
		for (j = 0; j < 6; j++) {
			double c1 = mid + half * lines[j] / 4.0;
			double s2[2];
			double c0;

			s2[0] = zt.u_opt;
			s2[1] = zt.tau_opt;
			if (lat_floor(&zt, c1, s2, &c0, NULL) > bound ||
			    lat_ellreg_covers(R, c0, c1, (double)z2))
				continue;
			lat_ellreg_add(R, &z0, s2);
		}
	}

	for (i = 0; i < LAT_NMAX; i++)
		mpz_clear(fz[i]);
	mpz_clear(tmp);
}

/*-------------------------------------------------------------------------*/
double
ell_region_size(ell_region_t *R, const double c[3], double *u, double *t)
{
	uint32 i, k, n = R->n;
	double best = 1e300;

	*u = 0;
	*t = 0;
	for (i = 0; i < R->num; i++) {
		ell_t *e = R->e + i;
		double f = 0;

		for (k = 0; k < n; k++) {
			double w = e->v[k] + c[0] * e->m[0][k] +
				c[1] * e->m[1][k] + c[2] * e->m[2][k];
			f += w * w;
		}
		if (f < best) {
			best = f;
			*u = e->st[0];
			*t = e->st[1] * exp(e->st[0]);
		}
	}
	return best;
}

/*-------------------------------------------------------------------------*/
uint32
ell_region_range(ell_region_t *R, const double base[3], const double dir[3],
		double *line_min, double *line_max)
{
	/* lines along c0 from (0, c1, z) use the cached forms of
	   plane z (as the lattice sieve's tables do); others the
	   ellipsoids' vectors */

	uint32 i, k, n = R->n;
	double lo = 1e300, hi = -1e300;

	if (dir[0] == 1 && dir[1] == 0 && dir[2] == 0 && base[0] == 0 &&
	    base[2] == floor(base[2])) {
		int64 z = (int64)base[2];
		double y = base[1];

		if (!R->form_valid || R->form_z != z) {
			if (R->form_alloc < R->num) {
				R->form_alloc = R->num;
				R->form = (double *)xrealloc(R->form,
					5 * R->form_alloc * sizeof(double));
			}
			R->num_form = 0;
			for (i = 0; i < R->num; i++) {
				ell_t *e = R->e + i;
				double a, b;

				if ((double)z < e->zlo || (double)z > e->zhi ||
				    !lat_ell_c1range(e, n, R->bound,
						(double)z, &a, &b))
					continue;
				lat_ell_form(e, n, R->bound, (double)z,
					R->form + 5 * R->num_form++);
			}
			R->form_z = z;
			R->form_valid = 1;
		}
		for (i = 0; i < R->num_form; i++) {
			const double *fm = R->form + 5 * i;
			double d = y - fm[2];
			double h2 = fm[3] - fm[4] * d * d;
			double cc, h;

			if (!(h2 >= 0))
				continue;
			cc = fm[0] + fm[1] * y;
			h = sqrt(h2);
			lo = MIN(lo, cc - h);
			hi = MAX(hi, cc + h);
		}
	}
	else {
		for (i = 0; i < R->num; i++) {
			ell_t *e = R->e + i;
			double h[LAT_NMAX], w[LAT_NMAX], a, b;

			if (dir[2] == 0 && (base[2] < e->zlo ||
					base[2] > e->zhi))
				continue;
			for (k = 0; k < n; k++) {
				h[k] = e->v[k] + base[0] * e->m[0][k] +
					base[1] * e->m[1][k] +
					base[2] * e->m[2][k];
				w[k] = dir[0] * e->m[0][k] +
					dir[1] * e->m[1][k] +
					dir[2] * e->m[2][k];
			}
			if (!lat_ell_iv1(h, w, n, R->bound, &a, &b))
				continue;
			lo = MIN(lo, a);
			hi = MAX(hi, b);
		}
	}
	if (lo > hi) {
		*line_min = *line_max = 0;
		return 0;
	}
	*line_min = floor(lo);
	*line_max = ceil(hi);
	return 1;
}

static void
lattice_sieve_run_deg6(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm)
{
	uint32 i, j, t;
	msieve_obj *obj = data->obj;
	lat_size_t z0;
	lat_sieve_t L;
	lat_ellreg_t E;
	lat_rcache_t RC;
	mpz_t fz[LAT_NMAX], tmp;
	double target = pow(2.0, data->lattice_log2_points);
	double t0 = get_cpu_time(), t_sel = 0;
	double u_in;
	uint32 num_cosets = 0;
	uint32 max_planes = MAX(data->lattice_planes, 1);

	for (i = 0; i < LAT_NMAX; i++)
		mpz_init(fz[i]);
	mpz_init(tmp);

	lat_size_init(&z0, c->gmp_a, c->gmp_lina, initial_norm, 6);
	lat_find_opt(&z0);
	u_in = z0.u_opt;
	lat_sieve_init(&L, rs, &z0, obj);
	lat_rcache_init(&RC);

	for (i = 0; i < data->num_lattice_caps; i++) {
		uint32 k = data->lattice_mix[i];
		double cap = data->lattice_caps[i];
		double bound = cap * cap * z0.F0;
		double ts = get_cpu_time();
		int64 zlo, zhi, ncand;
		uint32 m, num_valid, chosen, left, per;
		lat_plane_t *pl;

		if (k == 0)
			continue;

		/* the planes within the cap, and the region as a
		   union of ellipsoids */

		lat_ellreg_init(&E, z0.n, bound);
		ell_region_grow(&E, c, initial_norm, bound,
				LAT6_ELL_PLANES);
		zlo = E.zlo;
		zhi = E.zhi;

		/* grow a degenerate largest cap (see LAT6_CAP_GROW) */

		if (i == data->num_lattice_caps - 1) {
			uint32 grow;

			for (grow = 0; grow < LAT6_CAP_GROW_MAX &&
					zlo == 0 && zhi == 0; grow++) {
				lat_ellreg_free(&E);
				cap *= LAT6_CAP_GROW;
				bound = cap * cap * z0.F0;
				lat_ellreg_init(&E, z0.n, bound);
				ell_region_grow(&E, c, initial_norm, bound,
						LAT6_ELL_PLANES);
				zlo = E.zlo;
				zhi = E.zhi;
			}
		}
		ncand = zhi - zlo + 1;
		per = (k + max_planes - 1) / max_planes;

		/* rank every plane: its area and c1 extent from the
		   ellipsoids, its conditions' predicted best */

		m = (uint32)MIN(ncand, (int64)LAT6_PLANE_CANDS);
		pl = (lat_plane_t *)xcalloc(m, sizeof(lat_plane_t));
		for (t = 0; t < m; t++) {
			lat_plane_t *p = pl + t;
			lat_roots_t R;
			lat_table_t tab;
			double F;

			if (ncand <= LAT6_PLANE_CANDS)
				p->c2 = zlo + t;
			else
				p->c2 = zlo + (int64)floor((double)(zhi - zlo) *
						t / (m - 1) + 0.5);
			p->score = 1e300;
			F = lat_plane_setup(&p->z, fz, tmp, c, p->c2,
					initial_norm, u_in);
			p->floor_ratio = sqrt(F / z0.F0);
			if (F > bound)
				continue;

			lat_table_from_ell(&tab, &E, (double)p->c2, cap);
			p->est_area = tab.area;
			if (tab.num_branches > 0 && tab.area > 0) {
				lat_cap_t *Ct = (lat_cap_t *)xcalloc(1,
							sizeof(lat_cap_t));

				lat_roots_init_cached(&R, &RC, fz, c->gmp_lina,
						6, p->c2);
				if (lat_choose_sets(&R, Ct, tab.area,
						tab.yhi - tab.ylo, target)) {
					p->score = data->rank_size_weight *
						log(p->floor_ratio) +
						Ct->sets[Ct->chosen].tail;
				}
				lat_roots_free(&R);
				free(Ct);
			}
			lat_table_free(&tab);
		}
		qsort(pl, m, sizeof(lat_plane_t), lat_cmp_plane);
		for (t = num_valid = 0; t < m; t++)
			num_valid += (pl[t].score < 1e299);
		chosen = MIN(num_valid, max_planes);

		/* the chosen planes' cosets */

		for (t = 0; t < chosen; t++) {
			lat_plane_t *p = pl + t;
			lat_roots_t R;

			lat_plane_setup(&p->z, fz, tmp, c, p->c2,
					initial_norm, u_in);
			lat_roots_init_cached(&R, &RC, fz, c->gmp_lina, 6,
					p->c2);
			lat_run_cap(&rs->coset, &p->z, &R, &p->C, cap, target,
					per, &E, (double)p->c2);
			lat_roots_free(&R);
			p->have_cap = 1;
		}
		t_sel += get_cpu_time() - ts;

		logprintf(obj, "lattice sieve: cap %g, c2 in [%" PRId64 ", %"
			PRId64 "], %u ellipsoids, %u planes ranked, %u with "
			"conditions; %.1fs\n", cap, zlo, zhi, E.num, m,
			num_valid, get_cpu_time() - ts);
		for (t = 0; t < chosen; t++) {
			lat_plane_t *p = pl + t;

			if (p->C.num_cosets == 0)
				continue;
			logprintf(obj, "   plane %" PRId64 ": floor %.2fx, "
				"area 2^%.1f, best coset %.3f (2^%.1f index, "
				"%.3g points), score %.3f\n", p->c2,
				p->floor_ratio, log2(p->C.tab.area),
				p->C.cosets[0].tail, p->C.cosets[0].bits,
				p->C.cosets[0].points, p->score);
		}

		/* the cap's cosets, split evenly over the chosen
		   planes */

		L.bound = bound;
		L.line_frac = 1.0;
		if (data->lattice_line_frac > 0 && cap > data->lattice_ring)
			L.line_frac = data->lattice_line_frac;
		left = k;
		for (t = 0; t < chosen && left > 0; t++) {
			lat_plane_t *p = pl + t;
			uint32 n = (left + (chosen - t) - 1) / (chosen - t);

			lat_sieve_plane(&L, &p->z, p->c2);
			for (j = 0; j < MIN(n, p->C.num_cosets); j++) {
				lat_sieve_coset(&L, &p->C.tab, p->C.cosets + j);
				num_cosets++;
				left--;
				if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
					break;
			}
			if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
				break;
		}

		for (t = 0; t < m; t++) {
			if (pl[t].have_cap) {
				lat_table_free(&pl[t].C.tab);
				free(pl[t].C.cosets);
			}
		}
		free(pl);
		lat_ellreg_free(&E);
		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;
	}

	lat_sieve_finish(&L, rs, obj, get_cpu_time() - t0, t_sel,
			num_cosets);
	lat_sieve_free(&L);
	lat_rcache_free(&RC);
	for (i = 0; i < LAT_NMAX; i++)
		mpz_clear(fz[i]);
	mpz_clear(tmp);
}

/*-------------------------------------------------------------------------*/
void
lattice_sieve_run(poly_rootopt_t *data, root_sieve_t *rs, curr_poly_t *c,
			double initial_norm)
{
	uint32 i, j;
	msieve_obj *obj = data->obj;
	lat_size_t z;
	lat_roots_t R;
	lat_sieve_t L;
	lat_cap_t C;
	double target = pow(2.0, data->lattice_log2_points);
	double t0 = get_cpu_time(), t_sel = 0;
	uint32 num_cosets = 0;

	if (data->degree == 6) {
		lattice_sieve_run_deg6(data, rs, c, initial_norm);
		return;
	}

	lat_size_init(&z, c->gmp_a, c->gmp_lina, initial_norm, LAT_D);
	lat_find_opt(&z);
	lat_roots_init(&R, c->gmp_a, c->gmp_lina, LAT_D);
	lat_sieve_init(&L, rs, &z, obj);

	for (i = 0; i < data->num_lattice_caps; i++) {
		uint32 k = data->lattice_mix[i];
		double ts = get_cpu_time();

		if (k == 0)
			continue;

		/* the corpus's ranking of (at least) lattice_cosets
		   cosets, whose first k are sieved */

		lat_run_cap(&rs->coset, &z, &R, &C,
				data->lattice_caps[i], target,
				MAX(k, data->lattice_cosets), NULL, 0);
		t_sel += get_cpu_time() - ts;
		L.bound = C.tab.bound;

		/* the caps the line sieve doesn't cover are sieved
		   whole */

		L.line_frac = 1.0;
		if (data->lattice_line_frac > 0 &&
				data->lattice_caps[i] > data->lattice_ring)
			L.line_frac = data->lattice_line_frac;

		for (j = 0; j < MIN(k, C.num_cosets); j++) {
			lat_sieve_coset(&L, &C.tab, C.cosets + j);
			num_cosets++;
			if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
				break;
		}
		lat_table_free(&C.tab);
		free(C.cosets);
		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;
	}

	lat_sieve_finish(&L, rs, obj, get_cpu_time() - t0, t_sel,
			num_cosets);
	lat_sieve_free(&L);
	lat_roots_free(&R);
}
