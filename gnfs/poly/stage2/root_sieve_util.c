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
/* The size model of the root sieve. The root sieve needs the
   rotations (by up to two rotation polynomials gx and gy, as
   multiples of x*g, y*g) of a polynomial whose size, minimized
   over skew s and translation t, is at most a bound. At fixed
   (s, t) the squared size is exactly a quadratic in the rotation,

   	F(x, y) = q + 2*(bx*x + by*y) + axx*x^2 + 2*axy*x*y + ayy*y^2

   so the region is the union over (s, t) of ellipses (intervals
   with one rotation). The coefficients are tabulated on a grid of
   (s, t), keeping only the grid points whose ellipse is nonempty;
   a range query is then the hull of the intervals the ellipses cut
   out of a line. The translation is part of the grid because at
   large norm bounds the best translation moves by a sizable 
   fraction of the skew.

   How far the region extends in skew and translation depends
   on the norm bound, so the grid grows outward from the skew of
   the polynomial: in log(skew) until a whole layer of the grid
   has no nonempty ellipse, and within a layer in translation 
   (in units of the skew) while the outermost points are still
   nonempty, up to fixed limits. A model built for one bound 
   answers queries for any smaller bound */

#define SIZE_SKEW_STEP 0.1
#define SIZE_SKEW_MAX_STEPS 250
#define SIZE_SKEW_MIN_STEPS 10
#define SIZE_XLATE_STEP 0.05
#define SIZE_XLATE_STEPS 20
#define SIZE_XLATE_MAX_STEPS 80

static double
size_weight_rect(uint32 d, uint32 i, uint32 j)
{
	/* the same for the rectangular norm, for degrees the
	   radial weights do not cover */

	if ((i + j) & 1)
		return 0;
	return 1.0 / ((double)(i + j + 1) * (2 * d + 1 - i - j));
}

static INLINE double
size_form(uint32 d, const double *x, const double *y)
{
	/* sum_ij W_ij x_i y_j, with W_ij the weight of v_i*v_j in
	   the squared size of a degree d polynomial, in the scaling
	   v_i = a_i * s^(i - d/2). For degrees 4 to 6 this is the
	   radial norm (ifs_radial, and cvp_weights_deg* in
	   optimize_cvp.c) of size optimization, so that the norm
	   size optimization hands to the root sieve is in the same
	   units as the root sieve's bounds. Those degrees are
	   unrolled with the constants folded in: the size routines
	   evaluate several forms per call, and a call per term
	   into optimize_cvp.c for the weights was about 10% of a
	   degree 6 root sieve run */

	uint32 i, j;
	double sum = 0;

#define P(i, j) (x[i] * y[j] + x[j] * y[i])

	switch (d) {
	case 4:
		return 35.0 * (x[0] * y[0] + x[4] * y[4]) +
			5.0 * (x[1] * y[1] + x[3] * y[3] +
				P(0, 2) + P(2, 4)) +
			3.0 * (x[2] * y[2] + P(0, 4) + P(1, 3));
	case 5:
		return 63.0 * (x[0] * y[0] + x[5] * y[5]) +
			7.0 * (x[1] * y[1] + x[4] * y[4] +
				P(0, 2) + P(3, 5)) +
			3.0 * (x[2] * y[2] + x[3] * y[3] +
				P(0, 4) + P(1, 3) + P(1, 5) + P(2, 4));
	case 6:
		return 231.0 * (x[0] * y[0] + x[6] * y[6]) +
			21.0 * (x[1] * y[1] + x[5] * y[5] +
				P(0, 2) + P(4, 6)) +
			7.0 * (x[2] * y[2] + x[4] * y[4] +
				P(0, 4) + P(2, 6) + P(1, 3) + P(3, 5)) +
			5.0 * (x[3] * y[3] + P(0, 6) + P(1, 5) +
				P(2, 4));
	}

#undef P

	for (i = 0; i <= d; i++) {
		for (j = i & 1; j <= d; j += 2)
			sum += size_weight_rect(d, i, j) * x[i] * y[j];
	}
	return sum;
}

static void
size_translate(double *out, const double *in, uint32 d, double t)
{
	/* coefficients of in(x + t) */

	uint32 i, j;

	for (i = 0; i <= d; i++)
		out[i] = in[i];
	for (i = 0; i < d; i++) {
		for (j = d - 1; (int32)j >= (int32)i; j--)
			out[j] += t * out[j + 1];
	}
}

static void
size_powers(double *sp, uint32 d, double s)
{
	/* sp[i] = s^(i - d/2); for odd d the half power is 
	   a single square root */

	uint32 i;

	sp[0] = 1.0;
	for (i = 0; i < d / 2; i++)
		sp[0] /= s;
	if (d & 1)
		sp[0] /= sqrt(s);
	for (i = 1; i <= d; i++)
		sp[i] = sp[i - 1] * s;
}

static double
size_norm2(const double *a, uint32 d, double s)
{
	/* squared size at skew s */

	uint32 i;
	double v[MAX_POLY_DEGREE + 1];
	double sp[MAX_POLY_DEGREE + 1];

	size_powers(sp, d, s);
	for (i = 0; i <= d; i++)
		v[i] = a[i] * sp[i];
	return size_form(d, v, v);
}

static uint32
size_point(size_model_t *m, double s, double t, double bound,
		size_point_t *pt)
{
	/* the quadratic at (s, t); returns nonzero if its 
	   ellipse (or interval) is nonempty. For one rotation
	   the smallest squared size over the rotation is left
	   in m->last_fmin */

	uint32 i;
	uint32 d = m->degree;
	double v[MAX_POLY_DEGREE + 1];
	double tx[MAX_POLY_DEGREE + 1];
	double ty[MAX_POLY_DEGREE + 1];
	double sp[MAX_POLY_DEGREE + 1];
	double det, fmin;

	size_translate(v, m->coeff, d, t);
	size_translate(tx, m->gx, d, t);
	size_translate(ty, m->gy, d, t);
	size_powers(sp, d, s);
	for (i = 0; i <= d; i++) {
		v[i] *= sp[i];
		tx[i] *= sp[i];
		ty[i] *= sp[i];
	}

	memset(pt, 0, sizeof(size_point_t));
	pt->s = s;
	pt->t = t;
	pt->q = size_form(d, v, v);
	pt->bx = size_form(d, tx, v);
	pt->by = size_form(d, ty, v);
	pt->axx = size_form(d, tx, tx);
	pt->axy = size_form(d, tx, ty);
	pt->ayy = size_form(d, ty, ty);

	/* nonempty if the minimum over the rotation is 
	   within the bound */

	m->last_fmin = 1e300;
	if (pt->axx <= 0)
		return 0;
	if (m->dim == 1) {
		fmin = pt->q - pt->bx * pt->bx / pt->axx;
		m->last_fmin = fmin;
	}
	else {
		det = pt->axx * pt->ayy - pt->axy * pt->axy;
		if (det <= 0)
			return 0;
		fmin = pt->q - (pt->ayy * pt->bx * pt->bx - 
				2 * pt->axy * pt->bx * pt->by +
				pt->axx * pt->by * pt->by) / det;
	}
	return (fmin <= bound);
}

static uint32
size_layer(size_model_t *m, double s, double bound)
{
	/* add the nonempty grid points with skew s to m;
	   returns the number added */

	int32 k;
	int32 t_steps = SIZE_XLATE_STEPS;
	uint32 added = 0;
	int32 lo_ok = 1, hi_ok = 1;
	int32 k_lo = 0, k_hi = -1;
	size_point_t *pts = m->points;
	uint32 alloc = m->alloc;
	uint32 num_pts = m->num_points;

	/* the translations are scanned outward from zero,
	   and the range is widened while its ends are still
	   nonempty */

	while (lo_ok || hi_ok) {
		for (k = -t_steps; k <= t_steps; k++) {
			double t;

			if (k >= k_lo && k <= k_hi)
				continue;
			if (num_pts == alloc) {
				alloc *= 2;
				pts = (size_point_t *)xrealloc(pts,
					alloc * sizeof(size_point_t));
			}
			t = floor(k * SIZE_XLATE_STEP * s + 0.5);
			if (size_point(m, s, t, bound, pts + num_pts)) {
				if (m->last_fmin < m->best_fmin) {
					m->best_fmin = m->last_fmin;
					m->best_s = s;
					m->best_t = t;
				}
				num_pts++;
				added++;
				if (k == -t_steps)
					lo_ok = 2;
				if (k == t_steps)
					hi_ok = 2;
			}
			else if (m->last_fmin < m->best_fmin) {
				m->best_fmin = m->last_fmin;
				m->best_s = s;
				m->best_t = t;
			}
		}
		k_lo = -t_steps;
		k_hi = t_steps;
		lo_ok = (lo_ok == 2);
		hi_ok = (hi_ok == 2);
		if (t_steps >= SIZE_XLATE_MAX_STEPS)
			break;
		t_steps = MIN(2 * t_steps, SIZE_XLATE_MAX_STEPS);
	}

	m->points = pts;
	m->alloc = alloc;
	m->num_points = num_pts;
	return added;
}

/*-------------------------------------------------------------------------*/
void
size_model_free(size_model_t *m)
{
	free(m->points);
	memset(m, 0, sizeof(size_model_t));
}

/*-------------------------------------------------------------------------*/
void
size_model_build(size_model_t *m, dpoly_t *apoly, 
		double *gx, double *gy, double max_norm)
{
	/* the model of the rotations by gx (and gy if not NULL)
	   of apoly whose size is at most max_norm */

	int32 n, dir;
	uint32 i;
	uint32 d = apoly->degree;
	double bound = max_norm * max_norm;
	double s0 = 1, best = 1e300;

	if (m->alloc == 0) {
		m->alloc = 1024;
		m->points = (size_point_t *)xmalloc(m->alloc * 
						sizeof(size_point_t));
	}
	m->num_points = 0;
	m->best_fmin = 1e300;
	m->best_s = 1;
	m->best_t = 0;
	m->degree = d;
	m->dim = (gy == NULL) ? 1 : 2;
	for (i = 0; i <= d; i++) {
		m->coeff[i] = apoly->coeff[i];
		m->gx[i] = gx[i];
		m->gy[i] = (gy == NULL) ? 0 : gy[i];
	}

	/* the skew the grid starts from: a coarse scan of
	   the size of the untranslated polynomial */

	for (n = 0; n <= 300; n++) {
		double s = pow(10.0, n / 20.0);
		double f = size_norm2(apoly->coeff, d, s);
		if (f < best) {
			best = f;
			s0 = s;
		}
	}

	size_layer(m, s0, bound);
	for (dir = -1; dir <= 1; dir += 2) {
		for (n = 1; n <= SIZE_SKEW_MAX_STEPS; n++) {
			double s = s0 * exp(dir * n * SIZE_SKEW_STEP);

			if (s < 1)
				break;
			if (size_layer(m, s, bound) == 0 &&
			    n >= SIZE_SKEW_MIN_STEPS)
				break;
		}
	}
}

/*-------------------------------------------------------------------------*/
void
size_model_range(size_model_t *m, double max_norm, double y, 
		double *line_min, double *line_max)
{
	/* hull over the grid of the x interval at this y, for
	   a bound at most the one the model was built for; an
	   empty range has *line_min >= *line_max */

	uint32 i;
	double bound = max_norm * max_norm;
	double lo = 1e300, hi = -1e300;

	for (i = 0; i < m->num_points; i++) {
		size_point_t *pt = m->points + i;
		double a = pt->axx;
		double b = pt->bx + pt->axy * y;
		double c = pt->q + y * (2 * pt->by + pt->ayy * y) - bound;
		double disc = b * b - a * c;
		double r;

		if (disc < 0)
			continue;
		r = sqrt(disc);
		lo = MIN(lo, (-b - r) / a);
		hi = MAX(hi, (-b + r) / a);
	}

	if (lo > hi) {
		*line_min = *line_max = 0;
		return;
	}
	*line_min = floor(lo);
	*line_max = ceil(hi);
}

/*-------------------------------------------------------------------------*/
void
size_rotation(double *g, double dbl_p, double dbl_d, 
		double direction[3])
{
	/* the coefficients of the rotation by 
	   (dx + dy*x + dz*x^2) * (p*x - d) */

	uint32 i;

	for (i = 0; i <= MAX_POLY_DEGREE; i++)
		g[i] = 0;
	g[0] = -dbl_d * direction[0];
	g[1] = dbl_p * direction[0] - dbl_d * direction[1];
	g[2] = dbl_p * direction[1] - dbl_d * direction[2];
	g[3] = dbl_p * direction[2];
}

/*-------------------------------------------------------------------------*/
/* Near the ends of the region the bound is only met on a patch of
   (s, t) smaller than the grid, so for a single line each end of
   the range is pushed outward by a pattern search in (log(s), t/s)
   from the grid point that gives that end, or from the grid point
   with the smallest minimum size if no grid point is within the 
   bound */

#define SIZE_REFINE_HALVINGS 8

static double
size_line_end(size_model_t *m, double s, double t, double bound,
		int32 side)
{
	/* the end of the interval at (s, t) on the given side 
	   (+1 for the upper end), scaled by side so that larger 
	   is better; -1e300 if the interval is empty */

	size_point_t pt;
	double r;

	if (s < 1 || !size_point(m, s, t, bound, &pt))
		return -1e300;
	r = sqrt(MAX(0, pt.bx * pt.bx - pt.axx * (pt.q - bound)));
	return side * (-pt.bx + side * r) / pt.axx;
}

static double
size_refine_end(size_model_t *m, double bound, int32 side,
		double s, double t, double end)
{
	uint32 i, j;
	double du = 0.5 * SIZE_SKEW_STEP;
	double dt = 0.5 * SIZE_XLATE_STEP;

	for (i = 0; i < SIZE_REFINE_HALVINGS; i++) {
		uint32 improved = 1;

		while (improved) {
			improved = 0;
			for (j = 0; j < 4; j++) {
				double s1 = s, t1 = t, e;

				switch (j) {
				case 0: s1 = s * exp(du); break;
				case 1: s1 = s * exp(-du); break;
				case 2: t1 = t + dt * s; break;
				case 3: t1 = t - dt * s; break;
				}
				e = size_line_end(m, s1, t1, bound, side);
				if (e > end) {
					end = e;
					s = s1;
					t = t1;
					improved = 1;
				}
			}
		}
		du *= 0.5;
		dt *= 0.5;
	}
	return end;
}

static void
size_refine_fmin(size_model_t *m, double bound, double *s_io, 
		double *t_io)
{
	/* pattern search for a smaller minimum size over the
	   rotation, from (*s_io, *t_io), stopping once it is
	   within the bound */

	uint32 i, j;
	size_point_t pt;
	double s = *s_io, t = *t_io;
	double du = 0.5 * SIZE_SKEW_STEP;
	double dt = 0.5 * SIZE_XLATE_STEP;
	double fbest;

	size_point(m, s, t, bound, &pt);
	fbest = m->last_fmin;

	for (i = 0; i < SIZE_REFINE_HALVINGS && fbest > bound; i++) {
		uint32 improved = 1;

		while (improved && fbest > bound) {
			improved = 0;
			for (j = 0; j < 4; j++) {
				double s1 = s, t1 = t;

				switch (j) {
				case 0: s1 = s * exp(du); break;
				case 1: s1 = s * exp(-du); break;
				case 2: t1 = t + dt * s; break;
				case 3: t1 = t - dt * s; break;
				}
				if (s1 < 1)
					continue;
				size_point(m, s1, t1, bound, &pt);
				if (m->last_fmin < fbest) {
					fbest = m->last_fmin;
					s = s1;
					t = t1;
					improved = 1;
				}
			}
		}
		du *= 0.5;
		dt *= 0.5;
	}

	*s_io = s;
	*t_io = t;
}

void
size_model_line(size_model_t *m, double max_norm,
		double *line_min, double *line_max)
{
	/* the range of a one-rotation model, refined at both ends */

	uint32 i;
	int32 side;
	double bound = max_norm * max_norm;
	double ends[2];

	for (side = -1; side <= 1; side += 2) {
		double best = -1e300;
		double s = m->best_s, t = m->best_t;

		/* the grid point giving this end */

		for (i = 0; i < m->num_points; i++) {
			size_point_t *pt = m->points + i;
			double r = sqrt(MAX(0, pt->bx * pt->bx - 
					pt->axx * (pt->q - bound)));
			double e = side * (-pt->bx + side * r) / pt->axx;

			if (pt->bx * pt->bx - pt->axx * (pt->q - bound) < 0)
				continue;
			if (e > best) {
				best = e;
				s = pt->s;
				t = pt->t;
			}
		}
		if (best <= -1e300) {
			size_refine_fmin(m, bound, &s, &t);
			best = size_line_end(m, s, t, bound, side);
		}
		ends[(side + 1) / 2] = size_refine_end(m, bound, side,
						s, t, best);
	}

	if (ends[0] <= -1e300 || ends[1] <= -1e300 || 
	    -ends[0] > ends[1]) {
		*line_min = *line_max = 0;
		return;
	}
	*line_min = floor(-ends[0]);
	*line_max = ceil(ends[1]);
}

/*-------------------------------------------------------------------------*/
void
compute_line_size(size_model_t *m, double max_norm, dpoly_t *apoly,
		double dbl_p, double dbl_d, double direction[3],
		double *line_min, double *line_max)
{
	/* the range of multiples of the rotation in direction[]
	   for which apoly has size at most max_norm */

	double g[MAX_POLY_DEGREE + 1];

	size_rotation(g, dbl_p, dbl_d, direction);
	size_model_build(m, apoly, g, NULL, max_norm);
	size_model_line(m, max_norm, line_min, line_max);
}

/*-------------------------------------------------------------------------*/
/* The size of a polynomial minimized over skew s and translation
   t, by Newton's method in (u, t) with u = log(s). With 
   c_i = s^(i - d/2) * b_i(t) and b(t) the coefficients of a(x+t),
   F = c'Wc and

	dc_i/du = k_i c_i,   k_i = i - d/2
	dc_i/dt = s^(i - d/2) * (i+1) * b_{i+1}(t)

   with second derivatives of the same form, so the gradient and
   Hessian are exact. Newton steps are damped by halving until F
   decreases, and when the Hessian is not positive definite the 
   step is a fixed one downhill in each variable. Newton starts 
   from the best point of a coarse grid in skew and translation. 
   The translation is rounded at the end and the skew 
   reoptimized */

#define SIZE_START_XLATE_STEPS 10

#define SIZE_NEWTON_ITER 50
#define SIZE_NEWTON_TOL 1e-10

static double
size_derivs(const double *a, uint32 d, double u, double t, 
		uint32 want_t, double g[2], double h[3])
{
	/* F at (u, t), with its gradient g = (F_u, F_t) and the
	   Hessian h = (F_uu, F_ut, F_tt); if want_t is zero only
	   the u derivatives are computed */

	uint32 i;
	double b[MAX_POLY_DEGREE + 3] = {0};
	double sp[MAX_POLY_DEGREE + 1];
	double c[MAX_POLY_DEGREE + 1];
	double cu[MAX_POLY_DEGREE + 1];
	double cuu[MAX_POLY_DEGREE + 1];
	double ct[MAX_POLY_DEGREE + 1];
	double ctt[MAX_POLY_DEGREE + 1];
	double cut[MAX_POLY_DEGREE + 1];
	double f = 0;
	double half = 0.5 * d;

	size_translate(b, a, d, t);
	size_powers(sp, d, exp(u));
	for (i = 0; i <= d; i++) {
		double k = (double)i - half;

		c[i] = sp[i] * b[i];
		cu[i] = k * c[i];
		cuu[i] = k * cu[i];
		ct[i] = sp[i] * (i + 1) * b[i + 1];
		ctt[i] = sp[i] * (i + 1) * (i + 2) * b[i + 2];
		cut[i] = k * ct[i];
	}

	f = size_form(d, c, c);
	g[0] = 2 * size_form(d, c, cu);
	h[0] = 2 * (size_form(d, cu, cu) + size_form(d, c, cuu));
	g[1] = h[1] = h[2] = 0;
	if (want_t) {
		g[1] = 2 * size_form(d, c, ct);
		h[1] = 2 * (size_form(d, cu, ct) + size_form(d, c, cut));
		h[2] = 2 * (size_form(d, ct, ct) + size_form(d, c, ctt));
	}
	return f;
}

static double
size_newton(const double *a, uint32 d, double *u_io, double *t_io,
		uint32 want_t)
{
	/* minimize F over u (and t if want_t is nonzero) from
	   the starting point in *u_io, *t_io */

	uint32 iter;
	double u = *u_io;
	double t = *t_io;
	double g[2], h[3];
	double f = size_derivs(a, d, u, t, want_t, g, h);

	for (iter = 0; iter < SIZE_NEWTON_ITER; iter++) {
		double du, dt, det;
		double step = 1;
		double fnew = f;
		double g1[2], h1[3];

		det = h[0] * h[2] - h[1] * h[1];
		if (!want_t) {
			du = (h[0] > 0) ? -g[0] / h[0] : 
					((g[0] > 0) ? -0.5 : 0.5);
			dt = 0;
		}
		else if (h[0] > 0 && det > 0) {
			du = -(h[2] * g[0] - h[1] * g[1]) / det;
			dt = -(h[0] * g[1] - h[1] * g[0]) / det;
		}
		else {
			/* not a minimum nearby: a fixed step downhill
			   in each variable, in units of the skew for 
			   the translation, for the line search to cut */

			du = (g[0] > 0) ? -0.5 : 0.5;
			dt = (g[1] > 0) ? -0.5 * exp(u) : 0.5 * exp(u);
		}

		while (step > 1e-10) {
			fnew = size_derivs(a, d, u + step * du, 
					t + step * dt, want_t, g1, h1);
			if (fnew < f)
				break;
			step *= 0.5;
		}
		if (!(fnew < f))
			break;

		u += step * du;
		t += step * dt;
		f = fnew;
		g[0] = g1[0];
		g[1] = g1[1];
		h[0] = h1[0];
		h[1] = h1[1];
		h[2] = h1[2];

		if (fabs(step * du) < SIZE_NEWTON_TOL &&
		    fabs(step * dt) < SIZE_NEWTON_TOL * (1 + fabs(t) + 
		    			exp(u)))
			break;
	}

	*u_io = u;
	*t_io = t;
	return f;
}

double
size_min(dpoly_t *apoly, double *best_skew, double *best_xlate)
{
	/* the size of apoly minimized over skew and (integer) 
	   translation, starting from the best skew of a coarse
	   scan with no translation */

	int32 n;
	uint32 d = apoly->degree;
	double u = 0, t = 0;
	double best = 1e300;
	double f;

	double v[MAX_POLY_DEGREE + 1];
	double s0 = 1;

	for (n = 0; n <= 300; n++) {
		double s = pow(10.0, n / 20.0);
		double f = size_norm2(apoly->coeff, d, s);
		if (f < best) {
			best = f;
			s0 = s;
		}
	}

	/* translations of up to half the skew, each at a few
	   skews around s0 */

	u = log(s0);
	for (n = -SIZE_START_XLATE_STEPS; n <= SIZE_START_XLATE_STEPS; n++) {
		int32 k;
		double t1 = floor(0.5 * n * s0 / SIZE_START_XLATE_STEPS + 0.5);

		size_translate(v, apoly->coeff, d, t1);
		for (k = -4; k <= 4; k++) {
			double s = s0 * exp(0.25 * k);
			double f = size_norm2(v, d, s);

			if (f < best) {
				best = f;
				u = log(s);
				t = t1;
			}
		}
	}

	size_newton(apoly->coeff, d, &u, &t, 1);
	t = floor(t + 0.5);
	f = size_newton(apoly->coeff, d, &u, &t, 0);

	*best_skew = exp(u);
	*best_xlate = t;
	return sqrt(f);
}

/*-------------------------------------------------------------------------*/
double
size_min_from(dpoly_t *apoly, double u, double t, double *best_skew,
		double *best_xlate)
{
	/* size_min's Newton steps from log skew u and translation
	   t, in place of its coarse scan */

	uint32 d = apoly->degree;
	double f;

	size_newton(apoly->coeff, d, &u, &t, 1);
	t = floor(t + 0.5);
	f = size_newton(apoly->coeff, d, &u, &t, 0);

	*best_skew = exp(u);
	*best_xlate = t;
	return sqrt(f);
}

/*-------------------------------------------------------------------------*/
#define CRT_ACCUM(idx)						\
	crt_score[idx] = crt_score[(idx)+1] +                   \
				hitlist[idx].score[i##idx];	\
	for (j = 0; j < dim; j++) {				\
		crt_accum[idx][j] = crt_accum[(idx)+1][j] +	\
				crt_prod[idx] * 		\
				hitlist[idx].roots[i##idx][j];	\
	}

void
compute_lattices(hit_t *hitlist, uint32 num_lattice_primes,
		   lattice_t *lattices, uint64 lattice_size,
		   uint32 num_lattices, uint32 dim)
{
	uint32 i, j;
	int32 i0, i1, i2, i3, i4, i5, i6, i7, i8, i9;
	uint64 crt_prod[MAX_CRT_FACTORS];
	uint64 crt_accum[MAX_CRT_FACTORS + 1][3];
	uint16 crt_score[MAX_CRT_FACTORS + 1];

	for (i = 0; i < num_lattice_primes; i++) {
		hit_t *hits = hitlist + i;
		uint32 p = hits->power;

		crt_prod[i] = lattice_size / p;
		crt_prod[i] *= mp_modinv_1((uint32)(crt_prod[i] % p), p);
	}

	i0 = i1 = i2 = i3 = i4 = i5 = i6 = i7 = i8 = i9 = i = 0;
	crt_score[num_lattice_primes] = 0;
	crt_accum[num_lattice_primes][0] = 0;
	crt_accum[num_lattice_primes][1] = 0;
	crt_accum[num_lattice_primes][2] = 0;

	switch (num_lattice_primes) {
	case 10:
		for (i9 = hitlist[9].num_roots - 1; i9 >= 0; i9--) {
			CRT_ACCUM(9)
	case 9:
		for (i8 = hitlist[8].num_roots - 1; i8 >= 0; i8--) {
			CRT_ACCUM(8)
	case 8:
		for (i7 = hitlist[7].num_roots - 1; i7 >= 0; i7--) {
			CRT_ACCUM(7)
	case 7:
		for (i6 = hitlist[6].num_roots - 1; i6 >= 0; i6--) {
			CRT_ACCUM(6)
	case 6:
		for (i5 = hitlist[5].num_roots - 1; i5 >= 0; i5--) {
			CRT_ACCUM(5)
	case 5:
		for (i4 = hitlist[4].num_roots - 1; i4 >= 0; i4--) {
			CRT_ACCUM(4)
	case 4:
		for (i3 = hitlist[3].num_roots - 1; i3 >= 0; i3--) {
			CRT_ACCUM(3)
	case 3:
		for (i2 = hitlist[2].num_roots - 1; i2 >= 0; i2--) {
			CRT_ACCUM(2)
	case 2:
		for (i1 = hitlist[1].num_roots - 1; i1 >= 0; i1--) {
			CRT_ACCUM(1)
	default:
		for (i0 = hitlist[0].num_roots - 1; i0 >= 0; i0--) {
			CRT_ACCUM(0)

			if (i == num_lattices)
				return;

			lattices[i].score = crt_score[0];
			lattices[i].x = crt_accum[0][0] % lattice_size;
			if (dim > 1)
				lattices[i].y = crt_accum[0][1] % lattice_size;
			if (dim > 2)
				lattices[i].z = crt_accum[0][2] % lattice_size;
			i++;
		}}}}}}}}}}
	}
}

