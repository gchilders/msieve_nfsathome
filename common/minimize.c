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

#include "common.h"

/********* Derivative-free optimization via Brent's method ****************/

#define PHI 1.618033988749
#define COMP_PHI (2.0 - PHI)

/* limit on doubling the initial step in bracket_min; the
   bracket starts out one unit wide, which is far too small for
   NFS polynomial skew and rotation coordinates */

#define MAX_BRACKET_DOUBLINGS 100

/* absolute part of the line minimization tolerance (ZEPS in
   Numerical Recipes); line positions are in units of the largest
   component of the search direction */

#define LINE_ZEPS 1e-10

/* objective values are clamped to this, the same barrier value
   the NFS norm functions return for invalid skew, so that NaN or
   infinity never reaches the comparisons in the line searches */

#define MAX_OBJECTIVE 1e200

/*-------------------------------------------------------------------------*/
static double clamp_objective(double f)
{
	/* written so that NaN fails both tests */

	if (!(f < MAX_OBJECTIVE))
		return MAX_OBJECTIVE;
	if (!(f > -MAX_OBJECTIVE))
		return -MAX_OBJECTIVE;
	return f;
}

/*-------------------------------------------------------------------------*/
static double evaluate(double *base, double dist, 
			double *search_dir, uint32 ndim,
			objective_func_d callback, void *extra)
{
	uint32 i;
	double curr_pt[MAX_VARS];

	for (i = 0; i < ndim; i++)
		curr_pt[i] = base[i] + dist * search_dir[i];

	return clamp_objective(callback(curr_pt, extra));
}

/*-------------------------------------------------------------------------*/
static void bracket_min(double *base, double *search_dir,
			double *a_out, double *b_out, double *c_out,
			double tol, double *fb_out, uint32 ndim, 
			objective_func_d callback, void *extra)
{
	double a = 0;
	double fa = evaluate(base, a, search_dir, ndim, callback, extra);
	double b = 1;
	double fb = evaluate(base, b, search_dir, ndim, callback, extra);
	double c;
	double fc; 
	double t;
	uint32 i;

	for (i = 0; fabs(fb - fa) < 10 * tol * fabs(fa); i++) {

		/* the function does not change along search_dir;
		   report a zero-width bracket at the base point,
		   which minimize_line treats as a zero step */

		if (i == MAX_BRACKET_DOUBLINGS) {
			*a_out = *b_out = *c_out = 0;
			*fb_out = fa;
			return;
		}
		b *= 2;
		fb = evaluate(base, b, search_dir, ndim, callback, extra);
	}

	if (fb > fa) {
		t = a; a = b; b = t;
		t = fa; fa = fb; fb = t;
	}
	c = b + PHI * (b - a);
	fc = evaluate(base, c, search_dir, ndim, callback, extra);

	while (fb > fc) {
		double r = (b - a) * (fb - fc);
		double q = (b - c) * (fb - fa);
		double u, max_u, fu;

		t = fabs(q - r);
		t = MAX(t, 1e-20);
		if (q - r < 0.0)
			t = -t;

		u = b - ((b - c) * q - (b - a) * r) / (2.0 * t);
		max_u = b + 100.0 * (c - b);

		if ((b - u) * (u - c) > 0.0) {
			fu = evaluate(base, u, search_dir, ndim, 
					callback, extra);

			if (fu < fc) {
				*a_out = b; *b_out = u; *c_out = c;
				*fb_out = fu;
				return;
			}
			else if (fu > fb) {
				*a_out = a; *b_out = b; *c_out = u;
				*fb_out = fb;
				return;
			}

			u = c + PHI * (c - b);
			fu = evaluate(base, u, search_dir, ndim,
					callback, extra);
		}
		else if ((c - u) * (u - max_u) > 0.0) {
			fu = evaluate(base, u, search_dir, ndim,
					callback, extra);

			if (fu < fc) {
				b = c; c = u; u = c + PHI * (c - b);
				fb = fc; 
				fc = fu; 
				fu = evaluate(base, u, search_dir, ndim,
						callback, extra);
			}
		}
		else if ((u - max_u) * (max_u - c) >= 0.0) {
			u = max_u;
			fu = evaluate(base, u, search_dir, ndim,
					callback, extra);
		}
		else {
			u = c + PHI * (c - b);
			fu = evaluate(base, u, search_dir, ndim,
					callback, extra);
		}

		a = b; b = c; c = u;
		fa = fb; fb = fc; fc = fu;
	}

	*a_out = a; *b_out = b; *c_out = c;
	*fb_out = fb;
}

/*-------------------------------------------------------------------------*/
static double minimize_line_core(double *base, double *search_dir,
			double a_in, double b_in, double c_in, 
			double fb_in, double tol, double *min_out, 
			uint32 ndim, int32 *status,
			objective_func_d callback, void *extra)
{
	int32 i;
	double a, b, x, w, v, u;
	double fx, fw, fv, fu;
	double e = 0.0;

	a = MIN(a_in, c_in);
	b = MAX(a_in, c_in);
	x = w = v = b_in;
	fx = fw = fv = fb_in;

	for (i = 0; i < 300; i++) {
		double xm = 0.5 * (a + b);
		double tol1 = tol * fabs(x) + LINE_ZEPS;
		double tol2 = 2.0 * tol1;
		double d = 0, etemp;

		if (fabs(x - xm) <= tol2 - 0.5 * (b - a)) {
			*min_out = x;
			return fx;
		}

		if (fabs(e) > tol1) {
			double r = (x - w) * (fx - fv);
			double q = (x - v) * (fx - fw);
			double p = (x - v) * q - (x - w) * r;
			
			q = 2.0 * (q - r);
			if (q > 0.0)
				p = -p;
			q = fabs(q);
			etemp = e;
			e = d;
			if (fabs(p) >= fabs(0.5 * q * etemp) ||
			    p <= q * (a - x) || p >= q * (b - x)) {
	
				e = b - x;
				if (x >= xm)
					e = a - x;				
				d = COMP_PHI * e;
			}
			else {
				d = p / q;
				u = x + d;
				if (u - a < tol2 || b - u < tol2)
					d = (xm >= x) ? tol1 : -tol1;
			}
		}
		else {
			e = (x >= xm) ? a - x : b - x;
			d = COMP_PHI * e;
		}

		if (fabs(d) < tol1)
			u = x + ((d >= 0) ? tol1 : -tol1);
		else
			u = x + d;
		fu = evaluate(base, u, search_dir, ndim, callback, extra);

		if (fu <= fx) {
			if (u >= x)
				a = x;
			else
				b = x;

			v = w; w = x; x = u;
			fv = fw; fw = fx; fx = fu;
		}
		else {
			if (u < x)
				a = u;
			else
				b = u;
			if (fu <= fw || w == x) {
				v = w; w = u;
				fv = fw; fw = fu;
			}
			else if (fu <= fv || v == x || v == w) {
				v = u;
				fv = fu;
			}
		}
	}

	printf(":"); // "too many line iterations\n");
	*min_out = x;
	*status = 1;
	return fx;
}

/*-------------------------------------------------------------------------*/
static double minimize_line(double *base, double *search_dir, 
				uint32 ndim, double ftol,
				int32 *status,
				objective_func_d callback,
				void *extra)
{
	uint32 i;
	double a;
	double b, fb;
	double c;
	double min_dist, fmin_dist;
	double max_dir;
	double normalized[MAX_VARS];
	double backup[MAX_VARS];

	for (i = 0; i < ndim; i++)
		backup[i] = base[i];

	max_dir = fabs(search_dir[0]);
	for (i = 1; i < ndim; i++)
		max_dir = MAX(max_dir, fabs(search_dir[i]));

	/* a zero search direction leaves nothing to minimize */

	if (max_dir == 0)
		return clamp_objective(callback(base, extra));

	for (i = 0; i < ndim; i++)
		normalized[i] = search_dir[i] / max_dir;

	bracket_min(base, normalized, &a, &b, &c, 
			ftol, &fb, ndim, callback, extra);
	fmin_dist = minimize_line_core(base, normalized, a, b, c, 
					fb, ftol, &min_dist, ndim,
					status, callback, extra);
	if (*status) {
		for (i = 0; i < ndim; i++)
			base[i] = backup[i];
	}
	else if (min_dist == 0) {

		/* the base point is already the line minimum; keep
		   the direction rather than replace it with a zero
		   step, so that Powell's direction set stays valid */

		for (i = 0; i < ndim; i++)
			search_dir[i] = normalized[i];
	}
	else {
		for (i = 0; i < ndim; i++) {
			search_dir[i] = normalized[i] * min_dist;
			base[i] += search_dir[i];
		}
	}

	return fmin_dist;
}

/*-------------------------------------------------------------------------*/
double minimize(double p[MAX_VARS], uint32 ndim, 
			double ftol, uint32 max_iter,
			objective_func_d callback, void *extra)
{
	uint32 i, j;
	double best_f, curr_f;
	double p_old[MAX_VARS], p_extrap[MAX_VARS], dir_extrap[MAX_VARS];
	double directions[MAX_VARS][MAX_VARS];
	int32 status = 0;

	memset(directions, 0, sizeof(directions));
	for (i = 0; i < ndim; i++) {
		p_old[i] = p[i];
		directions[i][i] = 1.0;
	}
	best_f = clamp_objective(callback(p, extra));

	if (ndim == 1) {
		curr_f = minimize_line(p, directions[0], ndim,
					MAX(ftol, 1e-7), &status,
					callback, extra);
		if (status)
			return best_f;
		return curr_f;
	}

	for (i = 0; i < max_iter; i++) {

		int32 ibig = 0;
		double del = 0.0;
		double start_f = best_f;

		for (j = 0; j < ndim; j++) {
			curr_f = minimize_line(p, directions[j], ndim,
					MAX(ftol, 1e-7), &status, 
					callback, extra);
			if (status)
				return best_f;

			if (best_f - curr_f > del) {
				ibig = j;
				del = best_f - curr_f;
			}
			best_f = curr_f;
		}

		if (2.0 * fabs(start_f - best_f) <= 
				ftol * (fabs(start_f) + fabs(best_f)) + 1e-20)
			return best_f;

		for (j = 0; j < ndim; j++) {
			p_extrap[j] = 2.0 * p[j] - p_old[j];
			dir_extrap[j] = p[j] - p_old[j];
			p_old[j] = p[j];
		}

		curr_f = clamp_objective(callback(p_extrap, extra));
		if (curr_f < start_f) {

			double t1 = start_f - best_f - del;
			double t2 = start_f - curr_f;
			double t = 2.0 * (start_f - 2.0 * best_f + curr_f) *
					t1 * t1 - del * t2 * t2;

			if (t < 0.0) {
				best_f = minimize_line(p, dir_extrap, ndim,
							MAX(ftol, 1e-7), &status, 
							callback, extra);
				if (status)
					return best_f;

				for (j = 0; j < ndim; j++) {
					directions[ibig][j] = 
						directions[ndim-1][j];
					directions[ndim-1][j] = 
						dir_extrap[j];
				}
			}
		}
	}

	return best_f;
}

/************** Newton's method in double precision *****************/
static uint32 
newton_line_search_d(min_data_d_t *m,
		double h0[MAX_VARS],
		double s[MAX_VARS],
		double jac[MAX_VARS][MAX_VARS],
		double *h0_norm)
{
	const double alpha = 1e-4;

	uint32 i, j;
	uint32 nv = m->num_vars;
	double k0, k1, k2;
	double g0, g1, g2;
	double k_min;
	double dot, sum;

	/* Let f(k) = H(x0 + k * s). We want to find k that
	   minimizes a 1D objective function g(k) = 1/2 * sum(g_i^2) 
	   for g_i(k) = H_i(x0+k*s).

	   Using k=1 is the standard Newton step, but if this
	   doesn't minimize f sufficiently then we can iteratively
	   choose a smaller k. If xk = x0 + k * dir, then
	   g(k) = 1/2 * H(xk)^T * H(xk) and grad(g) = J^T * H, 
	   where J is the input jacobian of H k=0 */

	/* start with grad(g(k)) at k=0 and verify that s is
	   a descent direction at x0, i.e. 
	   
	   dot(grad(g(0)), dir) < 0 */

	for (i = 0, dot = 0.0; i < nv; i++) {
		for (j = 0, sum = 0.0; j < nv; j++)
			sum += jac[j][i] * h0[j];
		dot += sum * s[i];
	}
	if (dot >= 0.0) {
		printf("not a descent direction\n");
		dot = -dot;
		for (i = 0; i < nv; i++)
			s[i] = -s[i];
	}

	/* set min step size */

	for (i = 0, k0 = 0.0; i < nv; i++) {
		double t = fabs(s[i]) / MAX(fabs(m->x[i]), 1.0);
		k0 = MAX(k0, t);
	}
	k_min = MIN(0.01, 1e-7 / k0);

	k0 = 1.0;  /* start with Newton step */
	g0 = 0.5 * (*h0_norm) * (*h0_norm);
	for (i = 0; i < 10; i++) {
		double x1[MAX_VARS];
		double h1[MAX_VARS];
		double h1_norm;

		if (k0 < k_min)
			break;

		/* evaluate H(x0 + k0 * s) and its value of g */

		for (j = 0; j < nv; j++)
			x1[j] = m->x[j] + k0 * s[j];
		h1_norm = m->f_eval(x1, h1, m->aux);
#if 1
		printf("k %lf norm %le\n", k0, h1_norm);
#endif
		g1 = 0.5 * h1_norm * h1_norm;

		/* check for sufficient decrease; on success
		   the new point and its H become current */

		if (g1 <= g0 + alpha * k0 * dot) {
			for (j = 0; j < nv; j++) {
				m->x[j] = x1[j];
				h0[j] = h1[j];
			}
			*h0_norm = h1_norm;
			return 1;
		}

		/* try smaller k1 = smaller k0 */

		if (i == 0) {
			/* first iteration has 3 numbers, grad(g(x0))
			   and two values of g; construct an interpolating
			   quadratic for g and compute the value of k
			   that minimizes it */

			k1 = -dot / (2.0 * (g1 - g0 - dot));
		}
		else {
			/* succeeding iterations have 4 numbers, the
			   above 3 plus g from iteration i-1. Construct
			   an interpolating cubic and minimize */

			double rhs1 = g1 - g0 - k0 * dot;
			double rhs2 = g2 - g0 - k2 * dot;
			double a = (rhs1 / (k0 * k0) - 
					rhs2 / (k2 * k2)) / (k0 - k2);
			double b = (-k2 * rhs1 / (k0 * k0) +
					k0 * rhs2 / (k2 * k2)) / (k0 - k2);
			if (a == 0.0)
				k1 = -dot / (2 * b);
			else {
				double disc = b * b - 3 * a * dot;
				if (disc < 0.0)
					k1 = 0.5 * k0;
				else if (b < 0.0)
					k1 = (-b + sqrt(disc)) / (3 * a);
				else
					k1 = -dot / (b + sqrt(disc));
			}
			k1 = MIN(k1, 0.5 * k0);
		}

		k2 = k0;
		g2 = g1;
		k0 = MAX(k1, 0.1 * k0);
	}

	return 0;
}

/*--------------------------------------------------------------------*/
static double
pow2_recip(double x)
{
	/* the power of 2 closest to 1/x, so that scaling by
	   it is exact */

	int e;

	if (x == 0.0)
		return 1.0;
	frexp(x, &e);
	return ldexp(1.0, 1 - e);
}

static void
equilibrate_d(double jac[MAX_VARS][MAX_VARS],
		double qr[MAX_VARS][MAX_VARS],
		double row_scale[MAX_VARS],
		double col_scale[MAX_VARS],
		uint32 n)
{
	/* the entries of the jacobian can vary by many orders
	   of magnitude, and the rank decisions in the QR
	   decomposition are relative to the largest column,
	   so a jacobian that is only badly scaled would
	   look rank-deficient. Compute qr = R * jac * C for
	   diagonal R and C that make the largest entry of
	   each row and column of qr close to 1. Then

	   jac * s = -h becomes qr * (C^-1 * s) = -R * h */

	uint32 i, j;

	for (i = 0; i < n; i++) {
		double maxval = 0.0;
		for (j = 0; j < n; j++)
			maxval = MAX(maxval, fabs(jac[i][j]));
		row_scale[i] = pow2_recip(maxval);
	}

	for (j = 0; j < n; j++) {
		double maxval = 0.0;
		for (i = 0; i < n; i++)
			maxval = MAX(maxval, fabs(jac[i][j] * row_scale[i]));
		col_scale[j] = pow2_recip(maxval);
	}

	for (i = 0; i < n; i++) {
		for (j = 0; j < n; j++)
			qr[i][j] = jac[i][j] * row_scale[i] * col_scale[j];
	}
}

/*--------------------------------------------------------------------*/
uint32 
minimize_newton_d(min_data_d_t * data,
		double ftol, uint32 max_iter)
{
	uint32 i, iter;
	uint32 nv = data->num_vars;
	double cond0 = 1.0;
	double h_norm0;
	double h_norm;
	double h[MAX_VARS]; 
	uint32 success = 1;
	double s_norm = 1e100;
	double s_norm_old = 1e100;

	const double x_eps = 1e-12;

	/* the line search updates h and h_norm along with x,
	   so H only has to be computed here for the start point */

	h_norm0 = h_norm = data->f_eval(data->x, h, data->aux);

	for (iter = 0; success && iter < max_iter; iter++) {

		uint32 rank, max_rank;
		double x_norm;
		double hneg[MAX_VARS]; 
		double s[MAX_VARS];
		double jac[MAX_VARS][MAX_VARS];
		double qr[MAX_VARS][MAX_VARS];
		double rdiag[MAX_VARS];
		double cond[MAX_VARS];
		double row_scale[MAX_VARS];
		double col_scale[MAX_VARS];
		uint32 permute[MAX_VARS];

		for (i = 0, x_norm = 0.0; i < nv; i++)
			x_norm += data->x[i] * data->x[i];
		x_norm = sqrt(x_norm);

		/* compute, scale and decompose the jacobian, keeping 
		   the original for the line search; save the initial
		   worst-case condition number */

		data->jac_eval(data->x, jac, data->aux);
		equilibrate_d(jac, qr, row_scale, col_scale, nv);
		rank = rrqr_decomp_d(qr, rdiag, permute, cond, nv, nv);
		if (iter == 0 && rank > 0)
			cond0 = cond[rank - 1];

		/* as we approach an optimum, an ill-conditioned 
		   jacobian is possible. If the condition number 
		   is large and rising compared to the initial 
		   condition number, use a reduced-rank approximation 
		   of the jacobian to compute the newton direction.
		   The threshold is lower than in the multiple 
		   precision version, since double precision runs 
		   out of digits sooner */

		max_rank = rank;
		while (iter > 1 && max_rank > 1 && 
		       cond[max_rank - 1] > 1e8 && 
		       cond[max_rank - 1] > 1e4 * cond0) {
			max_rank--;
		}

		/* iteration can stop if the relative magnitude 
		   of H is near zero when past two iterations. 
		   It also has to stop when the Newton correction 
		   becomes too small */
#if 1
		printf("newt %u hnorm %.6le snorm %.6le "
			"cond %.3le rank %u\n", 
			iter, h_norm, s_norm, 
			rank > 0 ? cond[rank - 1] : 0.0, max_rank);
#endif
		if (iter > 1 &&
		    (h_norm < ftol * h_norm0 || 
		     s_norm < x_eps * x_norm ||
		     s_norm < 1e-10 * s_norm_old))
			break;

		/* compute next Newton direction and its norm */

		for (i = 0; i < nv; i++)
			hneg[i] = -h[i] * row_scale[i];
		rrqr_solve_d(qr, rdiag, permute, s, hneg, 
				nv, nv, max_rank);
		for (i = 0; i < nv; i++)
			s[i] *= col_scale[i];

		s_norm_old = s_norm;
		for (i = 0, s_norm = 0.0; i < nv; i++)
			s_norm += s[i] * s[i];
		s_norm = sqrt(s_norm);

		/* perform backtracking line search (updates 
		   x, h, h_norm) */

		success = newton_line_search_d(data, h, s, jac, &h_norm);
	}

	return success;
}
