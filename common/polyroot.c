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

#include <polyroot.h>

/* This rootfinder uses a simplified version of the all-complex
   Jenkins-Traub algorithm, then switches to Newton's method
   in extended precision to polish the roots that are found. In
   practice we cannot use only Newton's method, because this
   behaves essentially randomly unless given a very good initial
   root approximation. Jenkins-Traub is much more complex, and 
   converges just about unconditionally.

   The J-T code was kindly converted by Brian Gladman from the
   awful Fortran code of Algorithm 419 from comm. acm, vol. 15, 
   no. 0. I've removed a lot of the gold-plating of the full 
   implementation that is unlikely to be necessary for NFS 
   polynomials, and converted the paired-array-of-doubles code
   to much simpler array-of-complex code */

/* Jenkins-Traub rootfinder */

typedef struct {
	double r, i;
} complex_t;

static const double are = DBL_EPSILON;
static const double mre = 2.0 * M_SQRT2 * DBL_EPSILON;
static const complex_t czero = { 0, 0 };

typedef struct {
	complex_t poly[MAX_ROOTFINDER_DEGREE + 1]; 
	complex_t poly_aux[MAX_ROOTFINDER_DEGREE + 1];
	complex_t hpoly[MAX_ROOTFINDER_DEGREE + 1]; 
	complex_t hpoly_aux[MAX_ROOTFINDER_DEGREE + 1];

	complex_t angle, angle_inc;
	uint32 hpoly_root_found;
	uint32 degree;
} jt_t;

/*-----------------------------------------------------------------------*/
static complex_t complex(double re, double im) {

	complex_t res;

	res.r = re;
	res.i = im;
	return res;
}

static complex_t cadd(complex_t x, complex_t y) {
	return complex(x.r + y.r, x.i + y.i);
}

static complex_t cneg(complex_t x) {
	return complex(-x.r, -x.i);
}

static complex_t cscale(double a, complex_t b) {
	return complex(a * b.r, a * b.i);
}

static complex_t cmul(complex_t a, complex_t b) {
	return complex(a.r * b.r - a.i * b.i, 
			a.r * b.i + a.i * b.r);
}

static complex_t cmac(complex_t a, complex_t x, complex_t b) {
	return complex(a.r * x.r - a.i * x.i + b.r,
		       a.r * x.i + a.i * x.r + b.i);
}

static double cmod(complex_t x) {

	/* modulus of a complex number avoiding overflow */

	double re = fabs(x.r); 
	double im = fabs(x.i); 

	if (re == im)
		return re * M_SQRT2;

	if (re < im) {
		double t = re / im;
		return im * sqrt(1.0 + t * t);
	}
	else {
		double t = im / re;
		return re * sqrt(1.0 + t * t);
	}
}

static complex_t cdiv(complex_t x, complex_t y) {

	/* complex division avoiding overflow */

	double zr, zi;
	double xr = x.r;
	double xi = x.i;
	double yr = y.r;
	double yi = y.i;

	if (yr == 0 && yi == 0) {
		zr = zi = DBL_MAX;
	}
	else if (fabs(yr) < fabs(yi)) {
		double u = yr / yi;
		double v = yi + u * yr;

		zr = (xr * u + xi) / v;
		zi = (xi * u - xr) / v;
	}
	else {
		double u = yi / yr;
		double v = yr + u * yi;

		zr = (xr + xi * u) / v;
		zi = (xi - xr * u) / v;
	}

	return complex(zr, zi);
}

/*-----------------------------------------------------------------------*/
static double cauchy_bound(uint32 n, const complex_t p[]) {

	/* computes a lower bound on the moduli of the zeros of a
	   polynomial p(x). norms(x) is a polynomial whose i_th coefficient
	   is the modulus of the i_th coeffcient of p(x) but
	   whose constant term is negative. The lower bound is the 
	   (unique) positive root x of norms(x) */

	double x, xmax, f, dx, df;
	double norms[MAX_ROOTFINDER_DEGREE + 1];
	uint32 i;

	for (i = 0; i < n; i++)
		norms[i] = cmod(p[i]);
	norms[i] = -cmod(p[i]);

	/* compute upper estimate of bound: assume all the
	   middle terms of norms(x) are zero */

	xmax = exp((log(-norms[n]) - log(norms[0])) / (double) n);

	/* if ignoring the nonlinear terms of norms(x) produces
	   a smaller root, use that instead */

	if (norms[n - 1] != 0.0) {
		x = -norms[n] / norms[n - 1];
		xmax = MIN(x, xmax);
	}

	/* chop the interval (0, x) until until x is about
	   to make norms(x) change sign */

	do {
		x = xmax;
		xmax = 0.1 * x;

		f = norms[0];
		for (i = 1; i <= n; i++)
			f = f * xmax + norms[i];
	} while (f > 0.0);

	/* do newton iteration until x converges to two decimal places */

	dx = x;
	while (fabs(dx / x) > 0.005) {
		df = 0;
		f = norms[0];
		for (i = 1; i <= n; i++) {
			df = df * x + f;
			f = f * x + norms[i];
		}
		dx = f / df;
		x -= dx;
	}

	return x;
}

/*-----------------------------------------------------------------------*/
static complex_t poly_val(uint32 n, complex_t s, 
			const complex_t p[], complex_t q[]) {

	/* evaluates a polynomial p at s by the horner 
	   recurrence, placing the partial sums in q and 
	   returning the computed value */

	complex_t pv;
	uint32 i;

	pv = q[0] = p[0];
	for (i = 1; i <= n; i++)
		pv = q[i] = cmac(pv, s, p[i]);

	return pv;
}

/*-----------------------------------------------------------------------*/
static void next_hpoly(complex_t correction, jt_t * w) {

	/* calculates the next shifted h polynomial */

	uint32 i;
	complex_t *poly_aux = w->poly_aux;
	complex_t *hpoly_aux = w->hpoly_aux;
	complex_t *hpoly = w->hpoly;

	if (w->hpoly_root_found == 0) {
		hpoly[0] = poly_aux[0];
		for (i = 1; i < w->degree; i++) {
			hpoly[i] = cmac(hpoly_aux[i - 1], correction, 
						poly_aux[i]);
		}
	}
	else {
		/* we are essentially at a root of h(x); remove 
		   it by deflating the polynomial. Calling code 
		   always expects h(x) to have the same degree, 
		   so the high-order coefficient becomes zero */

		hpoly[0] = czero;
		for (i = 1; i < w->degree; i++)
			hpoly[i] = hpoly_aux[i - 1];
	}
}

/*-----------------------------------------------------------------------*/
static complex_t next_correction(complex_t pval, complex_t curr_root,
				jt_t * w) {

	/* computes -pval / hpoly(curr_root)
	   sets flag to true if hval is essentially zero. */

	complex_t *hpoly = w->hpoly;
	complex_t *hpoly_aux = w->hpoly_aux;
	complex_t hval = poly_val(w->degree - 1, curr_root, hpoly, hpoly_aux);

	if (cmod(hval) <= 10.0 * DBL_EPSILON * cmod(hpoly[w->degree - 1])) {
		w->hpoly_root_found = 1;
		return czero;
	}
	else {
		w->hpoly_root_found = 0;
		return cdiv(cneg(pval), hval);
	}
}

/*-----------------------------------------------------------------------*/
#define STAGE3_ITER 10

static uint32 stage3(complex_t *root, jt_t *w) {

	/* carries out the third stage iteration,
	   returns 1 if iteration converges */

	double mp, ms, tp;
	uint32 i, j;
	complex_t pval;
	complex_t correction;
	complex_t curr_root = *root;
	complex_t *poly = w->poly;
	complex_t *poly_aux = w->poly_aux;

	for (i = 0; i < STAGE3_ITER; i++) {

		/* evaluate poly at current root value */

		pval = poly_val(w->degree, curr_root, poly, poly_aux);

		/* calculate bound on the error in evaluating the polynomial 
		   by the horner recurrence */

		mp = cmod(pval);
		ms = cmod(curr_root);
		tp = cmod(poly_aux[0]) * mre / (DBL_EPSILON + mre);
		for (j = 0; j <= w->degree; j++)
			tp = tp * ms + cmod(poly_aux[j]);
		tp = tp * (DBL_EPSILON + mre) - mp * mre;

		if (mp <= 20.0 * tp) {
			/* polynomial value is smaller in value 
			   than a bound on the error in evaluating p, 
			   terminate the iteration */
			*root = curr_root;
			return 1;
		}

		/* calculate next h polynomial */

		correction = next_correction(pval, curr_root, w);
		next_hpoly(correction, w);

		/* use the next h polynomial to calculate the next
		   root estimate, using the current root estimate */

		correction = next_correction(pval, curr_root, w);
		curr_root = cadd(curr_root, correction);
	}

	return 0;
}

/*-----------------------------------------------------------------------*/
static uint32 stage2(uint32 stage2_iter, complex_t *root, jt_t *w) {

	uint32 i;
	complex_t curr_root;
	complex_t correction;
	complex_t pval;

	/* calculate first correction */

	curr_root = *root;
	pval = poly_val(w->degree, curr_root, w->poly, w->poly_aux);
	correction = next_correction(pval, curr_root, w);

	for (i = 0; i < stage2_iter; i++) {

		/* compute next h polynomial and new correction;
		   note that the fixed-shift iteration never changes
		   the value of curr_root, only the h polynomial */

		next_hpoly(correction, w);
		correction = next_correction(pval, curr_root, w);

		if (w->hpoly_root_found == 1)
			break;
	}

	/* attempt stage 3 with the final h polynomial and
	   final correction */

	*root = cadd(curr_root, correction);
	return stage3(root, w);
}

/*-----------------------------------------------------------------------*/
#define STAGE1_ITER 5

static void stage1(uint32 n, complex_t p[], complex_t h[]) {

	uint32 i, j;

	/* the initial h polynomial is a scaled version of the
	   derivative of the input polynomial p(x) */

	for (i = 0; i < n; i++)
		h[i] = cscale((double) (n - i) / n, p[i]);

	/* compute a series of no-shift h polynomials */

	for (i = 0; i < STAGE1_ITER; i++) {

		/* if the constant term is essentially zero, 
		   shift the h coefficients */

		if (cmod(h[n-1]) <= 10.0 * DBL_EPSILON * cmod(p[n-1])) {

			for (j = n - 1; j; j--)
				h[j] = h[j-1];
			h[j] = czero;
		}
		else {

			complex_t tmp = cdiv(cneg(p[n]), h[n-1]);
			for (j = n - 1; j; j--)
				h[j] = cmac(h[j-1], tmp, p[j]);
			h[j] = p[0];
		}
	}
}

/*-----------------------------------------------------------------------*/
static int find_one_root(complex_t *root, jt_t *w) {

	uint32 i, j, k;
	double bound;
	complex_t hpoly_start[MAX_ROOTFINDER_DEGREE + 1];

	/* find linear roots immediately */

	if (w->degree <= 1) {
		*root = cdiv(cneg(w->poly[1]), w->poly[0]);
		return 1;
	}

	/* calculate a lower bound on the modulus of the zeros */

	bound = cauchy_bound(w->degree, w->poly);

	/* stage 1 sets up the initial h polynomial only */

	stage1(w->degree, w->poly, hpoly_start);

	/* try the fixed-shift sequence twice */

	for (i = 0; i < 2; i++) {

		/* inner loop to select a shift */

		for (j = 1; j < 10; j++) {

			/* start point is chosen with modulus 'bound'
			   and a pseudo-random angle. In practice
			   we don't want to repeat previous work,
			   so the starting angle is rotated a fixed 
			   amount (94 degrees) from the previous 
			   start point */

			w->angle = cmul(w->angle, w->angle_inc);
			*root = cscale(bound, w->angle);

			/* do the second stage, with a varying
			   number of iterations.
			   
			   Note that every starting point uses the same
			   h polynomial. This is a change from all other
			   cpoly() versions, including the original 1972 
			   fortran, which uses a global h array that is
			   not reinitialized when a new start point is
			   chosen (I think erroneously) */

			for (k = 0; k < w->degree; k++)
				w->hpoly[k] = hpoly_start[k];

			if (stage2(10 * j, root, w) == 1)
				return 1;
		}
	}

	return 0;
}

/*-----------------------------------------------------------------------*/
/* closed-form roots for degree 2 to 4. Everything is done in complex
   arithmetic, which avoids case analysis on the signs of discriminants
   and also covers complex coefficients. Each formula is arranged to 
   avoid cancellation where that is easy, and the roots are then 
   refined together by a few iterations of Aberth's method. If any 
   root still has a large backward error, Jenkins-Traub is used */

static complex_t complex_sqrt(complex_t z) {

	/* principal square root */

	double r = cmod(z);
	double t;

	if (r == 0.0)
		return czero;

	if (z.r >= 0) {
		t = sqrt(0.5 * (r + z.r));
		return complex(t, 0.5 * z.i / t);
	}
	else {
		t = sqrt(0.5 * (r - z.r));
		return complex(0.5 * fabs(z.i) / t, (z.i < 0) ? -t : t);
	}
}

static complex_t complex_cbrt(complex_t z) {

	/* principal cube root */

	double r = cmod(z);
	double a;

	if (r == 0.0)
		return czero;

	r = cbrt(r);
	a = atan2(z.i, z.r) / 3;
	return complex(r * cos(a), r * sin(a));
}

static complex_t csub(complex_t x, complex_t y) {
	return complex(x.r - y.r, x.i - y.i);
}

static void solve_quadratic(complex_t a, complex_t b, complex_t c,
				complex_t roots[2]) {

	/* roots of a*x^2 + b*x + c, a != 0 */

	complex_t s = complex_sqrt(csub(cmul(b, b), cscale(4.0, cmul(a, c))));
	complex_t q;

	/* q = -(b + s)/2 with the sign of s that 
	   makes |q| largest */

	if (b.r * s.r + b.i * s.i < 0)
		s = cneg(s);
	q = cscale(-0.5, cadd(b, s));

	if (q.r == 0.0 && q.i == 0.0) {
		/* then b = 0 and c = 0 */
		roots[0] = roots[1] = czero;
		return;
	}
	roots[0] = cdiv(q, a);
	roots[1] = cdiv(c, q);
}

static void solve_cubic(complex_t a, complex_t b, complex_t c,
			complex_t roots[3]) {

	/* roots of x^3 + a*x^2 + b*x + c by Cardano's formula 
	   on the depressed cubic y^3 + p*y + q, x = y - a/3 */

	const complex_t w = { -0.5, 0.86602540378443864676 };
	const complex_t w2 = { -0.5, -0.86602540378443864676 };
	complex_t a3 = cscale(1.0 / 3, a);
	complex_t p = csub(b, cmul(a, a3));
	complex_t q = cadd(csub(cscale(2.0, cmul(a3, cmul(a3, a3))),
				cmul(a3, b)), c);
	complex_t p3 = cscale(1.0 / 3, p);
	complex_t hq = cscale(0.5, q);
	complex_t s, u3, u, v;

	/* u^3 = -q/2 + sqrt((q/2)^2 + (p/3)^3), with the
	   sign of the square root that makes |u^3| largest */

	s = complex_sqrt(cadd(cmul(hq, hq), cmul(p3, cmul(p3, p3))));
	if (hq.r * s.r + hq.i * s.i > 0)
		s = cneg(s);
	u3 = csub(s, hq);
	u = complex_cbrt(u3);

	if (u.r == 0.0 && u.i == 0.0) {
		/* then p = q = 0: a triple root */
		roots[0] = roots[1] = roots[2] = cneg(a3);
		return;
	}

	/* the other cube root satisfies u * v = -p/3 */

	v = cdiv(cneg(p3), u);
	roots[0] = csub(cadd(u, v), a3);
	roots[1] = csub(cadd(cmul(w, u), cmul(w2, v)), a3);
	roots[2] = csub(cadd(cmul(w2, u), cmul(w, v)), a3);
}

static void solve_quartic(complex_t a, complex_t b, complex_t c,
			complex_t d, complex_t roots[4]) {

	/* roots of x^4 + a*x^3 + b*x^2 + c*x + d by Ferrari's
	   method on the depressed quartic y^4 + p*y^2 + q*y + r,
	   x = y - a/4. For a root m of the resolvent cubic 
	   8m^3 + 8p*m^2 + (2p^2 - 8r)*m - q^2, the quartic is
	   (y^2 + p/2 + m)^2 - (s*y - q/(2s))^2 with s^2 = 2m */

	uint32 i;
	complex_t a4 = cscale(0.25, a);
	complex_t a2 = cmul(a4, a4);
	complex_t p, q, r, s, m, h, t;
	complex_t res[3];

	p = csub(b, cscale(6.0, a2));
	q = cadd(csub(c, cscale(2.0, cmul(a4, b))), 
			cscale(8.0, cmul(a4, a2)));
	r = cadd(csub(cadd(d, cmul(a2, b)), cmul(a4, c)),
			cscale(-3.0, cmul(a2, a2)));

	/* the resolvent cubic, made monic; use its root of 
	   largest modulus, which is nonzero unless q = 0 */

	solve_cubic(p, csub(cscale(0.25, cmul(p, p)), r),
			cscale(-0.125, cmul(q, q)), res);
	m = res[0];
	for (i = 1; i < 3; i++) {
		if (cmod(res[i]) > cmod(m))
			m = res[i];
	}

	s = complex_sqrt(cscale(2.0, m));
	h = cadd(cscale(0.5, p), m);

	if (cmod(s) == 0.0) {
		/* biquadratic: y^2 is a root of z^2 + p*z + r */

		solve_quadratic(complex(1, 0), p, r, res);
		roots[0] = csub(complex_sqrt(res[0]), a4);
		roots[1] = csub(cneg(complex_sqrt(res[0])), a4);
		roots[2] = csub(complex_sqrt(res[1]), a4);
		roots[3] = csub(cneg(complex_sqrt(res[1])), a4);
		return;
	}

	t = cdiv(q, cscale(2.0, s));
	solve_quadratic(complex(1, 0), cneg(s), cadd(h, t), roots);
	solve_quadratic(complex(1, 0), s, csub(h, t), roots + 2);
	for (i = 0; i < 4; i++)
		roots[i] = csub(roots[i], a4);
}

static void aberth_refine(complex_t c[], uint32 degree, 
			complex_t roots[]) {

	/* refine all the roots of the polynomial c[0] (leading) 
	   to c[degree] together with Aberth's method, which keeps
	   them apart and also repairs a poor starting root; it 
	   converges cubically from good starting points, and 
	   linearly near multiple roots. Convergence is tested for 
	   each root separately, since the roots can differ in size 
	   by many orders of magnitude */

	uint32 i, j, k;

	for (k = 0; k < 50; k++) {
		uint32 converged = 1;

		for (i = 0; i < degree; i++) {
			complex_t f = c[0];
			complex_t df = czero;
			complex_t sum = czero;
			complex_t n, w;

			for (j = 1; j <= degree; j++) {
				df = cmac(df, roots[i], f);
				f = cmac(f, roots[i], c[j]);
			}
			if (cmod(f) == 0.0 || cmod(df) == 0.0)
				continue;

			for (j = 0; j < degree; j++) {
				complex_t d = csub(roots[i], roots[j]);
				if (j != i && cmod(d) > 0)
					sum = cadd(sum, cdiv(complex(1, 0), d));
			}

			/* the Aberth correction, or the Newton correction
			   if that would divide by zero or overflow */

			n = cdiv(f, df);
			w = csub(complex(1, 0), cmul(n, sum));
			if (cmod(w) > 0)
				w = cdiv(n, w);
			if (!(cmod(w) <= DBL_MAX))
				w = n;
			if (!(cmod(w) <= DBL_MAX))
				continue;
			roots[i] = csub(roots[i], w);
			if (cmod(w) > 4 * DBL_EPSILON * cmod(roots[i]))
				converged = 0;
		}
		if (converged)
			break;
	}
}

static uint32 roots_accurate(complex_t c[], uint32 degree, 
			complex_t roots[]) {

	/* nonzero if each root has a small backward error, 
	   |f(z)| relative to sum |c[i]| |z|^i */

	uint32 i, j;

	for (i = 0; i < degree; i++) {
		complex_t f = c[0];
		double scale = cmod(c[0]), m = cmod(roots[i]);

		for (j = 1; j <= degree; j++) {
			f = cmac(f, roots[i], c[j]);
			scale = scale * m + cmod(c[j]);
		}
		if (!(cmod(f) <= 1e-12 * scale))
			return 0;
	}
	return 1;
}

static uint32 solve_small(complex_t poly[], uint32 degree, 
			complex_t roots[]) {

	/* roots of the polynomial of degree 1 to 4 whose 
	   coefficients are poly[0] (leading) to poly[degree].
	   Returns 0 if the roots fail the final accuracy check,
	   so the caller can use the general method instead */

	uint32 i, big;
	int32 e, emax = INT_MIN;
	double sigma;
	complex_t c[5], q[5];

	if (degree == 1) {
		roots[0] = cneg(cdiv(poly[1], poly[0]));
		return 1;
	}

	/* make the polynomial monic in x = sigma * z, with sigma a
	   power of 2 that makes the largest |c[i]|^(1/i) about 1;
	   this avoids overflow in the formulas below */

	c[0] = complex(1, 0);
	for (i = 1; i <= degree; i++) {
		c[i] = cdiv(poly[i], poly[0]);
		if (cmod(c[i]) > 0) {
			frexp(cmod(c[i]), &e);
			emax = MAX(emax, (e + (int32)i - 1) / (int32)i);
		}
	}
	if (emax == INT_MIN)
		emax = 0;
	sigma = ldexp(1.0, emax);
	for (i = 1; i <= degree; i++)
		c[i] = cscale(ldexp(1.0, -emax * (int32)i), c[i]);

	switch (degree) {
	case 2:
		solve_quadratic(c[0], c[1], c[2], roots);
		break;
	case 3:
		solve_cubic(c[1], c[2], c[3], roots);
		break;
	case 4:
		solve_quartic(c[1], c[2], c[3], c[4], roots);
		break;
	}
	aberth_refine(c, degree, roots);

	if (!roots_accurate(c, degree, roots)) {

		/* the closed forms lose the small roots when the 
		   roots differ in size by many orders of magnitude,
		   but the largest root is still accurate. Divide 
		   it out, solve the quotient, and refine all the 
		   roots again. Removing the largest root is stable 
		   when the division starts from the constant term:
		   with p(z) = (z - r) * Q(z), Q's coefficients in
		   increasing order are Q_0 = -p_0 / r and 
		   Q_k = (Q_(k-1) - p_k) / r */

		for (i = 1, big = 0; i < degree; i++) {
			if (cmod(roots[i]) > cmod(roots[big]))
				big = i;
		}
		if (!(cmod(roots[big]) > 0 && cmod(roots[big]) <= DBL_MAX))
			return 0;

		roots[0] = roots[big];
		q[degree - 1] = cneg(cdiv(c[degree], roots[0]));
		for (i = degree - 1; i; i--) {
			q[i - 1] = cdiv(csub(q[i], c[i]), roots[0]);
		}

		if (!solve_small(q, degree - 1, roots + 1))
			return 0;

		aberth_refine(c, degree, roots);
		if (!roots_accurate(c, degree, roots))
			return 0;
	}

	for (i = 0; i < degree; i++)
		roots[i] = cscale(sigma, roots[i]);
	return 1;
}

/*-----------------------------------------------------------------------*/
static uint32 jenkins_traub(complex_t poly[], 
			uint32 degree, complex_t roots[]) {

	/* main Jenkins-Traub driver; returns number 
	   of roots found */

	uint32 i; 
	uint32 roots_found;
	jt_t w;

	/* remove any zeros at the origin */

	for (i = degree, roots_found = 0; i; i--, roots_found++) {
		if (poly[i].r != 0.0 || poly[i].i != 0.0)
			break;

		roots[roots_found] = czero;
	}
	w.degree = i;

	/* low degrees have closed-form solutions */

	if (w.degree >= 2 && w.degree <= 4 &&
			solve_small(poly, w.degree, roots + roots_found)) {
		return degree;
	}

	/* initialize */

	for (i = 0; i <= w.degree; i++)
		w.poly[i] = poly[i];

	w.angle = complex(M_SQRT1_2, -M_SQRT1_2);
	w.angle_inc = complex(cos(94 * M_PI / 180), 
			   sin(94 * M_PI / 180));

	/* loop to find roots */

	for (; roots_found < degree; roots_found++) {

		if (find_one_root(roots + roots_found, &w) == 0)
			break;

		/* deflate the polynomial */

		(w.degree)--;
		for (i = 0; i <= w.degree; i++)
			w.poly[i] = w.poly_aux[i];
	}

	return roots_found;
}

/*------------------------------------------------------------------*/
#define NEWTON_ITER 10

static uint32 polish_root(dd_complex_t *poly, uint32 degree,
			dd_complex_t x, dd_complex_t *root,
			double eps) {

	uint32 i = 0;
	double eps2 = eps * eps;

	for (i = 0; i < NEWTON_ITER; i++) {

		uint32 j = degree;
		dd_complex_t f = poly[j];
		dd_complex_t df = cplx_set_d(0.0, 0.0);
		dd_complex_t dx;
		dd_t abs_x, abs_dx;

		for (j--; (int32)j >= 0; j--) {
			df = cplx_add(cplx_mul(df, x), f);
			f = cplx_add(cplx_mul(f, x), poly[j]);
		}
		dx = cplx_div(f, df);
		x = cplx_sub(x, dx);

		abs_x = dd_add_dd(dd_mul_dd(x.r, x.r),
				  dd_mul_dd(x.i, x.i));
		abs_dx = dd_add_dd(dd_mul_dd(dx.r, dx.r),
				  dd_mul_dd(dx.i, dx.i));

		if (dd_cmp_dd(abs_dx, dd_mul_d(abs_x, eps2)) <= 0)
			break;
	}

	*root = x;
	return 0;
}

/*------------------------------------------------------------------*/
uint32 find_poly_roots(dd_t *poly, uint32 degree, dd_complex_t *roots) {

	uint32 i;
	dd_complex_t ddcoeffs[MAX_ROOTFINDER_DEGREE + 1];
	complex_t dcoeffs[MAX_ROOTFINDER_DEGREE + 1];
	complex_t droots[MAX_ROOTFINDER_DEGREE + 1];

	if (degree == 1) {
		roots[0].r = dd_div_dd(dd_neg(poly[0]), poly[1]);
		roots[0].i = dd_set_d(0.0);
		return 0;
	}

	for (i = 0; i <= degree; i++) {
		ddcoeffs[i].r = poly[i];
		ddcoeffs[i].i = dd_set_d(0.0);
		dcoeffs[degree - i] = complex(poly[i].hi, 0.0);
	}

	/* find the roots to a relative error close to the
	   double-precision limit */

	if (jenkins_traub(dcoeffs, degree, droots) != degree)
		return 1;

	/* polish each root */

	for (i = 0; i < degree; i++) {

		if (polish_root(ddcoeffs, degree,
				cplx_set_d(droots[i].r, droots[i].i),
				roots + i, 1e-30) != 0)
			return 2;

		/* change roots with very small imaginary part to
		   be explicitly real roots */

		if (dd_cmp_dd(dd_fabs(roots[i].i),
			      dd_mul_d(dd_fabs(roots[i].r), 1e-30)) <= 0) {
			roots[i].i = dd_set_d(0.0);
		}
	}

	return 0;
}

/*------------------------------------------------------------------*/
uint32 find_poly_roots_d(double *poly, uint32 degree,
			double *re, double *im) {

	/* like find_poly_roots but entirely in double precision,
	   without polishing the roots; for callers that only
	   need the roots to (nearly) double precision. The real
	   and imaginary parts of the roots go to re[] and im[] */

	uint32 i;
	complex_t dcoeffs[MAX_ROOTFINDER_DEGREE + 1];
	complex_t droots[MAX_ROOTFINDER_DEGREE + 1];

	if (degree == 1) {
		re[0] = -poly[0] / poly[1];
		im[0] = 0.0;
		return 0;
	}

	for (i = 0; i <= degree; i++)
		dcoeffs[degree - i] = complex(poly[i], 0.0);

	if (jenkins_traub(dcoeffs, degree, droots) != degree)
		return 1;

	for (i = 0; i < degree; i++) {
		re[i] = droots[i].r;
		im[i] = droots[i].i;
	}
	return 0;
}
