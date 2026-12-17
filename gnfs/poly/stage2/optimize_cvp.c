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

/* Size optimization of the low rotation coefficients of a degree 4,
   5 or 6 polynomial pair, as a closest vector problem.

   With s the skew and d the degree, the L2 norm of a polynomial
   a(x) is

   	F(a, s) = sum_ij W_ij a_i a_j s^(i+j-d) = v' W v

   with v_i = a_i * s^(i-d/2), where W are the weights of the
   radial L2 norm (ifs_radial). Rotating by 
   (c0 + c1*x + ... + c_{d-4}*x^(d-4)) * g(x) adds M*c to v, where
   column k of M is x^k * g in the same scaling, so there are d-3
   rotation coefficients: c0..c2 for degree 6, c0..c1 for degree 5
   and only c0 for degree 4. If W is Cholesky decomposed as L'L, 
   then F(a,s) becomes

        (v + M*c)' * L'*L * (v + M*c)
	= (L * (v + M*c))' * (L * (v + M*c))
	= |L*v + L*M*c|
   
   For real-valued c this is a least squares problem; when c is 
   integer-valued then min |L*M*c + L*v| is the closest vector 
   problem over the lattice spanned by L*M. For degree 4 this 
   is one dimensional and has a direct solution (optimize_cvp_deg4); 
   the rest of this comment is about degrees 5 and 6.

   The continuous solution comes from a column-pivoted Householder
   QR of L*M (rrqr_decomp_d), in double precision. Since the rotation 
   can be huge (if the low coefficients of a(x) have not been reduced), 
   the solution is rounded and applied exactly, and the least squares 
   problem is solved again on the exact residual until the correction 
   is small; this iterative refinement makes a preliminary greedy 
   reduction unnecessary. Integer candidates near the final solution 
   come from nearest-plane rounding in the pivoted order, trying the 
   two neighbors of the rounded value for the last two pivot columns, 
   where R is smallest and rounding is least decisive. Each candidate 
   is scored exactly at its own optimal skew.

   The skew at which the lattice is reduced matters a great deal;
   simply alternating between the rotation and the skew moves the
   skew only a few percent per step when the starting skew is far
   from optimal. So the skew used for the reduction is optimized
   first, as a one-dimensional search in log(skew), and only then
   does the alternation finish the job */

/* the problem has degree+1 rows and degree-3 columns; the 
   least squares matrices use the common routines, which are
   dimensioned by MAX_VARS */

#define CVP_MAX_DEGREE 6
#define CVP_MAX_COLS (CVP_MAX_DEGREE - 3)

#if CVP_MAX_DEGREE + 1 > MAX_VARS
#error "CVP matrix dimensions exceed MAX_VARS"
#endif

/* corrections at least this large are applied and the
   least squares problem is solved again */

#define CVP_REFINE_BOUND 1048576.0

#define CVP_MAX_REFINE 10

/* the skew at which the lattice is reduced is searched over,
   in steps of CVP_WALK_STEP in log(skew), at most CVP_WALK_RANGE
   in either direction; a walk stops after a factor of e in skew
   without improvement. A few rounds of alternating between the
   rotation and the skew finish the job; rounds stop when the
   norm improves by less than CVP_ROUND_TOL (relative) */

#define CVP_WALK_STEP 0.5
#define CVP_WALK_RANGE 30.0
#define CVP_ROUND_TOL 1e-6
#define CVP_MAX_ROUNDS 20

/* the weights W of the radial L2 norm (ifs_radial), as
   symmetric matrices; the coefficient of a_i*a_j in the norm
   is 2*W_ij for i != j. The tables are MAX_VARS wide to match
   the other matrices; the unused entries are zero */

static const double cvp_weights_deg4[5][MAX_VARS] = {
	{35,  0,  5,  0,  3},
	{ 0,  5,  0,  3,  0},
	{ 5,  0,  3,  0,  5},
	{ 0,  3,  0,  5,  0},
	{ 3,  0,  5,  0, 35},
};

static const double cvp_weights_deg5[6][MAX_VARS] = {
	{63,  0,  7,  0,  3,  0},
	{ 0,  7,  0,  3,  0,  3},
	{ 7,  0,  3,  0,  3,  0},
	{ 0,  3,  0,  3,  0,  7},
	{ 3,  0,  3,  0,  7,  0},
	{ 0,  3,  0,  7,  0, 63},
};

static const double cvp_weights_deg6[7][MAX_VARS] = {
	{231,  0, 21,  0,  7,  0,   5},
	{  0, 21,  0,  7,  0,  5,   0},
	{ 21,  0,  7,  0,  5,  0,   7},
	{  0,  7,  0,  5,  0,  7,   0},
	{  7,  0,  5,  0,  7,  0,  21},
	{  0,  5,  0,  7,  0, 21,   0},
	{  5,  0,  7,  0, 21,  0, 231},
};

/*-------------------------------------------------------------------------*/
static void
cvp_cholesky(const double (*w)[MAX_VARS], double (*lt)[MAX_VARS], 
		uint32 n)
{
	/* Cholesky decomposition of the symmetric positive
	   definite n x n matrix w[][] as L'L, with L upper
	   triangular. Only the upper triangle of lt[][] is
	   written; the caller zeroes the rest */

	uint32 i, j, k;

	for (i = 0; i < n; i++) {
		for (j = i; j < n; j++) {
			double sum = w[i][j];

			for (k = 0; k < i; k++)
				sum -= lt[k][i] * lt[k][j];

			if (j == i)
				lt[i][i] = sqrt(sum);
			else
				lt[i][j] = sum / lt[i][i];
		}
	}
}

/*-------------------------------------------------------------------------*/
double
cvp_radial_weight(uint32 degree, uint32 i, uint32 j)
{
	/* W_ij of the radial norm of a degree 4, 5 or 6 polynomial,
	   so that ifs_radial is sum_ij W_ij v_i v_j with v_i =
	   a_i * s^(i - degree/2); zero for other degrees */

	switch (degree) {
	case 4:
		return cvp_weights_deg4[i][j];
	case 5:
		return cvp_weights_deg5[i][j];
	case 6:
		return cvp_weights_deg6[i][j];
	}
	return 0;
}

/*-------------------------------------------------------------------------*/
void
cvp_search_init(cvp_search_t *cs, uint32 degree)
{
	/* allocate, and for the degrees the CVP handles compute
	   the Cholesky decomposition W = L'L with L upper 
	   triangular. W is positive definite. This is called 
	   for every polynomial degree, so for the others the 
	   search is only marked unusable (degree 0) */

	uint32 i;

	memset(cs, 0, sizeof(cvp_search_t));

	switch (degree) {
	case 4:
		cs->weights = cvp_weights_deg4;
		cs->log_ball = log(2.0);
		break;
	case 5:
		cs->weights = cvp_weights_deg5;
		cs->log_ball = log(M_PI);
		break;
	case 6:
		cs->weights = cvp_weights_deg6;
		cs->log_ball = log(4 * M_PI / 3);
		break;
	default:
		degree = 0;
		break;
	}

	if (degree > 0) {
		cs->degree = degree;
		cs->rows = degree + 1;
		cs->cols = degree - 3;
		cvp_cholesky(cs->weights, cs->lt, cs->rows);
	}

	mpz_init(cs->tmp);
	for (i = 0; i < MAX_VARS; i++) {
		mpz_init(cs->start[i]);
		mpz_init(cs->base[i]);
		mpz_init(cs->cand[i]);
		mpz_init(cs->best_poly[i]);
	}
}

/*-------------------------------------------------------------------------*/
void
cvp_search_free(cvp_search_t *cs)
{
	uint32 i;

	mpz_clear(cs->tmp);
	for (i = 0; i < MAX_VARS; i++) {
		mpz_clear(cs->start[i]);
		mpz_clear(cs->base[i]);
		mpz_clear(cs->cand[i]);
		mpz_clear(cs->best_poly[i]);
	}
}

/*-------------------------------------------------------------------------*/
/* The positive real roots of the stationary polynomial of 
   cvp_best_skew, without complex arithmetic. The roots of p' at 
   which p' changes sign split (0, U) into intervals on which p is 
   monotone, and a sign change of p over one of them brackets 
   exactly one root; the roots of p' come from p'' the same way, 
   down to a linear polynomial. U is the Cauchy bound on the 
   roots of p, which also bounds the roots of all its derivatives
   (Gauss-Lucas). Only roots where p changes sign are found, which 
   are all the stationary points that can be minima. 

   The sign of a polynomial just above 0 is that of its lowest 
   nonzero coefficient; this matters because the stationary 
   polynomial has no w^(d/2) term, so for even d one of its 
   derivatives vanishes at 0. Each root is found by Newton's 
   method safeguarded by bisection in log(w), between the Cauchy 
   bounds on the positive roots when the bracket starts at 0 (the
   bounds are loose, but they only cost a few bisections), 
   started from w = 1 (the reference skew) when that is in the 
   bracket */

#define CVP_NEWTON_TOL 1e-12
#define CVP_NEWTON_ITER 200

static double
cvp_poly_eval(const double *c, uint32 n, double x, double *df)
{
	/* c[0] + c[1]*x + ... + c[n]*x^n and its derivative */

	double f = c[n];
	double d = 0;

	while (n--) {
		d = d * x + f;
		f = f * x + c[n];
	}
	*df = d;
	return f;
}

static double
cvp_upper_bound(const double *c, uint32 n)
{
	/* Cauchy's bound on the magnitude of the roots of c[] */

	uint32 i;
	double bound = 0;

	for (i = 0; i < n; i++)
		bound = MAX(bound, fabs(c[i]));
	return 1 + bound / fabs(c[n]);
}

static double
cvp_lower_bound(const double *c, uint32 n)
{
	/* a lower bound on the magnitude of the nonzero roots of 
	   c[]: the reciprocal of Cauchy's bound for the reversed 
	   polynomial, after removing the roots at 0 */

	uint32 i, k;
	double bound = 0;

	for (k = 0; k < n && c[k] == 0; k++)
		;
	for (i = k + 1; i <= n; i++)
		bound = MAX(bound, fabs(c[i]));
	return fabs(c[k]) / (fabs(c[k]) + bound);
}

static double
cvp_mono_root(const double *c, uint32 n, double lo, double hi)
{
	/* the root of the polynomial c[] in (lo, hi), where it is
	   monotone and changes sign */

	uint32 i;
	double df, flo, x;

	if (lo <= 0)
		lo = MIN(cvp_lower_bound(c, n), 0.5 * hi);
	flo = cvp_poly_eval(c, n, lo, &df);
	x = (lo < 1 && hi > 1) ? 1.0 : sqrt(lo * hi);

	for (i = 0; i < CVP_NEWTON_ITER; i++) {
		double f = cvp_poly_eval(c, n, x, &df);
		double next;

		if (f == 0)
			return x;
		if ((f < 0) == (flo < 0))
			lo = x;
		else
			hi = x;

		next = x - f / df;
		if (df == 0 || next <= lo || next >= hi)
			next = sqrt(lo * hi);
		if (fabs(next - x) <= CVP_NEWTON_TOL * next ||
		    hi - lo <= CVP_NEWTON_TOL * hi)
			return next;
		x = next;
	}
	return x;
}

static uint32
cvp_sign_roots(const double *c, uint32 n, double hi, double *roots)
{
	/* the roots in (0, hi) of the degree n polynomial c[], 
	   with c[n] != 0, at which it changes sign, in increasing 
	   order; returns how many */

	uint32 i, num_crit;
	uint32 num_roots = 0;
	double dc[MAX_VARS];
	double crit[MAX_VARS];
	double a, fa, df;

	if (n == 0)
		return 0;

	if (n == 1) {
		double r = -c[0] / c[1];

		if (r > 0 && r < hi)
			roots[num_roots++] = r;
		return num_roots;
	}

	for (i = 0; i < n; i++)
		dc[i] = (i + 1) * c[i + 1];
	num_crit = cvp_sign_roots(dc, n - 1, hi, crit);

	/* the sign just above 0 */

	for (i = 0; i < n && c[i] == 0; i++)
		;
	a = 0;
	fa = c[i];

	for (i = 0; i <= num_crit; i++) {
		double b = (i < num_crit) ? crit[i] : hi;
		double fb = cvp_poly_eval(c, n, b, &df);

		if ((fa < 0 && fb > 0) || (fa > 0 && fb < 0))
			roots[num_roots++] = cvp_mono_root(c, n, a, b);
		a = b;
		fa = fb;
	}
	return num_roots;
}

static uint32
cvp_stationary(const double *p, uint32 n, double *roots,
		uint32 exhaustive)
{
	/* the positive roots of the degree n polynomial p[] 
	   (p[n] != 0) at which it changes sign, where p[0] < 0 < p[n].
	   If the coefficients change sign only once there is exactly
	   one positive root (Descartes' rule of signs), and one 
	   bracketed search finds it. Otherwise, if exhaustive is zero
	   only one sign-changing root is found, which is nearly 
	   always the only one */

	uint32 i, changes = 0;
	double last = 0;
	double bound = cvp_upper_bound(p, n);

	for (i = 0; i <= n; i++) {
		if (p[i] == 0)
			continue;
		if (last != 0 && (p[i] < 0) != (last < 0))
			changes++;
		last = p[i];
	}

	if (changes == 1 || (!exhaustive && p[0] < 0)) {
		roots[0] = cvp_mono_root(p, n, 0, bound);
		return 1;
	}
	return cvp_sign_roots(p, n, bound, roots);
}

/*-------------------------------------------------------------------------*/
static double
cvp_best_skew_core(cvp_search_t *cs, mpz_t *poly, double s0, 
			double *s_out, uint32 exhaustive)
{
	/* minimize F(a, s) over s for fixed a(x) of the degree d
	   that cs was initialized for.
	   Since W_ij is zero unless i+j is even, with 
	   v_i = a_i * s0^(i-d/2) and w = (s/s0)^2 the norm is

		F = w^(-d/2) * sum_{m=0..d} e_m w^m,
		e_m = sum_{i+j=2m} W_ij v_i v_j

	   and the stationary points are the positive real roots
	   of the degree d polynomial sum_m (m - d/2) e_m w^m, 
	   which is w^(d/2+1) dF/dw. The scaling by s0 keeps the 
	   e_m comparable when s0 is near the optimum. The best of
	   all the positive roots is returned. F goes to infinity
	   at both ends, so a positive root exists unless the root
	   finder fails; then the norm at s0 is returned. The roots
	   come from cvp_stationary, with the general root finder 
	   as a fallback */

	uint32 i, j, deg;
	uint32 degree = cs->degree;
	uint32 rows = degree + 1;
	const double (*weights)[MAX_VARS] = cs->weights;
	double half = 0.5 * degree;
	double v[MAX_VARS];
	double e[MAX_VARS];
	double p[MAX_VARS];
	double pmax, sp;
	double best = 1e300;
	double best_w = 0;
	double re[MAX_VARS];
	double im[MAX_VARS];
	uint32 num_roots = 0;

	/* sp = s0^(-d/2) */

	switch (degree) {
	case 4: sp = 1.0 / (s0 * s0); break;
	case 5: sp = 1.0 / (s0 * s0 * sqrt(s0)); break;
	default: sp = 1.0 / (s0 * s0 * s0); break;
	}

	for (i = 0; i < rows; i++) {
		v[i] = mpz_get_d(poly[i]) * sp;
		sp *= s0;
	}

	/* e[m] is the coefficient of w^m */

	for (i = 0; i < rows; i++)
		e[i] = 0;
	for (i = 0; i < rows; i++) {
		for (j = i & 1; j < rows; j += 2) {
			e[(i + j) / 2] += weights[i][j] * v[i] * v[j];
		}
	}

	/* p(w) = sum_m (m - d/2) * e[m] * w^m */

	for (i = 0, pmax = 0; i < rows; i++) {
		p[i] = ((double)i - half) * e[i];
		pmax = MAX(pmax, fabs(p[i]));
	}
	for (deg = rows - 1; deg > 0 && p[deg] == 0; deg--)
		;

	/* an error d in a stationary point only changes F by
	   O(d^2), so the roots are not polished */

	if (pmax > 0 && deg > 0) {
		for (i = 0; i <= deg; i++)
			p[i] /= pmax;

		num_roots = cvp_stationary(p, deg, re, exhaustive);
		for (i = 0; i < num_roots; i++)
			im[i] = 0;

		/* F goes to infinity at both ends, so there is a
		   root unless the problem is degenerate */

		if (num_roots == 0 && find_poly_roots_d(p, deg, re, im) == 0)
			num_roots = deg;
	}

	for (i = 0; i < num_roots; i++) {
		double w = re[i];
		double f;

		if (w <= 0 || fabs(im[i]) > 1e-10 * w)
			continue;

		/* F at the root, by Horner's rule, divided 
		   by w^(d/2) */

		for (j = rows - 1, f = e[j]; j; j--)
			f = f * w + e[j - 1];

		switch (degree) {
		case 4: f /= w * w; break;
		case 5: f /= w * w * sqrt(w); break;
		default: f /= w * w * w; break;
		}

		if (f < best) {
			best = f;
			best_w = w;
		}
	}

	if (best_w == 0) {
		for (i = 0, best = 0; i < rows; i++)
			best += e[i];
		best_w = 1;
	}

	*s_out = s0 * sqrt(best_w);
	return best;
}

/*-------------------------------------------------------------------------*/
double
cvp_best_skew(cvp_search_t *cs, mpz_t *poly, double s0, double *s_out)
{
	return cvp_best_skew_core(cs, poly, s0, s_out, 1);
}

/*-------------------------------------------------------------------------*/
double
cvp_best_skew_fast(cvp_search_t *cs, mpz_t *poly, double s0, 
			double *s_out)
{
	return cvp_best_skew_core(cs, poly, s0, s_out, 0);
}

/*-------------------------------------------------------------------------*/
/* a least squares problem reduced by rrqr_decomp_d. Column k
   of the matrix was divided by scale[k] before the decomposition,
   and qy[] is Q' times the right hand side */

typedef struct {
	double qr[MAX_VARS][MAX_VARS];
	double rdiag[MAX_VARS];
	uint32 permute[MAX_VARS];
	uint32 rank;
	double scale[MAX_VARS];
	double qy[MAX_VARS];
} cvp_ls_t;

/*-------------------------------------------------------------------------*/
static void
cvp_qr(cvp_search_t *cs, mpz_t *poly, double s, cvp_ls_t *ls)
{
	/* form the least squares problem min |A*c - y|, with
	   A = L*M (columns equilibrated) and y = -L*v, and reduce
	   it to the upper triangular system R*z = Q'y, with z
	   the scaled entries of c in pivoted order.

	   L is upper triangular, and column k of M has only the
	   two nonzero entries g0*s^(k-d/2) and g1*s^(k+1-d/2) in
	   rows k and k+1, so column k of A is nonzero only in
	   rows 0..k+1 */

	uint32 i, j, k;
	uint32 rows = cs->rows;
	uint32 cols = cs->cols;
	double (*lt)[MAX_VARS] = cs->lt;
	double sp[MAX_VARS];
	double v[MAX_VARS];
	double cond[MAX_VARS];

	/* sp[i] = s^(i-d/2); for odd d the half power 
	   is a single square root */

	sp[0] = 1.0;
	for (i = 0; i < cs->degree / 2; i++)
		sp[0] /= s;
	if (cs->degree & 1)
		sp[0] /= sqrt(s);
	for (i = 1; i < rows; i++)
		sp[i] = sp[i-1] * s;

	for (i = 0; i < rows; i++)
		v[i] = mpz_get_d(poly[i]) * sp[i];

	for (i = 0; i < rows; i++) {
		double sum = 0;

		for (j = i; j < rows; j++)
			sum += lt[i][j] * v[j];
		ls->qy[i] = -sum;

		for (k = 0; k < cols; k++) {
			sum = 0;
			if (i <= k)
				sum = lt[i][k] * cs->g[0] * sp[k];
			if (i <= k + 1)
				sum += lt[i][k+1] * cs->g[1] * sp[k+1];
			ls->qr[i][k] = sum;
		}
	}

	for (k = 0; k < cols; k++) {
		double sum = 0;

		for (i = 0; i < rows; i++)
			sum += ls->qr[i][k] * ls->qr[i][k];
		ls->scale[k] = sqrt(sum);
		for (i = 0; i < rows; i++)
			ls->qr[i][k] /= ls->scale[k];
	}

	ls->rank = rrqr_decomp_d(ls->qr, ls->rdiag, ls->permute,
				cond, rows, cols);
	rrqr_apply_qt_d(ls->qr, ls->qy, rows, ls->rank);
}

/*-------------------------------------------------------------------------*/
static double
cvp_coord(cvp_ls_t *ls, double c[CVP_MAX_COLS], uint32 p)
{
	/* continuous value of the rotation coefficient in
	   pivot position p, given the coefficients in pivot
	   positions p+1 and above (back substitution) */

	uint32 q;
	double rhs = ls->qy[p];

	for (q = p + 1; q < ls->rank; q++) {
		uint32 k = ls->permute[q];
		rhs -= ls->qr[p][q] * c[k] * ls->scale[k];
	}

	return rhs / ls->rdiag[p] / ls->scale[ls->permute[p]];
}

/*-------------------------------------------------------------------------*/
static void
cvp_rotate(mpz_t *poly, mpz_t *lin, double c[CVP_MAX_COLS], 
		uint32 cols, mpz_t tmp)
{
	/* apply the integer rotation c (in exact arithmetic) */

	uint32 k;

	for (k = 0; k < cols; k++) {
		if (c[k] == 0)
			continue;
		mpz_set_d(tmp, c[k]);
		mpz_addmul(poly[k], tmp, lin[0]);
		mpz_addmul(poly[k+1], tmp, lin[1]);
	}
}

/*-------------------------------------------------------------------------*/
static void
cvp_refine(cvp_search_t *cs, mpz_t *poly, double s)
{
	/* replace poly by its exact rotation by the rounded
	   least squares solution, until the solution is small
	   enough that the nearest plane step is accurate */

	uint32 i, iter;
	uint32 cols = cs->cols;
	cvp_ls_t ls;
	double c[CVP_MAX_COLS];

	for (iter = 0; iter < CVP_MAX_REFINE; iter++) {
		double cmax = 0;

		cvp_qr(cs, poly, s, &ls);
		for (i = 0; i < CVP_MAX_COLS; i++)
			c[i] = 0;
		for (i = ls.rank; i; i--) {
			uint32 k = ls.permute[i-1];
			c[k] = cvp_coord(&ls, c, i - 1);
			cmax = MAX(cmax, fabs(c[k]));
		}
		if (cmax < CVP_REFINE_BOUND)
			break;

		for (i = 0; i < cols; i++)
			c[i] = floor(c[i] + 0.5);
		cvp_rotate(poly, cs->lin, c, cols, cs->tmp);
	}
}

/*-------------------------------------------------------------------------*/
/* offsets from the rounded nearest plane value, by pivot
   position. Every position except the first tries its
   neighbors too, so a problem of rank r uses the first
   3^(r-1) rows, which are those with zero offsets in
   positions r and above; this covers up to 3 columns
   (degree 6), and the first 3 rows are the 2-column 
   (degree 5) table */

#if CVP_MAX_COLS > 3
#error "cvp_offsets covers at most 3 columns"
#endif

static const int32 cvp_offsets[9][3] = {
	{0, 0, 0}, {0, -1, 0}, {0, 1, 0},
	{0, 0, -1}, {0, -1, -1}, {0, 1, -1},
	{0, 0, 1}, {0, -1, 1}, {0, 1, 1},
};

static double
cvp_enum(cvp_search_t *cs, cvp_ls_t *ls, double s)
{
	/* nearest plane enumeration: for each row of offsets,
	   fill in the rotation from the top pivot position
	   down, rounding each coordinate given the ones above
	   it and adding its offset. The basis is not size
	   reduced, so the rounding has to be redone for every
	   row rather than adding the offsets to one nearest
	   plane solution. Each candidate is scored at its own
	   optimal skew; returns the best norm among them */

	uint32 i, j, t;
	uint32 rows = cs->rows;
	uint32 cols = cs->cols;
	uint32 num_offsets = 1;
	double here = 1e300;

	for (i = 1; i < ls->rank; i++)
		num_offsets *= 3;

	for (t = 0; t < num_offsets; t++) {
		double c[CVP_MAX_COLS] = {0};
		double f, sc;

		for (i = ls->rank; i; i--) {
			uint32 p = i - 1;

			c[ls->permute[p]] = floor(cvp_coord(ls, c, p) +
					0.5) + cvp_offsets[t][p];
		}

		for (j = 0; j < rows; j++)
			mpz_set(cs->cand[j], cs->base[j]);
		cvp_rotate(cs->cand, cs->lin, c, cols, cs->tmp);

		f = cvp_best_skew_fast(cs, cs->cand, s, &sc);
		here = MIN(here, f);
		if (f < cs->best * (1 - 1e-12)) {
			cs->best = f;
			cs->best_skew = sc;
			for (j = 0; j < rows; j++)
				mpz_set(cs->best_poly[j], cs->cand[j]);
		}
	}

	return here;
}

/*-------------------------------------------------------------------------*/
static double
cvp_at_skew(cvp_search_t *cs, mpz_t *poly, double s)
{
	/* reduce the lattice at skew s around poly and score
	   the nearest-plane candidates, each at its own optimal
	   skew; the best one overall is saved in cs. Returns
	   the best norm among the candidates from this skew */

	uint32 j;
	uint32 rows = cs->rows;
	cvp_ls_t ls;

	/* remove any large rotation exactly, then
	   reduce the problem around the remainder */

	for (j = 0; j < rows; j++)
		mpz_set(cs->base[j], poly[j]);
	cvp_refine(cs, cs->base, s);
	cvp_qr(cs, cs->base, s, &ls);

	return cvp_enum(cs, &ls, s);
}

/*-------------------------------------------------------------------------*/
/* Degree 4 has the single rotation coefficient c0, and at fixed
   skew s the norm is a scalar quadratic

	F(c0, s) = q + 2*b*c0 + A*c0^2

   with A = g'Wg, b = g'Wv and q = v'Wv in the skew scaling, g
   the rotation by g(x) = g1*x + g0. The integer nearest the
   continuous optimum c*(s) = -b/A is the best integer at that
   skew, so there is no lattice to reduce. The only coupling is 
   that c*(s) drifts with s: the candidates are the integers 
   nearest c*(s) on a grid of skews, the one with the smallest
   F at its grid skew is scored at its own optimal skew, and the
   search is recentered on the best polynomial until it stops
   improving */

#define CVP_DEG4_STEP 0.05
#define CVP_DEG4_RANGE 8.0

/* with v_i = a_i * s0^(i-2), G0 = g0 / s0^2, G1 = g1 / s0 and
   w = (s/s0)^2, the quadratic at skew s is

	w^2 * q = sum_m e[m] w^m
	w^2 * b = b[0] + b[1]*w + b[2]*w^2
	w^2 * A = a[0] + a[1]*w

   since W_ij is zero unless i+j is even */

typedef struct {
	double e[5];
	double b[3];
	double a[2];
} cvp_deg4_t;

static void
cvp_deg4_init(cvp_search_t *cs, mpz_t *poly, double s0, cvp_deg4_t *d)
{
	uint32 i, j;
	const double (*w)[MAX_VARS] = cs->weights;
	double v[5];
	double g0 = cs->g[0] / (s0 * s0);
	double g1 = cs->g[1] / s0;
	double sp = 1.0 / (s0 * s0);

	for (i = 0; i <= 4; i++) {
		v[i] = mpz_get_d(poly[i]) * sp;
		sp *= s0;
	}

	for (i = 0; i <= 4; i++)
		d->e[i] = 0;
	for (i = 0; i <= 4; i++) {
		for (j = i & 1; j <= 4; j += 2)
			d->e[(i + j) / 2] += w[i][j] * v[i] * v[j];
	}

	d->b[0] = w[0][0] * g0 * v[0];
	d->b[1] = w[0][2] * g0 * v[2] + w[1][1] * g1 * v[1];
	d->b[2] = w[0][4] * g0 * v[4] + w[1][3] * g1 * v[3];
	d->a[0] = w[0][0] * g0 * g0;
	d->a[1] = w[1][1] * g1 * g1;
}

static void
cvp_deg4_quad(cvp_deg4_t *d, double w, double *q_out, 
		double *b_out, double *a_out)
{
	/* q, b, A at w, all times w^2 */

	*q_out = (((d->e[4] * w + d->e[3]) * w + d->e[2]) * w + 
			d->e[1]) * w + d->e[0];
	*b_out = (d->b[2] * w + d->b[1]) * w + d->b[0];
	*a_out = d->a[1] * w + d->a[0];
}

static double
optimize_cvp_deg4(curr_poly_t *c, double *skew)
{
	uint32 i, iter, round;
	int32 t, dir;
	cvp_search_t *cs = &c->cvp;
	const int32 steps = (int32)(CVP_DEG4_RANGE / CVP_DEG4_STEP + 0.5);
	const double wstep = exp(2 * CVP_DEG4_STEP);
	double c0[CVP_MAX_COLS] = {0};
	cvp_deg4_t d;

	cs->lin = c->gmp_lina;
	cs->g[0] = mpz_get_d(c->gmp_lina[0]);
	cs->g[1] = mpz_get_d(c->gmp_lina[1]);
	for (i = 0; i <= 4; i++)
		mpz_set(cs->best_poly[i], c->gmp_a[i]);
	cs->best = cvp_best_skew(cs, cs->best_poly,
				*skew, &cs->best_skew);

	for (round = 0; round < CVP_MAX_ROUNDS; round++) {
		double round_start = cs->best;
		double s0 = cs->best_skew;
		double q, b, a, f, sc, w;
		double fbest = 1e300;
		double cbest = 0;

		/* remove any large rotation exactly, so that c*(s)
		   is small enough to round accurately near s0 */

		for (i = 0; i <= 4; i++)
			mpz_set(cs->base[i], cs->best_poly[i]);
		for (iter = 0; iter < CVP_MAX_REFINE; iter++) {
			cvp_deg4_init(cs, cs->base, s0, &d);
			cvp_deg4_quad(&d, 1.0, &q, &b, &a);
			c0[0] = floor(-b / a + 0.5);
			if (fabs(c0[0]) < CVP_REFINE_BOUND)
				break;
			cvp_rotate(cs->base, cs->lin, c0, 1, cs->tmp);
		}
		if (iter == CVP_MAX_REFINE)
			cvp_deg4_init(cs, cs->base, s0, &d);

		/* the integer with the smallest norm at its grid 
		   skew; the grid is uniform in log(w) */

		w = exp(-2 * steps * CVP_DEG4_STEP);
		for (t = -steps; t <= steps; t++, w *= wstep) {
			double ci;

			cvp_deg4_quad(&d, w, &q, &b, &a);
			ci = floor(-b / a + 0.5);
			f = (q + ci * (2 * b + a * ci)) / (w * w);
			if (f < fbest) {
				fbest = f;
				cbest = ci;
			}
		}

		for (i = 0; i <= 4; i++)
			mpz_set(cs->cand[i], cs->base[i]);
		c0[0] = cbest;
		cvp_rotate(cs->cand, cs->lin, c0, 1, cs->tmp);

		f = cvp_best_skew_fast(cs, cs->cand, s0, &sc);
		if (f < cs->best * (1 - 1e-12)) {
			cs->best = f;
			cs->best_skew = sc;
			for (i = 0; i <= 4; i++)
				mpz_set(cs->best_poly[i], cs->cand[i]);
		}

		if (cs->best > round_start * (1 - CVP_ROUND_TOL))
			break;
	}

	/* the grid picks the best integer at a grid skew, but
	   the optimal skew moves with c0, so the norm at each
	   integer's own optimal skew is nearly flat around the
	   result; finish with unit steps in c0, scored at their
	   own optimal skew, while they improve */

	for (dir = -1; dir <= 1; dir += 2) {
		c0[0] = dir;
		while (1) {
			double f, sc;

			for (i = 0; i <= 4; i++)
				mpz_set(cs->cand[i], cs->best_poly[i]);
			cvp_rotate(cs->cand, cs->lin, c0, 1, cs->tmp);
			f = cvp_best_skew_fast(cs, cs->cand,
						cs->best_skew, &sc);
			if (f >= cs->best * (1 - 1e-12))
				break;

			cs->best = f;
			cs->best_skew = sc;
			for (i = 0; i <= 4; i++)
				mpz_set(cs->best_poly[i], cs->cand[i]);
		}
	}

	/* candidates were scored with cvp_best_skew_fast, which 
	   can miss the minimum when the norm has several local
	   minima in the skew; the result gets the full search */

	cs->best = cvp_best_skew(cs, cs->best_poly, cs->best_skew, 
				&cs->best_skew);

	for (i = 0; i <= 4; i++)
		mpz_set(c->gmp_a[i], cs->best_poly[i]);

	*skew = cs->best_skew;
	return cs->best;
}

/*-------------------------------------------------------------------------*/
double
optimize_cvp(curr_poly_t *c, double *skew)
{
	/* optimize the rotation coefficients c0..c(d-4) of the
	   degree d polynomial in c->gmp_a, starting from skew 
	   *skew. On exit c->gmp_a and *skew are the best 
	   polynomial and its optimal skew, and its norm is 
	   returned. c->cvp must have been initialized for the
	   degree of the polynomial */

	uint32 i, round;
	int32 dir, k;
	cvp_search_t *cs = &c->cvp;
	uint32 rows = cs->rows;
	double x0, hbest;
	const int32 max_steps = (int32)(CVP_WALK_RANGE / CVP_WALK_STEP);
	const int32 patience = (int32)ceil(1.0 / CVP_WALK_STEP);

	if (cs->degree == 4)
		return optimize_cvp_deg4(c, skew);

	cs->lin = c->gmp_lina;
	cs->g[0] = mpz_get_d(c->gmp_lina[0]);
	cs->g[1] = mpz_get_d(c->gmp_lina[1]);
	for (i = 0; i < rows; i++) {
		mpz_set(cs->start[i], c->gmp_a[i]);
		mpz_set(cs->best_poly[i], c->gmp_a[i]);
	}
	cs->best = cvp_best_skew(cs, 
				cs->best_poly, *skew, &cs->best_skew);

	/* search for the skew at which to reduce the lattice:
	   walk in each direction while the best candidate keeps
	   improving. The best candidate is a step function of
	   the lattice skew, so a walk only gives up after a
	   factor of e without strict improvement; stopping at
	   the first tie would strand it on a plateau. For the
	   same reason there is no point refining the walk by
	   e.g. golden section; the alternation below does that
	   more cheaply */

	x0 = log(cs->best_skew);
	hbest = cvp_at_skew(cs, cs->start, exp(x0));
	for (dir = -1; dir <= 1; dir += 2) {
		int32 last = 0;

		for (k = 1; k <= max_steps && k - last <= patience; k++) {
			double x = x0 + dir * k * CVP_WALK_STEP;
			double h = cvp_at_skew(cs, cs->start, exp(x));

			if (h < hbest) {
				hbest = h;
				last = k;
			}
		}
	}

	/* alternate between the rotation and the skew,
	   starting from the best polynomial found */

	for (round = 0; round < CVP_MAX_ROUNDS; round++) {
		double round_start = cs->best;

		for (i = 0; i < rows; i++)
			mpz_set(cs->start[i], cs->best_poly[i]);
		cvp_at_skew(cs, cs->start, cs->best_skew);

		if (cs->best > round_start * (1 - CVP_ROUND_TOL))
			break;
	}

	/* candidates were scored with cvp_best_skew_fast, which 
	   can miss the minimum when the norm has several local
	   minima in the skew; the result gets the full search */

	cs->best = cvp_best_skew(cs, cs->best_poly, cs->best_skew, 
				&cs->best_skew);

	for (i = 0; i < rows; i++)
		mpz_set(c->gmp_a[i], cs->best_poly[i]);

	*skew = cs->best_skew;
	return cs->best;
}

/*-------------------------------------------------------------------------*/
/* The room the root sieve will have: the log of the number of
   integer rotations c0..c(d-4) whose norm is at most budget times
   the norm of the polynomial, with the skew of each rotation
   free (the translation is not). At fixed skew s the norm is 
   exactly quadratic in c,

   	F(c, s) = F_min(s) + (c - c*(s))' A(s) (c - c*(s))

   with A(s) = (L*M)'(L*M) the Gram matrix of the rotations, so
   the rotations with norm at most B form an ellipsoid of volume

   	V_n * (B - F_min(s))^(n/2) / sqrt(det A(s))

   with n = d-3 rotation coefficients and V_n the volume of the
   unit ball (4*pi/3 for degree 6, pi for degree 5, 2 for degree 4,
   where the ellipsoid is an interval)

   In the QR decomposition of L*M, F_min(s) is the residual and 
   sqrt(det A(s)) is the product of the diagonal of R times the
   column scales. The room is the largest of these volumes over
   a grid of skews around the optimal one; since det A(s) falls 
   with s (like s^-12 for degree 6) the largest is usually well 
   above the optimal skew.
   The union of the ellipsoids over all skews is only a little
   larger. The result is at least zero (one rotation) */

#define CVP_ROOM_STEP 0.05
#define CVP_ROOM_RANGE 6.0

static double
cvp_log_room_deg4(cvp_search_t *cs, mpz_t *poly, double bound, 
		double skew)
{
	/* degree 4 has one rotation coefficient, so at each skew 
	   F_min = q - b^2/A and det A = A, from the quadratic of
	   optimize_cvp_deg4 */

	int32 t;
	const int32 steps = (int32)(CVP_ROOM_RANGE / CVP_ROOM_STEP + 0.5);
	const double wstep = exp(2 * CVP_ROOM_STEP);
	double w = exp(-2 * steps * CVP_ROOM_STEP);
	double best = 0;
	cvp_deg4_t d;

	cvp_deg4_init(cs, poly, skew, &d);

	for (t = -steps; t <= steps; t++, w *= wstep) {
		double q, b, a, fmin, logvol;

		cvp_deg4_quad(&d, w, &q, &b, &a);
		fmin = (q - b * b / a) / (w * w);
		if (fmin >= bound)
			continue;

		logvol = cs->log_ball + 0.5 * log(bound - fmin) - 
				0.5 * log(a / (w * w));
		best = MAX(best, logvol);
	}

	return best;
}

double
cvp_log_room(cvp_search_t *cs, mpz_t *poly, mpz_t *lin,
		double norm, double skew, double budget)
{
	uint32 i, k;
	int32 t;
	uint32 rows = cs->rows;
	uint32 cols = cs->cols;
	const int32 steps = (int32)(CVP_ROOM_RANGE / CVP_ROOM_STEP + 0.5);
	double bound = budget * norm;
	double best = 0;

	cs->lin = lin;
	cs->g[0] = mpz_get_d(lin[0]);
	cs->g[1] = mpz_get_d(lin[1]);

	if (cs->degree == 4)
		return cvp_log_room_deg4(cs, poly, bound, skew);

	for (t = -steps; t <= steps; t++) {
		cvp_ls_t ls;
		double s = skew * exp(t * CVP_ROOM_STEP);
		double fmin = 0;
		double logdet = 0;
		double logvol;

		cvp_qr(cs, poly, s, &ls);
		if (ls.rank < cols)
			continue;

		for (i = ls.rank; i < rows; i++)
			fmin += ls.qy[i] * ls.qy[i];
		if (fmin >= bound)
			continue;

		for (k = 0; k < cols; k++)
			logdet += log(fabs(ls.rdiag[k]) * ls.scale[k]);

		logvol = cs->log_ball + 0.5 * cols * 
				log(bound - fmin) - logdet;
		best = MAX(best, logvol);
	}

	return best;
}
