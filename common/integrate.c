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

#include <integrate.h>

/* This file holds two adaptive integrators. Both split the
   integration range at the endpoints they are given, apply a fixed
   quadrature rule to each resulting interval, and then keep
   subdividing whichever interval looks worst until the error estimates
   are small enough; only the rule differs between them. Choose one at
   integrate_init time with an enum integrator_type.

   The first uses the double-exponential transformation, and suits an
   integrand with a singularity at the ends of an interval. The second
   is a nested Gauss-Patterson rule, and suits one that is smooth and
   bounded there, which it rewards with far fewer evaluations and a
   much cheaper callback. Each is described where it is defined.

   The double-exponential rule implements numerical integration via
   double-exponential (DE) transformation. Basically the integrand is
   evaluated at a set of points that approach the limits of the
   integration interval faster than exponentially, with weights that tend
   to zero faster than exponentially. The result is that even if the
   integrand has singularities at both endpoints, as long as it is
   analytic and doesn't vary by much in the interior the interval, this
   method converges to the numerical value of the integral with
   comparatively very few function evaluations. Basically we use the
   trapezoid rule in transformed coordinates and reuse previous
   computations when cutting the stepsize in half. The code computes the
   integral value, the residual, and an error estimate at every step. The
   DE transformation is comparatively unknown (I used to be very
   interested in numerical integration and had never heard of it before
   Brian Gladman brought it to my attention), and is applicable to a wide
   variety of different integration-type problems. For further
   explanations, history and a bunch of references see M. Mori, 'The
   Discovery of the Double Exponential Transformation and its
   Developments'. The code here is based on code from 1996 by Takuya
   Ooura, which was a C port from the original painfully obscure
   spaghetti fortran. I've cleaned it up a lot and documented how I think
   things work, but it's always possible I misinterpreted what the
   original code was doing */


/*------------------ adaptive subdivision, shared ------------------------*/

/* Both integrators below work the same way outside their quadrature
   rule: integrate each interval between consecutive endpoints, then
   repeatedly bisect whichever interval has the largest estimated error
   until the errors sum to less than the requested relative error. Only
   the rule applied to one interval differs, so it arrives as a callback
   and the loop itself is written once, in adaptive_run */

/* describes the integration of one subinterval. A rule may keep
   scratch of its own here, which only costs the memory: subintervals
   are never moved, so nothing is copied when the heap is reordered */

typedef struct {
	double left;          /* left endpoint */
	double right;         /* right endpoint */
	double result;        /* numerical value of the integral */
	double error;         /* estimated error */
	uint32 level;         /* how often this has been bisected */
	uint32 rule_level;    /* rule scratch: which rule was applied */
	uint32 num_cached;    /* rule scratch: values of cached[] filled */
	double cached[16];    /* rule scratch: integrand values to reuse,
				 sized for the largest rule that keeps
				 any, the nested Gauss-Patterson one */
} subinterval_t;

/* state shared by every integrator: the requested accuracy, the
   subintervals, and a heap that orders them by estimated error.

   The heap holds indices rather than the subintervals themselves.
   Reordering it then moves one word per step instead of a whole
   subinterval, and, more importantly, a subinterval keeps its address
   for as long as the integration runs, so a rule may cache integrand
   values in it and find them again later */

typedef struct {
	double relative_error;	/* the allowed relative error */
	subinterval_t *interval;/* the subintervals */
	uint32 *heap;		/* indices into interval[], a max-heap
				   on the error estimate */
	uint32 num_heap;	/* number of subintervals */
	uint32 num_heap_alloc;	/* memory allocated for subintervals */
} adaptive_t;

/* the quadrature rule applied to one subinterval: fills in
   range->result and range->error */

typedef void (*quad_rule_t)(void *ctx, subinterval_t *range);

/* optionally, a rule that can improve a subinterval it has already
   integrated, reusing what it spent on it. It returns nonzero if it
   did so, and zero if the subinterval has to be bisected instead; a
   rule with nothing of the sort to offer passes a null pointer, and
   its subintervals are always bisected */

typedef uint32 (*refine_rule_t)(void *ctx, subinterval_t *range);

/*-----------------------------------------------------------------------*/
static void adaptive_init(adaptive_t *a, double relative_error) {

	a->relative_error = relative_error;
	a->num_heap = 0;
	a->num_heap_alloc = 100;
	a->interval = (subinterval_t *)xmalloc(a->num_heap_alloc *
						sizeof(subinterval_t));
	a->heap = (uint32 *)xmalloc(a->num_heap_alloc * sizeof(uint32));
}

/*-----------------------------------------------------------------------*/
static void adaptive_free(adaptive_t *a) {

	free(a->interval);
	free(a->heap);
	a->interval = NULL;
	a->heap = NULL;
}

/*---------- double exponential integrator, definite interval ------------*/

/* bound on the amount of memory allocated */

#define MAX_TRAP_LEVELS 7

/* macro for evaluating the integrand. base is always
   the left or right integration endpoint, and the integrand
   is evaluated at (base+off). The two must be provided separately,
   because base and off can be of such different magnitudes that
   adding them together could cause numerical instability. This
   happens when base+off == base to the limit of double precision.
   When the endpoints are singularities it is important to calculate
   the contribution of off separately */

#define FUNC_EVAL(base, off) func(base, off, params)

/* describes one point in the interval to evaluate */

typedef struct {
	double abscissa;        /* distance from the left or right endpoint
				   where the integrand is evaluated */
	double weight;          /* weight applied to the integrand at
				   'abscissa' before adding to integral value */
	double residual_weight; /* weight applied to the integrand at
				   'abscissa' before adding to residual */
} de_point_t;

/* structure controlling numerical integration. Note that introductory
   numerical methods describe the trapezoid rule as having equal-size
   panels, with the rule at half the step size containing twice as many
   half-size panels. The DE transform is different: we compute the
   integral from -1 to 1 via a transformation to an integral from -infinity
   to +infinity, then evaluate the latter integral using a series of
   trapezoid panels that increase super-exponentially in width. The 'step-size'
   refers to the distance of the first sample point from the origin, and
   halving the step-size here means doubling the number of trapezoid panels. 
   While there are really an infinite number of trapezoid panels to sum, 
   we truncate the sum when the size of the abscissas become too large to 
   be represented accurately. Because the abscissas increase in size so 
   quickly, it only takes a few samples to reach this point.  The de_point_t 
   structures store the value of the abscissa after conversion back to the 
   (-1,1) interval, as offsets from +-1 */

typedef struct {
	uint32 num_points;         /* maximum number of trapezoid panels
				      allowed, beyond which the abscissas
				      are of size close to the limit of double 
				      precision */
	de_point_t center_point;   /* initial sample point of the interval */
	de_point_t *initial_rule;  /* further trapezoid sample points at the 
				      coarsest step size (1.0). There are 
				      num_points of these, and since the rule 
				      is symmetric about the origin we have
				      up to 2*num_points samples at this
				      resolution */
	de_point_t *refined_rules; /* list of groups of num_points samples
				      that implement the trapezoid rule with
				      successively halved step sizes. For
				      level i, 0 <= i < num_trap_levels, the
				      step size (i.e. the distance of the
				      first abscissa to the origin) is
				      2^-(i+1) and there are 2^i groups of
				      up to num_points samples to add. Sample
				      groups are stored in order of increasing 
				      i, then increasing value of initial
				      abscissa. Each group of samples is also
				      symmetric about the origin.  */
	adaptive_t adapt;          /* subdivision of the interval */
} de_t;

/*-----------------------------------------------------------------------*/
static void de_fill_sample_group(de_point_t *rule, 
			uint32 num_points, double first_sample, 
			double abscissa_range,
			double expo_large, double expo_small) {

	/* fill the information for the num_points trapezoid
	   panels, with the first abscissa at (first_sample * 
	   abscissa_range), 0 < first_sample <= 1. The sample 
	   points march off to infinity in transformed coordinates;
	   they are stored in untransformed coordinates, as offsets 
	   from +-abscissa_range, converging super-exponentially 
	   quickly to zero */

	uint32 i;
	double curr_expo = exp(first_sample * abscissa_range);
	double curr_expo_large = M_PI_2 * curr_expo;
	double curr_expo_small = M_PI_2 / curr_expo;

	for (i = 0; i < num_points; i++) {
		de_point_t *curr_point = rule + i;
		double abscissa = 1.0 / (1.0 + exp(curr_expo_large -
						   curr_expo_small));
		double weight = abscissa * (1.0 - abscissa) * abscissa_range;

		curr_point->abscissa = abscissa;
		curr_point->weight = weight * (curr_expo_large +
						curr_expo_small);
		curr_point->residual_weight = 4.0 * weight;

		curr_expo_large *= expo_large;
		curr_expo_small *= expo_small;
	}
}

/*-----------------------------------------------------------------------*/
static void de_init(integrate_t *aux, double relative_error) {

	/* initialize for all future integrations using aux */

	/* parameters of the algorithm: 
	   
	   min_val is the smallest function value we expect to
	   encounter

	   abscissa_scale expands the DE region from (-1,1) to 
	   (-abscissa_scale,abscissa_scale), presumably to avoid 
	   truncation error */

	const double min_val = 1e-30;
	const double abscissa_scale = 8.5;

	uint32 i, j;
	de_t *integ;
	de_point_t *curr_samples;
	uint32 num_points;
	double log_min_val = -log(min_val);
	double log_relative_error = 1.0 - log(relative_error);
	double abscissa_range = abscissa_scale / log_relative_error;
	double expo_large = exp(abscissa_range);
	double expo_small = 1.0 / expo_large;

	/* fill error bounds */

	integ = (de_t *)xmalloc(sizeof(de_t));

	/* describe the initial sample point, in the middle 
	   of the interval */

	integ->center_point.weight = M_PI_2 * abscissa_range * 0.5;
	integ->center_point.residual_weight = abscissa_range;

	/* figure out the maximum number of samples needed */

	num_points = integ->num_points = (uint32)(log(log_min_val / M_PI_2) /
						 abscissa_range) + 1;

	curr_samples = integ->initial_rule = (de_point_t *)xmalloc(
					(num_points << MAX_TRAP_LEVELS) *
					sizeof(de_point_t));

	/* create the initial set of trapezoid sample points, with
	   step size of 1.0 * abscissa_range */

	de_fill_sample_group(curr_samples, num_points, 1.0,
				abscissa_range, expo_large, expo_small);

	/* now create trapezoid sample points in order of increasing
	   level. Level i has 2^i groups of samples; the j_th group
	   contains samples that start a distance of 
	   abscissa_range*j*2^-(i+1) from the origin and march away 
	   to inifinity in transformed coordinates at a given rate
	   (identical for all groups). Combining all the samples 
	   at level i, along with initial_rule and all samples at 
	   levels < i, produces the complete set of samples needed 
	   to implement the trapezoid rule with step size 2^-(i+1) */

	curr_samples += num_points;
	integ->refined_rules = curr_samples;

	for (i = 0; i < MAX_TRAP_LEVELS; i++) {
		uint32 num_groups = 1 << i;
		double step_size = 1.0 / num_groups;
		double sample_val = 0.5 * step_size;

		for (j = 0; j < num_groups; j++) {
			de_fill_sample_group(curr_samples, num_points, 
					sample_val, abscissa_range, 
					expo_large, expo_small);
			sample_val += step_size;
			curr_samples += num_points;
		}
	}

	/* set up the heap of subintervals */

	adaptive_init(&integ->adapt, relative_error);

	aux->internal = (void *)integ;
}

/*-----------------------------------------------------------------------*/
static void de_free(integrate_t *aux) {

	de_t *i = (de_t *)(aux->internal);
	free(i->initial_rule);
	adaptive_free(&i->adapt);
	free(i);
	aux->internal = NULL;
}

/*-----------------------------------------------------------------------*/
static void de_run_core(integrate_t *aux, integrand_t func, 
			void *params, subinterval_t *range) {

	/* compute the integral of func(x, params) in the
	   range defined by 'range' */

	uint32 i, j, k;
	uint32 num_groups;
	de_t *integ = (de_t *)aux->internal;
	de_point_t *points;
	uint32 num_points = integ->num_points;
	double lower_limit = range->left;
	double upper_limit = range->right;
	double interval = upper_limit - lower_limit;
	double step_size = 1.0;
	double result;
	double residual;
	double curr_error;
	double target_error;
	double left_val, right_val;

	/* evaluate func at the middle of the interval */

	result = FUNC_EVAL(0.5 * (lower_limit + upper_limit), 0.0);
	residual = result * integ->center_point.residual_weight;
	result *= integ->center_point.weight;

	/* compute the trapezoid rule approximation at the coarsest
	   step size. Sample at abscissa values that are symmetric 
	   about the origin */

	points = integ->initial_rule;

	for (i = 0; i < num_points; i++) {
		de_point_t *p = points + i;
		double abscissa = interval * p->abscissa;
		left_val = FUNC_EVAL(lower_limit, abscissa);
		right_val = FUNC_EVAL(upper_limit, -abscissa);
		result += (left_val + right_val) * p->weight;
		residual += (left_val + right_val) * p->residual_weight;
	}

	/* now compute trapezoid rules corresponding to successively
	   halved step sizes, until the estimate of the error indicates
	   convergence to the desired error tolerance */

	points = integ->refined_rules;
	i = 0;
	num_groups = 1;

	do {
		double old_result = result;
		double old_residual = residual;

		/* compute the trapezoid rule with step size 2^-(i+1) by
		   adding in 2^i groups of additional sample points.
		   Each sample falls somewhere in between two previous
	           samples, and all groups march from near the middle
		   of the interval out to the integration endpoints */

		for (j = 0; j < num_groups; j++, points += num_points) {

			/* update the integral value  and residual */

			for (k = 0; k < num_points; k++) {
				de_point_t *p = points + k;
				double abscissa = interval * p->abscissa;
				left_val = FUNC_EVAL(lower_limit, abscissa);
				right_val = FUNC_EVAL(upper_limit, -abscissa);
				result += (left_val + right_val) * p->weight;
				residual += (left_val + right_val) * 
							p->residual_weight;
			}
		}

		/* use the computed integral value and residual, at
		   the two different step sizes, to update the error 
		   estimate */

		curr_error = fabs(result - 2.0 * old_result) +
			     fabs(residual - 2.0 * old_residual);

		target_error = 0.1 * integ->adapt.relative_error *
					fabs(result);
		step_size *= 0.5;
		num_groups *= 2;

	} while (++i < MAX_TRAP_LEVELS && curr_error > target_error);

	/* compute the final integral value */

	range->result = result * interval * step_size;
	range->error = 2 * curr_error * interval;

#if 0
	printf("done: %le %le res %le err %le lvl %u\n", 
			lower_limit, upper_limit, 
			range->result, range->error, i-1);
#endif
}

/*-----------------------------------------------------------------------*/
/* boilerplate code for managing heaps */

#define HEAP_SWAP(a,b) { tmp = a; a = b; b = tmp; }
#define HEAP_PARENT(i)  (((i)-1) >> 1)
#define HEAP_LEFT(i)    (2 * (i) + 1)
#define HEAP_RIGHT(i)   (2 * (i) + 2)

static void heapify(uint32 *h, subinterval_t *v,
			uint32 index, uint32 size) {

	uint32 c;
	uint32 tmp;
	for (c = HEAP_LEFT(index); c < (size-1); 
			index = c, c = HEAP_LEFT(index)) {

		if (v[h[c]].error < v[h[c+1]].error)
			c++;

		if (v[h[index]].error < v[h[c]].error) {
			HEAP_SWAP(h[index], h[c]);
		}
		else {
			return;
		}
	}
	if (c == (size-1) && v[h[index]].error < v[h[c]].error) {
		HEAP_SWAP(h[index], h[c]);
	}
}

static void heap_insert(uint32 *h, subinterval_t *v, uint32 size) {
	uint32 i = size - 1;
	uint32 tmp = h[i];
	double error = v[tmp].error;

	while ((i > 0) && (v[h[HEAP_PARENT(i)]].error < error) ) {
		h[i] = h[HEAP_PARENT(i)];
		i = HEAP_PARENT(i);
	}

	h[i] = tmp;
}

static void make_heap(uint32 *h, subinterval_t *v, uint32 size) {

	int32 i;
	for (i = HEAP_PARENT(size); i >= 0; i--)
		heapify(h, v, (uint32)i, size);
}

/*-----------------------------------------------------------------------*/
#define MAX_LEVELS 30

static uint32 adaptive_run(integrate_t *aux, adaptive_t *a,
			quad_rule_t rule, refine_rule_t refine, void *ctx,
			double *endpoints, uint32 num_endpoints) {

	/* apply 'rule' to each interval between consecutive endpoints,
	   then keep improving the interval with the largest error
	   estimate until the errors sum to within the requested
	   relative error. Improving it means handing it to 'refine',
	   and bisecting it if there is no 'refine' or it declines */

	uint32 i;
	double result = 0;
	double error = 0;
	double rel_err = a->relative_error;

	if (num_endpoints < 2)
		return 1;

	if (num_endpoints >= a->num_heap_alloc) {
		a->num_heap_alloc = MAX(num_endpoints + 100,
						2 * a->num_heap_alloc);
		a->interval = (subinterval_t *)xrealloc(a->interval,
						a->num_heap_alloc *
						sizeof(subinterval_t));
		a->heap = (uint32 *)xrealloc(a->heap,
						a->num_heap_alloc *
						sizeof(uint32));
	}

	for (i = 0; i < num_endpoints - 1; i++) {
		subinterval_t *s = a->interval + i;

		s->left = endpoints[i];
		s->right = endpoints[i+1];
		s->level = 0;
		rule(ctx, s);
		result += s->result;
		error += s->error;
		a->heap[i] = i;
	}
	a->num_heap = i;

	if (error < rel_err * fabs(result)) {
		aux->result = result;
		aux->error = error;
		return 0;
	}

	make_heap(a->heap, a->interval, a->num_heap);

	while (error > rel_err * fabs(result)) {

		subinterval_t *s = a->interval + a->heap[0];
		double left = s->left;
		double right = s->right;
		uint32 level = s->level;

		if (refine != NULL) {

			/* let the rule improve this subinterval where it
			   stands, keeping what it has already spent on it */

			double old_result = s->result;
			double old_error = s->error;

			if (refine(ctx, s)) {
				result += s->result - old_result;
				error += s->error - old_error;
				heapify(a->heap, a->interval,
						0, a->num_heap);
				continue;
			}
		}

		if (level > MAX_LEVELS)
			break;

		result -= s->result;
		error -= s->error;
		s->left = left;
		s->right = 0.5 * (left + right);
		s->level = level + 1;
		rule(ctx, s);
		result += s->result;
		error += s->error;
		heapify(a->heap, a->interval, 0, a->num_heap);

		if (a->num_heap == a->num_heap_alloc) {
			a->num_heap_alloc *= 2;
			a->interval = (subinterval_t *)xrealloc(a->interval,
						a->num_heap_alloc *
						sizeof(subinterval_t));
			a->heap = (uint32 *)xrealloc(a->heap,
						a->num_heap_alloc *
						sizeof(uint32));
		}

		s = a->interval + a->num_heap;
		s->left = 0.5 * (left + right);
		s->right = right;
		s->level = level + 1;
		rule(ctx, s);
		result += s->result;
		error += s->error;
		a->heap[a->num_heap] = a->num_heap;
		a->num_heap++;
		heap_insert(a->heap, a->interval, a->num_heap);
	}

	aux->result = result;
	aux->error = error;
	return 0;
}

/*-----------------------------------------------------------------------*/
/* the DE rule, as seen by adaptive_run */

typedef struct {
	integrate_t *aux;
	integrand_t func;
	void *params;
} de_ctx_t;

static void de_rule(void *ctx, subinterval_t *range) {

	de_ctx_t *c = (de_ctx_t *)ctx;

	de_run_core(c->aux, c->func, c->params, range);
}

static uint32 de_run(integrate_t *aux, integrand_t func,
			void *params, double *endpoints,
			uint32 num_endpoints) {

	de_t *integ = (de_t *)aux->internal;
	de_ctx_t ctx;

	ctx.aux = aux;
	ctx.func = func;
	ctx.params = params;
	return adaptive_run(aux, &integ->adapt, de_rule, NULL, &ctx,
				endpoints, num_endpoints);
}

/*---------- Gauss-Patterson integrator, definite interval --------------*/

/* This is a nested family of rules of 3, 7, 15 and 31 points, each of
   which holds every node of the one below it. The family starts from
   the 3-point Gauss rule and applies the Kronrod construction to the
   whole of the previous rule rather than to a Gauss rule: given the m
   nodes x_i of the current rule, the m+1 nodes the next one adds are
   the roots of the monic polynomial E of degree m+1 for which

     integral G(x) E(x) x^k dx = 0,  k = 0..m,  G(x) = prod (x - x_i)

   The four levels are exact for polynomials of degree 5, 11, 23 and
   47, and the difference between two successive levels is an error
   estimate that costs nothing: a second weighted sum over integrand
   values already in hand. The 7-point level is the Kronrod extension
   of the 3-point Gauss rule, so it is the classical G3/K7 pair.

   Because the levels nest, raising the order of the rule applied to a
   subinterval reuses every value already computed in it, where
   bisecting the subinterval throws all of them away. So this
   integrator refines by raising the order where the subinterval
   stands, and bisects only once the 31-point level is not enough.
   That costs a third to a half fewer evaluations than the 15-point
   Kronrod rule this replaced, at the same accuracy, and the saving
   grows as the requested accuracy tightens.

   The error control has to stay global for this to be sound. Climbing
   the family on one subinterval until two of its levels agree to a
   relative tolerance is cheaper still and badly wrong: two rules too
   coarse to see a feature of the integrand agree with each other and
   not with the integral, and no local test can catch it. The lowest
   levels are the worst offenders, which is what GP_MIN_LEVEL is for.

   Unlike the DE rule above, the nodes do not cluster towards the ends
   of the interval, so this rule cannot resolve a singularity sitting
   at an endpoint. In exchange it never samples arbitrarily close to
   one either, which means the integrand can be handed a single point
   instead of a (base, offset) pair, and the callback needs no Taylor
   series to evaluate it. Use this rule for integrands that are smooth
   and bounded once the interval has been split at the places where
   they are not, and the DE rule when the endpoints are singular.

   The nodes are symmetric about the center of the interval, so only
   the non-negative half is stored: gp_x[0] is the center and the rest
   follow in the order the levels add them, so that level k uses the
   first gp_num_cached[k] of them. gp_w[k] is aligned to that prefix,
   entry 0 weighting the center and entry i the sum of the pair at
   +- gp_x[i]. The tables were generated and checked for exactness by
   polysize-work/rootopt-gk/gpgen.py */

#define GP_LEVELS 4	/* rules of 3, 7, 15 and 31 points. The
			   cached[] array of a subinterval must hold
			   gp_num_cached[GP_LEVELS-1] values, so
			   adding a level means enlarging it */

#define GP_MIN_LEVEL 1	/* the lowest level that is believed on its
			   own, and the one every subinterval starts
			   at: 7 points. Below this the rules are too
			   coarse for their agreement to mean anything,
			   and the 3-point level is here only to be
			   differenced against */

static const double gp_x[16] = {
	0.000000000000000, 0.774596669241483, 0.434243749346803,
	0.960491268708020, 0.223386686428967, 0.621102946737226,
	0.888459232872257, 0.993831963212755, 0.112488943133187,
	0.331135393257977, 0.531319743644376, 0.702496206491527,
	0.836725938168869, 0.929654857429740, 0.981531149553740,
	0.999098124967668 };

static const double gp_w3[2] = {
	0.888888888888889, 0.555555555555556 };

static const double gp_w7[4] = {
	0.450916538658474, 0.268488089868333, 0.401397414775962,
	0.104656226026467 };

static const double gp_w15[8] = {
	0.225510499798207, 0.134415255243784, 0.200628529376989,
	0.051603282997080, 0.219156858401587, 0.171511909136391,
	0.092927195315125, 0.017001719629940 };

static const double gp_w31[16] = {
	0.112755256720769, 0.067207754295991, 0.100314278611796,
	0.025807598096177, 0.109578421055925, 0.085755920049990,
	0.046462893261758, 0.008434565739321, 0.111956873020953,
	0.105669893580235, 0.093627109981264, 0.076879620499004,
	0.056979509494123, 0.035957103307129, 0.016446049854388,
	0.002544780791562 };

static const double * const gp_w[GP_LEVELS] = {
		gp_w3, gp_w7, gp_w15, gp_w31 };
static const uint32 gp_num_cached[GP_LEVELS] = { 2, 4, 8, 16 };

typedef struct {
	adaptive_t adapt;	/* subdivision of the interval */
} gp_t;

/*-----------------------------------------------------------------------*/
static void gp_init(integrate_t *aux, double relative_error) {

	gp_t *integ = (gp_t *)xmalloc(sizeof(gp_t));

	adaptive_init(&integ->adapt, relative_error);
	aux->internal = (void *)integ;
}

/*-----------------------------------------------------------------------*/
static void gp_free(integrate_t *aux) {

	gp_t *i = (gp_t *)(aux->internal);
	adaptive_free(&i->adapt);
	free(i);
	aux->internal = NULL;
}

/*-----------------------------------------------------------------------*/
typedef struct {
	integrand_single_t func;
	void *params;
} gp_ctx_t;

static void gp_level(gp_ctx_t *c, subinterval_t *range, uint32 level) {

	/* apply the level'th rule of the family to one subinterval,
	   evaluating the integrand only at the nodes this level adds to
	   the ones the subinterval already holds, and differencing
	   against the level below for the error estimate. Every level
	   used is at least GP_MIN_LEVEL, so there is always one below */

	integrand_single_t func = c->func;
	void *params = c->params;
	double *cached = range->cached;
	const double *w = gp_w[level];
	uint32 num_cached = gp_num_cached[level];
	double center = 0.5 * (range->left + range->right);
	double half_width = 0.5 * (range->right - range->left);
	double curr = 0.0;
	double prev = 0.0;
	uint32 i;

	for (i = range->num_cached; i < num_cached; i++) {
		if (i == 0) {
			cached[0] = func(center, params);
		}
		else {
			double offset = half_width * gp_x[i];

			cached[i] = func(center - offset, params) +
					func(center + offset, params);
		}
	}
	range->num_cached = num_cached;
	range->rule_level = level;

	for (i = 0; i < num_cached; i++)
		curr += w[i] * cached[i];

	w = gp_w[level - 1];
	num_cached = gp_num_cached[level - 1];
	for (i = 0; i < num_cached; i++)
		prev += w[i] * cached[i];

	range->result = curr * half_width;
	range->error = fabs(curr - prev) * half_width;
}

/*-----------------------------------------------------------------------*/
static void gp_rule(void *ctx, subinterval_t *range) {

	/* a subinterval reaches here either new or freshly bisected, so
	   it has nothing cached yet */

	range->num_cached = 0;
	gp_level((gp_ctx_t *)ctx, range, GP_MIN_LEVEL);
}

/*-----------------------------------------------------------------------*/
static uint32 gp_refine(void *ctx, subinterval_t *range) {

	/* raise the order of the rule in place, reusing every value the
	   subinterval holds. Once the family runs out the caller has to
	   bisect instead, and that does throw them away */

	if (range->rule_level + 1 >= GP_LEVELS)
		return 0;

	gp_level((gp_ctx_t *)ctx, range, range->rule_level + 1);
	return 1;
}

/*-----------------------------------------------------------------------*/
static uint32 gp_run(integrate_t *aux, integrand_single_t func,
			void *params, double *endpoints,
			uint32 num_endpoints) {

	gp_t *integ = (gp_t *)aux->internal;
	gp_ctx_t ctx;

	ctx.func = func;
	ctx.params = params;
	return adaptive_run(aux, &integ->adapt, gp_rule, gp_refine, &ctx,
				endpoints, num_endpoints);
}

/*------------------------- external interface --------------------------*/

void integrate_init(integrate_t *aux, 
			double relative_error,
			enum integrator_type type) {

	aux->type = type;
	if (type == double_exponential)
		de_init(aux, relative_error);
	else if (type == gauss_patterson)
		gp_init(aux, relative_error);
}

void integrate_free(integrate_t *aux) {

	if (aux->type == double_exponential)
		de_free(aux);
	else if (aux->type == gauss_patterson)
		gp_free(aux);
}

uint32 integrate_run(integrate_t *aux, 
			integrand_t func, void *params,
			double *endpoints, uint32 num_endpoints) {

	aux->result = 0.0;
	aux->error = 0.0;
	if (aux->type == double_exponential)
		return de_run(aux, func, params, 
				endpoints, num_endpoints);
	return 1;
}

uint32 integrate_run_single(integrate_t *aux,
				integrand_single_t func, void *params,
				double *endpoints, uint32 num_endpoints) {

	aux->result = 0.0;
	aux->error = 0.0;
	if (aux->type == gauss_patterson)
		return gp_run(aux, func, params,
				endpoints, num_endpoints);
	return 1;
}
