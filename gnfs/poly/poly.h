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

#ifndef _GNFS_POLY_POLY_H_
#define _GNFS_POLY_POLY_H_

#include <common.h>
#include <dd.h>
#include <ddcomplex.h>
#include <integrate.h>
#include <polyroot.h>
#include "gnfs.h"

#ifdef __cplusplus
extern "C" {
#endif

#if MAX_POLY_DEGREE < 6
#error "Polynomial generation assumes degree <= 6 allowed"
#endif

/* parameters */
typedef struct {
	double digits;
	double stage1_norm;
	double stage2_norm;
	double final_norm;
	uint32 deadline;
} poly_param_t;

/* used if polynomials will ever be generated in parallel */
#define POLY_HEAP_SIZE 1

/* when analyzing a polynomial's root properties, the
   bound on factor base primes that are checked */
#define PRIME_BOUND 2000

typedef struct {
	mpz_poly_t rpoly;
	mpz_poly_t apoly;
	double size_score;
	double root_score;
	double combined_score;
	double skewness;
	uint32 num_real_roots;
} poly_select_t;

/* main structure for poly selection */

typedef struct {
	poly_select_t *heap[POLY_HEAP_SIZE];
	uint32 heap_num_filled;

	integrate_t integ_aux;
	integrate_t murphy_aux;
	dickman_t dickman_aux;
} poly_config_t;

void poly_config_init(poly_config_t *config);
void poly_config_free(poly_config_t *config);

#define SIZE_EPS 1e-6

/* The Murphy integrand is a product of two values of Dickman's rho,
   so it is bounded by 1 and has no singularity anywhere; splitting
   the interval at the roots of the polynomials is what makes it
   smooth, and past that the Gauss-Patterson rule converges on it
   quickly. At a tolerance of 1e-2 the worst error over a million
   degree 4 scores and ninety thousand each of degree 5 and 6 was
   0.33%, 0.28% and 0.29%, against the same rule at 1e-9, and no
   single score anywhere was off by as much as 1%. The
   double-exponential rule this replaced scored 0.16% and 0.85% at
   degrees 5 and 6 at SIZE_EPS, so the two are of the same accuracy
   to within which degree you ask about, and this one gets there
   with a fraction of the integrand evaluations. The score only has
   to rank candidates, and loosening the tolerance further does
   start to matter: at 3e-2 the degree 5 worst error was already
   1.05% */

/* the root sieve ranks candidates with murphy_aux, where 1% is
   enough to order them and the integration is on the critical
   path; reported scores need more than that (cado's MurphyE at a
   converged sample count sits 0.27% away from a 1% integration on
   the degree 6 corpus, and 2.6% away on one hit), so the reporting
   integrator in poly_config_init uses MURPHY_EPS_FINAL instead.
   Tightening it costs nothing measurable: it runs once per saved
   polynomial, not once per candidate. */
#define MURPHY_EPS 1e-2
#define MURPHY_EPS_FINAL 1e-6

/* main routines */

void get_poly_params(msieve_obj *obj, mpz_t n,
			uint32 *degree_out, 
			poly_param_t *params_out);

void find_poly_core(msieve_obj *obj, mpz_t n,
			poly_param_t *params,
			poly_config_t *config,
			uint32 degree);

typedef struct {
	uint32 degree;
	double coeff[MAX_POLY_DEGREE + 1];
} dpoly_t;

typedef struct {
	uint32 degree;
	dd_t coeff[MAX_POLY_DEGREE + 1];
} ddpoly_t;

uint32 analyze_poly_size(integrate_t *integ_aux,
			ddpoly_t *rpoly, ddpoly_t *apoly, 
			double *result);

uint32 analyze_poly_murphy(integrate_t *murphy_aux, dickman_t *dickman_aux,
			ddpoly_t *rpoly, double root_score_r,
			ddpoly_t *apoly, double root_score_a,
			double skewness, double *result,
			uint32 *num_real_roots);

/* analyze_poly_murphy split so a caller optimizing over skewness and
   translation can find the roots once (they only shift with the
   translation) and reuse them; see analyze_poly_murphy_run */

uint32 analyze_poly_murphy_roots(ddpoly_t *rpoly, ddpoly_t *apoly,
			dd_complex_t *roots, uint32 *num_real_roots);

void analyze_poly_murphy_run(integrate_t *murphy_aux, dickman_t *dickman_aux,
			ddpoly_t *rpoly, double root_score_r,
			ddpoly_t *apoly, double root_score_a,
			dd_complex_t *roots, double root_shift,
			double skewness, double *result);

uint32 analyze_poly_roots(mpz_poly_t *poly, uint32 prime_bound,
				double *result);

uint32 analyze_poly_roots_projective(mpz_poly_t *poly, 
				uint32 prime_bound,
				double *result);

/* a fast approximation to analyze_poly_roots_projective, using
   only p = 2, 3, 5, 7 and powers up to 2^8, 3^5, 5^3, 7^2 */

uint32 analyze_poly_roots_projective_approx(mpz_poly_t *poly, 
					double *result);

void get_poly_combined_score(poly_select_t *poly);

void analyze_poly(poly_config_t *config, poly_select_t *poly);

void save_poly(poly_config_t *config, poly_select_t *poly);

#ifdef __cplusplus
}
#endif

#endif /* _GNFS_POLY_POLY_H_ */
