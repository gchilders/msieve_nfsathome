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

#ifndef _STAGE2_H_
#define _STAGE2_H_

#include <poly_skew.h>

#ifdef __cplusplus
extern "C" {
#endif

/*-----------------------------------------------------------------------*/
/* state for optimizing the low rotation coefficients of a degree 4,
   5 or 6 polynomial as a closest vector problem (optimize_cvp.c). Only
   the leading entries of the arrays are used; they are sized by
   MAX_VARS to match the common least squares routines.

   degree is the polynomial degree the search was initialized for
   (0 if the CVP does not handle it); the least squares problems
   have rows = degree+1 rows and cols = degree-3 columns, one per
   rotation coefficient. weights points to the weights W of the
   radial L2 norm (zero beyond rows x rows), and log_ball is the log
   of the volume of the unit ball in cols dimensions. lt[][] is L, 
   the upper triangular Cholesky factor of W (W = L'L), and is 
   computed once by cvp_search_init.
   g[] and lin are the rational polynomial for the current call.
   best_poly[] is the best polynomial found so far, with norm best
   at skew best_skew; start[] is the polynomial the lattice search
   is centered on, and base[], cand[] and tmp are scratch space */

typedef struct {
	uint32 degree;
	uint32 rows;
	uint32 cols;
	const double (*weights)[MAX_VARS];
	double log_ball;
	double lt[MAX_VARS][MAX_VARS];
	double g[2];
	mpz_t *lin;
	mpz_t start[MAX_VARS];
	mpz_t base[MAX_VARS];
	mpz_t cand[MAX_VARS];
	mpz_t best_poly[MAX_VARS];
	mpz_t tmp;
	double best;
	double best_skew;
} cvp_search_t;

void cvp_search_init(cvp_search_t *cs, uint32 degree);
void cvp_search_free(cvp_search_t *cs);

/*-----------------------------------------------------------------------*/
/* state for the joint search over translation and the rotation 
   coefficient q = c_{d-3} of a degree d polynomial pair 
   (optimize_joint.c). Candidates (q = n/d with f scaled by d, 
   translation u) are scored cheaply and the best JOINT_HEAP_SIZE
   are kept in a heap for the CVP pass; on stage 1 hits of 100 to 
   232 digits a heap of 1000 changed no output, and 50 is the 
   smallest that changed none either. in_poly[] and in_lin[] are 
   the input pair. fracs holds the candidate
   values of q, without duplicates and in the order they were 
   generated; each entry is JOINT_FRAC_WORDS words (d, then the 
   low and high halves of n). cands holds every candidate (n, d, u) 
   scored so far, as JOINT_CAND_WORDS words (d, then the halves 
   of n and u), so that duplicates are skipped. kmax bounds the 
   translation, and room_norm_exp and room_skew_exp are the 
   exponents of the norm and the skew in the room estimate that 
   orders the heap; all three depend on the degree. The res_ 
   values are scratch space for the resultant in q: the 
   coefficients in u of the two equations, their Sylvester 
   matrix, its determinant at each sample q and the interpolated 
   coefficients. poly[], lin[] and the tmp values are scratch 
   space; proj_poly is a copy of a candidate polynomial for 
   computing its projective alpha */

#define JOINT_HEAP_SIZE 50

typedef struct {
	int64 n;
	uint32 d;
	int64 u;
	double score;
	double skew;
} joint_cand_t;

typedef struct {
	uint32 num_entries;
	joint_cand_t entries[JOINT_HEAP_SIZE];
} joint_heap_t;

/* the resultant in q has at most this degree (each row of the 
   Sylvester matrix is linear in q) */

#define JOINT_RES_DEGREE 5

typedef struct {
	mpz_t in_poly[MAX_POLY_DEGREE + 1];
	mpz_t in_lin[2];
	mpz_t poly[MAX_POLY_DEGREE + 1];
	mpz_t lin[2];
	mpz_t tmp, tmp2, tmp3;
	mpz_t res_e1[3];
	mpz_t res_e2[4];
	mpz_t res_syl[5][5];
	mpz_t res_val[JOINT_RES_DEGREE + 1];
	mpz_t res_coef[JOINT_RES_DEGREE + 1];
	double kmax;
	double room_norm_exp;
	double room_skew_exp;
	joint_heap_t heap;
	hashtable_t fracs;
	hashtable_t cands;
	mpz_poly_t proj_poly;
} optimize_joint_t;

void optimize_joint_init(optimize_joint_t *j);
void optimize_joint_free(optimize_joint_t *j);

/*-----------------------------------------------------------------------*/
/* one size-optimized polynomial pair: norm is the square root of 
   its radial norm at the given skew, score the joint search's score
   (optimize_joint_score), eff_norm the effective norm exp(score/2) 
   that the stage 2 bound applies to, and n/d the rotation 
   coefficient c_{d-3} the joint search used for it */

typedef struct {
	mpz_t poly[MAX_POLY_DEGREE + 1];
	mpz_t lin[2];
	double norm;
	double skew;
	double score;
	double eff_norm;
	double room;
	double alpha_proj;
	int64 n;
	uint32 d;
} sizeopt_out_t;

#define MAX_SIZEOPT_OUT 8

/*-----------------------------------------------------------------------*/
/* data used in the current polynomial; gmp_dpow[] is the table of
   powers of d for expanding a stage 1 hit, and out[] holds the 
   num_out outputs of size optimization, best first */

typedef struct {
	mpz_t gmp_dpow[MAX_POLY_DEGREE + 1];
	mpz_t gmp_a[MAX_POLY_DEGREE + 1];
	mpz_t gmp_b[MAX_POLY_DEGREE + 1];
	mpz_t gmp_lina[2];
	mpz_t gmp_linb[2];
	mpz_t gmp_help1;
	mpz_t gmp_help2;
	mpz_t gmp_help3;
	mpz_t gmp_help4;
	mpz_t gmp_p;
	mpz_t gmp_d;

	cvp_search_t cvp;
	optimize_joint_t joint;

	sizeopt_out_t out[MAX_SIZEOPT_OUT];
	uint32 num_out;
} curr_poly_t;

/*-----------------------------------------------------------------------*/
/* data for rating polynomial yield */

typedef struct {
	integrate_t integ_aux;
	dickman_t dickman_aux;
} assess_t;

void assess_init(assess_t *a);

void assess_free(assess_t *a);

uint32 stage2_root_score(uint32 deg1, mpz_t *coeff1, 
       			uint32 prime_bound, double *score,
       			uint32 projective_only);

/*-----------------------------------------------------------------------*/
/* routines for optimizing polynomial size */

#define VAR_S 0
#define VAR_T 1

/* size optimization of the polynomial pair in data->gmp_a and
   data->gmp_lina by the joint search (optimize_joint), for degrees
   4 to 6; the outputs go to data->out[], and their number is 
   returned (0 for other degrees) */

uint32 optimize_initial(curr_poly_t *data, uint32 deg);

/* optimization of only the skew of the pair in data->gmp_a and 
   data->gmp_lina, with the norms and alpha_proj of sizeopt_out_t */

void optimize_skew(curr_poly_t *data, uint32 deg, double *pol_norm,
			double *eff_norm, double *alpha_proj);

double optimize_basic(dpoly_t *apoly, double *best_skewness,
				double *best_translation);

/* integer rotation c0..c(d-4) of a degree d (4, 5 or 6) polynomial 
   that minimizes the L2 norm, as a closest vector problem, using
   c->cvp; modifies c->gmp_a and *skew, returns the norm */

double optimize_cvp(curr_poly_t *c, double *skew);

/* L2 norm of a polynomial at its optimal skew, for the degree cs
   was initialized for (4, 5 or 6); s0 is a scale for the search,
   which is global */

double cvp_best_skew(cvp_search_t *cs, mpz_t *poly, double s0, 
			double *skew);

/* the same, but when the norm could have several local minima in
   the skew it only finds one of them; for ranking many candidates */

double cvp_best_skew_fast(cvp_search_t *cs, mpz_t *poly, double s0, 
			double *skew);

/* log of the number of integer rotations c0..c(d-4) of a degree d
   polynomial (with norm 'norm' at skew 'skew') whose norm at
   their own optimal skew is at most budget * norm; cs must have
   been initialized for degree d */

double cvp_log_room(cvp_search_t *cs, mpz_t *poly, mpz_t *lin,
		double norm, double skew, double budget);

/* joint search over translation and c_{d-3} for the degree d pair
   in c->gmp_a and c->gmp_lina (d = 4, 5 or 6, as set by c->cvp), 
   followed by the CVP pass. The best candidates by score 
   (optimize_joint_score), at most one per value of c_{d-3}, go to 
   c->out[]; returns how many. c->gmp_a and c->gmp_lina are left 
   holding the best */

uint32 optimize_joint(curr_poly_t *c);

/* the joint search's score of a pair with the given norm (the 
   square of the radial size) at the given skew: log(norm) 
   adjusted for the projective part of alpha and for the room
   the root sieve will have to rotate (cvp_log_room); smaller 
   is better. *room and *proj are set */

double optimize_joint_score(curr_poly_t *c, mpz_t *poly, mpz_t *lin,
			double norm, double skew, double *room, 
			double *proj);

/*-----------------------------------------------------------------------*/
/* data for the root sieve */

#define MAX_SIEVE_PRIME 100
#define ROOT_HEAP_SIZE 200
#define LOG_SCALE_FACTOR 1000
#define ROOT_SCORE_COARSE_MIN (-4.0)

typedef struct {
	uint16 resclass;
	uint16 start;
	uint16 step;
} sieve_root_t;

typedef struct {
	uint32 power;
	uint32 num_roots;
	double root_contrib;
	uint16 sieve_contrib;
	sieve_root_t *roots;
} sieve_power_t;

typedef struct {
	uint32 prime;
	uint32 num_powers;
	sieve_power_t *powers;

	uint32 contrib_array_size;
	uint32 contrib_array_offset;
	uint16 *contrib_array;
} sieve_prime_t;

typedef struct {
	mpz_t x;
	mpz_t y;
	int64 z;
	double score;
} rotation_t;

typedef struct {
	uint32 num_entries;
	uint32 max_entries;
	rotation_t *entries;
	void *extra;
} root_heap_t;

/* definitions for root sieve */

#define MAX_CRT_FACTORS 10

typedef struct {
	uint16 score;
	uint64 x;
	uint64 y;
	uint64 z;
} lattice_t;

#define MAX_ROOTS 64

typedef struct {
	uint8 power;
	uint8 num_roots;
	uint16 score[MAX_ROOTS];
	uint8 roots[MAX_ROOTS][3];
} hit_t;


void compute_lattices(hit_t *hitlist, uint32 num_lattice_primes,
			lattice_t *lattices, uint64 lattice_size,
			uint32 num_lattices, uint32 dim);
void compute_line_size(double max_norm, dpoly_t *apoly,
		  double dbl_p, double dbl_d, double direction[3],
		  double last_line_min_in, double last_line_max_in,
		  double *line_min, double *line_max);


/* sieve for selecting XYZ triplets */

typedef struct {
	uint64 lattice_size;
	sieve_prime_t lattice_primes[MAX_CRT_FACTORS];
	uint32 num_lattice_primes;

	uint32 num_lattices;
	lattice_t *lattices;

	int64 z_base;
	uint32 z_blocks;
	double *y_line_min;
	double *y_line_max;
} sieve_xyz_t;

void sieve_xyz_alloc(sieve_xyz_t *xyz);
void sieve_xyz_free(sieve_xyz_t *xyz);

/* root sieve for selecting XY planes */

typedef struct {
	uint64 lattice_size;
	sieve_prime_t lattice_primes[MAX_CRT_FACTORS];
	uint32 num_lattice_primes;

	mpz_t y_base;
	uint32 y_blocks;

	mpz_t mp_lattice_size;
	double dbl_lattice_size;

	/* degree 6 only */
	uint16 curr_score;
	dpoly_t apoly;
	mpz_t crt0;
	mpz_t crt1;
	mpz_t resclass_x;
	mpz_t resclass_y;
	mpz_t tmp1, tmp2, tmp3, tmp4;

	/* degree 4 and 5 only */
	uint32 num_lattices;
	lattice_t *lattices;
	double *x_line_min;
	double *x_line_max;

} sieve_xy_t;

void sieve_xy_alloc(sieve_xy_t *xy);
void sieve_xy_free(sieve_xy_t *xy);


/* root sieve for selecting X lines */

typedef struct {
	uint64 lattice_size;
	sieve_prime_t lattice_primes[MAX_CRT_FACTORS];
	uint32 num_lattice_primes;

	dpoly_t apoly;

	double last_line_min;
	double last_line_max;
	uint16 curr_score;

	mpz_t x_base;
	uint32 x_blocks;

	mpz_t mp_lattice_size;
	double dbl_lattice_size;
	mpz_t crt0;
	mpz_t crt1;
	mpz_t resclass;
	mpz_t tmp1;
} sieve_x_t;

void sieve_x_alloc(sieve_x_t *x);
void sieve_x_free(sieve_x_t *x);

#define UNROLL 4
#define DEFAULT_BLOCK_SIZE  8192

typedef struct {
	poly_rootopt_t *data;

	uint32 num_primes;
	sieve_prime_t *primes;

	double sieve_bias; 
	double random_root_score;

	uint16 *sieve_block;

	dpoly_t apoly;
	double dbl_p;
	double dbl_d;
	double max_norm;

	root_heap_t root_heap;

	sieve_xyz_t xyzdata;
	sieve_xy_t xydata;
	sieve_x_t xdata;

	mpz_t curr_x, curr_y;
	int64 curr_z;
} root_sieve_t;

void root_sieve_init(root_sieve_t *rs);
void root_sieve_free(root_sieve_t *rs);

uint64 find_lattice_size_z(double line_length);
void sieve_xyz_run_deg6(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);

uint64 find_lattice_size_y(double line_length);
void sieve_xy_run_deg5(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);
void sieve_xy_run_deg6(root_sieve_t *rs);

uint64 find_lattice_size_x(mpz_t prev_lattice_size,
				double line_length);
void sieve_x_run_deg4(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);
void sieve_x_run_deg5(root_sieve_t *rs);
void sieve_x_run_deg6(root_sieve_t *rs);

void root_sieve_line(root_sieve_t *rs);

void save_rotation(root_heap_t *heap, mpz_t x, mpz_t y,
		int64 z, float score);

/*-------------------------------------------------------------------------*/

/* data for optimizing a single (ad, p, d) triplet */

typedef struct {
	curr_poly_t *curr_poly;  /* owned by the enclosing thread state */
	root_sieve_t root_sieve;
	assess_t assess;
	double size_cutoff;
} stage2_curr_data_t;

/* the private state of one stage 2 worker thread. Size and
   root optimization share one curr_poly_t, so a polynomial
   that size optimization leaves there can be root-optimized
   in place; the root optimization part is only initialized
   if root optimization is used */

typedef struct {
	curr_poly_t poly;
	stage2_curr_data_t rootopt;
} stage2_thread_t;

/* root optimization of the polynomial in s->curr_poly, using
   the state of one thread (s) and the shared configuration
   in data */

void root_sieve_run(poly_rootopt_t *data, stage2_curr_data_t *s,
			double curr_norm, double alpha_proj);

void optimize_final(mpz_t x, mpz_t y, int64 z, poly_rootopt_t *data,
			stage2_curr_data_t *s);

#ifdef __cplusplus
}
#endif

#endif /* !_STAGE2_H_ */
