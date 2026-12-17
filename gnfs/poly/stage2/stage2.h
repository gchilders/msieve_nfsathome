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

/* weight W_ij of the radial norm, for degrees 4 to 6 */

double cvp_radial_weight(uint32 degree, uint32 i, uint32 j);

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
	integrate_t integ_aux;	/* the size score, double exponential */
	integrate_t murphy_aux;	/* the Murphy score, Gauss-Patterson */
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

/* the sieve's alpha covers only primes up to MAX_SIEVE_PRIME, so
   its heap holds ROOT_HEAP_WIDEN times the ROOT_HEAP_SIZE
   candidates that get the full optimize_final; those are the best
   by log(size) plus the alpha to ROOT_RESCORE_BOUND */

#ifndef ROOT_HEAP_WIDEN
#define ROOT_HEAP_WIDEN 10
#endif
#ifndef ROOT_RESCORE_BOUND
#define ROOT_RESCORE_BOUND 500
#endif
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
	uint32 period;		/* a period of the line's array (a power
				   of the prime, 1 if it is constant) */
} sieve_prime_t;

/*-------------------------------------------------------------------------*/
/* The pass sieve (root_sieve_line.c), the core shared by the line
   sieve and the degree 5 lattice sieve. A line of points is
   sieved as a list of passes, each a periodic pattern of exact
   16-bit scores: one prime's, or the sum of several primes'
   (merged, of period the product of theirs; see
   group_sieve_passes). The scores are sieved as bytes: each
   pattern less its minimum, rounded to the nearest multiple of a
   step D, with D chosen so the passes' ranges sum to PASS_Q_SPAN
   steps, and added with saturation into blocks of block_size
   points. Each pass's wheel is one period of its byte pattern
   followed by a block's worth of overhang, so each block adds it
   in one run from the pass's place, which carries over from
   block to block. Rounding moves
   each pass by at most D/2, so a point of exact score s has a
   byte sum Q >= pass_sieve_qmin(ps, s); a group of PASS_SCAN
   points with no such Q can be skipped (pass_group_any), and the
   groups that pass get their exact scores from the patterns.

   Per line the caller adds its passes (pass_sieve_add for a
   pattern it keeps, pass_sieve_add_sum to merge several), and
   quantizes them and builds their wheels (pass_sieve_quant); for
   each interval of the line it sets the passes' places at the
   interval's first point (pass_sieve_start) and sieves it a block
   at a time (pass_sieve_block), each block at most block_size
   points */

#define PASS_SCAN 16		/* points per skip test */
#define PASS_Q_SPAN 255		/* the byte range */
#define PASS_MEMBERS_MAX 4	/* primes per merged pass */

typedef struct {
	const uint16 *pat;	/* M exact scores, buf or the caller's */
	uint32 M;
	uint16 *buf;		/* a merged pattern */
	uint8 *pat8;		/* M byte scores */
	uint8 *wheel8;		/* pat8 and a block of overhang */
	uint32 r, blk_r;	/* pattern place of the next block, and
				   of the current block's first point */
	uint32 step;		/* block size mod M */
	uint32 cap, cap8, capw;	/* allocated in buf, pat8, wheel8 */
} sieve_pass_t;

typedef struct {
	uint32 num_passes;
	sieve_pass_t pass[MAX_SIEVE_PRIME];
	uint32 D, H, MN;	/* the step, the rounding slack and the
				   sum of the minima */
	uint32 block_size;	/* points per block */
	uint8 *block;		/* the current block's byte sums */
} pass_sieve_t;

void pass_sieve_init(pass_sieve_t *ps, msieve_obj *obj);
void pass_sieve_free(pass_sieve_t *ps);
void pass_sieve_add(pass_sieve_t *ps, const uint16 *pat, uint32 M);
void pass_sieve_add_sum(pass_sieve_t *ps, const uint16 * const *pats,
			const uint32 *pers, uint32 num, uint32 prod);
void pass_sieve_quant(pass_sieve_t *ps);
void pass_sieve_start(pass_sieve_t *ps, int64 start);
void pass_sieve_block(pass_sieve_t *ps, uint32 len);
void pass_sieve_exact(pass_sieve_t *ps, uint32 x, uint32 n, 
			uint16 *out);

/* the smallest byte sum of a point whose exact score is at least
   score (0 if any may be) */

static INLINE uint32
pass_sieve_qmin(pass_sieve_t *ps, int64 score)
{
	int64 x = score - (int64)ps->MN - (int64)ps->H;

	if (x <= 0)
		return 0;
	return (uint32)MIN((x + ps->D - 1) / ps->D, 255);
}

/* whether any of the PASS_SCAN byte sums at g (aligned to 16
   bytes) is at least qmin */

#if defined(HAS_SSE2) && (defined(__SSE2__) || defined(_M_X64) || \
		(defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define PASS_SSE2
#endif

static INLINE uint32
pass_group_any(const uint8 *g, uint32 qmin)
{
#if defined(PASS_SSE2)
	__m128i v = _mm_load_si128((const __m128i *)g);

	return _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v,
			_mm_set1_epi8((char)(uint8)qmin)), v)) != 0;
#else
	uint32 t, any = 0;

	for (t = 0; t < PASS_SCAN; t++)
		any |= (g[t] >= qmin);
	return any;
#endif
}

typedef struct {
	mpz_t x;
	mpz_t y;
	int64 z;
	double score;
	double log_size;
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
/* the size model of the root sieve (root_sieve_util.c). One
   (skew, translation) point of the model: there the squared size 
   of the polynomial rotated by (x, y) is q + 2*(bx*x + by*y) + 
   axx*x^2 + 2*axy*x*y + ayy*y^2 */

typedef struct {
	double s, t;
	double q, bx, by;
	double axx, axy, ayy;
} size_point_t;

/* the grid points with nonempty ellipses, num_points of them with
   alloc allocated, for rotations of coeff[] by gx[] and (if dim
   is 2) gy[]. With one rotation, (best_s, best_t) is the grid
   point with the smallest minimum size best_fmin, and last_fmin
   is scratch */

typedef struct {
	size_point_t *points;
	uint32 num_points;
	uint32 alloc;
	double best_fmin, best_s, best_t;
	double last_fmin;
	uint32 degree;
	uint32 dim;
	double coeff[MAX_POLY_DEGREE + 1];
	double gx[MAX_POLY_DEGREE + 1];
	double gy[MAX_POLY_DEGREE + 1];
} size_model_t;

void size_model_free(size_model_t *m);

/* build the model of the rotations by gx (and gy if not NULL)
   of apoly whose size is at most max_norm */

void size_model_build(size_model_t *m, dpoly_t *apoly, 
		double *gx, double *gy, double max_norm);

/* the range of x for rotations (x, y) with size at most max_norm,
   which is at most the norm the model was built for; an empty 
   range has line_min >= line_max */

void size_model_range(size_model_t *m, double max_norm, double y,
		double *line_min, double *line_max);

/* the same for a model with one rotation (gy NULL), with the 
   ends of the range refined beyond the grid */

void size_model_line(size_model_t *m, double max_norm,
		double *line_min, double *line_max);

/* the rotation coefficients of (dx + dy*x + dz*x^2) * (p*x - d) */

void size_rotation(double *g, double dbl_p, double dbl_d, 
		double direction[3]);

/* size_model_build and size_model_line for the rotation 
   in direction[] */

void compute_line_size(size_model_t *m, double max_norm, 
		dpoly_t *apoly, double dbl_p, double dbl_d, 
		double direction[3], double *line_min, 
		double *line_max);

/* the size of apoly minimized over skew and translation */

double size_min(dpoly_t *apoly, double *best_skew, double *best_xlate);
double size_min_from(dpoly_t *apoly, double u, double t, double *best_skew,
			double *best_xlate);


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
	int64 apoly_z;		/* the plane c2 that apoly is on */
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

/* the root sieves add each prime's contributions to a block of
   16-bit scores from a contribution array that repeats the prime's
   pattern UNROLL times, consumed in words of UNROLL scores so that
   the array's period is a whole number of words. No score reaches
   2^16.

   The inner loop is left to the compiler: on the rootsize corpus a
   plain loop beat SSE2 intrinsics (aligned or not, unrolled by hand
   or not) by 15-40%, in -march=native and generic x86-64 builds
   alike, and UNROLL 4 beat 1 and 8. That replaced the MMX loop of
   the line sieve, and its emms */

#ifndef UNROLL
	#define UNROLL 4
#endif
#define DEFAULT_BLOCK_SIZE  8192

/* the multiple precision state of the degree 5 lattice sieve's
   coset construction (root_lattice_deg5.c), set up once with the
   root sieve. A coset's conditions are combined by CRT into
   c0 + Rr*c1 = Cc mod Q1 (one root per prime) and (c0, c1) =
   (A, B) mod P2 (two roots), and from those its lines: c1 =
   B + k*P2, c0 = base + k*delta mod step = Q1*P2 */

typedef struct {
	mpz_t x, m;		/* residue and modulus being combined */
	mpz_t inv, tmp;
} coset_scratch_t;

typedef struct {
	mpz_t Q1, Rr, Cc;	/* one-root conditions */
	mpz_t P2, A, B;		/* class conditions */
	mpz_t step, base, delta;
} coset_work_t;

typedef struct {
	coset_scratch_t scratch;
	coset_work_t work;
} coset_t;

void coset_init(coset_t *cs);
void coset_free(coset_t *cs);

/* degree 6: a region of rotations (c0 + c1*x + c2*x^2) * g as a
   union of ellipsoids (root_lattice_deg5.c). At fixed (skew,
   translation) the squared size is a quadratic in the rotation, so
   the rotations within the bound form an exact ellipsoid; a region
   keeps a few of these, seeded at the optima of planes c2 = z and
   of lines across them. The lattice sieve builds one per cap; the
   line sieve grows one as its bound rises, since an ellipsoid stays
   valid at any bound (only its radius changes) */

#define ELL_NMAX 7

typedef struct {
	double st[2];		/* (log skew, translation / skew) */
	double v[ELL_NMAX];	/* L * scaled f, W = L'L the weights */
	double m[3][ELL_NMAX];	/* L * scaled x^k * g */
	double zlo, zhi;	/* its c2 range at the bound */
} ell_t;

typedef struct {
	uint32 n;		/* coefficients */
	double bound;		/* squared size bound */
	uint32 num, alloc;
	ell_t *e;
	int64 zlo, zhi;		/* the planes within the bound when
				   last grown */

	/* the c0 interval forms of the ellipsoids covering one
	   plane (5 numbers each), for the line sieve's x lines */
	uint32 form_valid;
	int64 form_z;
	uint32 num_form, form_alloc;
	double *form;
} ell_region_t;

void ell_region_free(ell_region_t *R);

/* add ellipsoids for the squared bound 'bound' (seeding at most
   max_planes planes) to R, which keeps the ones it has */

void ell_region_grow(ell_region_t *R, curr_poly_t *c, double initial_norm,
			double bound, uint32 max_planes);

/* change R's bound without adding ellipsoids */

void ell_region_set_bound(ell_region_t *R, double bound);

/* the hull of the ellipsoids' ranges of multiples t of the rotation
   dir[] from the rotation base[], as whole numbers; returns zero
   (and line_min = line_max = 0) if empty */

uint32 ell_region_range(ell_region_t *R, const double base[3],
			const double dir[3], double *line_min,
			double *line_max);

/* an upper bound on the squared size of the rotation c[]: its
   smallest value at the ellipsoids' (skew, translation), returned
   with that log skew u and translation t */

double ell_region_size(ell_region_t *R, const double c[3], double *u,
			double *t);

typedef struct {
	poly_rootopt_t *data;

	uint32 num_primes;
	sieve_prime_t *primes;

	double sieve_bias; 
	double random_root_score;

	uint16 *sieve_block;
	pass_sieve_t pass_sieve;	/* the passes of the line and lattice
					   sieves, allocated once (pass_sieve_init) */
	uint32 line_bias;	/* the line's primes with no pass */

	dpoly_t apoly;
	double dbl_p;
	double dbl_d;
	double max_norm;
	double min_norm;	/* rotations at or below this size are
				   left out (another sieve covers them) */

	root_heap_t root_heap;
	size_model_t size_model;

	sieve_xyz_t xyzdata;
	sieve_xy_t xydata;
	sieve_x_t xdata;

	mpz_t curr_x, curr_y;
	int64 curr_z;

	/* the sieve scores affine roots only, and the projective
	   part of alpha is not quite fixed: rotation changes the
	   coefficient that enters the projective roots mod p^4.
	   Candidates are scored with the change in its fast
	   approximation; curr_poly holds the unrotated polynomial,
	   proj_base its approximate projective alpha and
	   proj_poly the scratch rotated copy */

	curr_poly_t *curr_poly;
	mpz_poly_t proj_poly;
	mpz_t proj_tmp;
	double proj_base;

	/* the degree 5 lattice sieve's coset construction */

	coset_t coset;

	/* the degree 6 line sieve's bounds: a union of ellipsoids,
	   grown at the bounds in ell_norm's checkpoints */

	ell_region_t ell;
	double ell_norm;
} root_sieve_t;

void root_sieve_init(root_sieve_t *rs);
void root_sieve_free(root_sieve_t *rs);

/* degree 6 line sieve: the range of multiples of the rotation
   direction[] from the rotation (0, c1, c2), whose polynomial is
   apoly, within rs->max_norm */

void line_size_deg6(root_sieve_t *rs, dpoly_t *apoly, double c1, int64 c2,
			double direction[3], double *line_min,
			double *line_max);

uint64 find_lattice_size_z(double line_length);
void sieve_xyz_run_deg6(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);

uint64 find_lattice_size_y(double line_length);
void sieve_xy_run_deg5(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);
void sieve_xy_run_deg6(root_sieve_t *rs);

/* the x lattice for lines of about points points each */

#define XLINE_POINTS 1e5
uint64 find_lattice_size_x(mpz_t prev_lattice_size,
				double line_length, double points);
void sieve_x_run_deg4(root_sieve_t *rs, uint64 lattice_size,
			double line_min, double line_max);
void sieve_x_run_deg5(root_sieve_t *rs);
void sieve_x_run_deg6(root_sieve_t *rs);

void root_sieve_line(root_sieve_t *rs);

/* the merged sieve passes of the line and lattice sieves
   (root_sieve.c): items 0..n-1 of periods per[] (each > 1) are
   grouped largest period first, each with the smallest periods
   that keep the product within limit, at most max_num to a
   group. mem[] gets the items group by group, num[] the size
   of each group and prod[] its period (the product); returns
   the number of groups */

uint32 group_sieve_passes(const uint32 *per, uint32 n, uint32 limit,
			uint32 max_num, uint32 *mem, uint32 *num,
			uint32 *prod);

void save_rotation(root_heap_t *heap, mpz_t x, mpz_t y,
		int64 z, float score, double log_size);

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

/* lattice corpus mode (root_lattice_deg5.c): the per-line bounds
   and coset corpus record of the degree 5 polynomial in c, with
   size initial_norm, passed to data->lattice_callback; rs only
   supplies its coset_t. Only built with ROOT_LATTICE_DEBUG */

#ifdef ROOT_LATTICE_DEBUG
void lattice_corpus_run(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm,
			double alpha_proj);
#endif

/* lattice sieve mode (root_lattice_deg5.c): the first
   data->lattice_mix[i] cosets of each cap of the corpus are
   sieved (outside lattice_ring, only their best lines), and the
   best rotations fill the root heap of rs (set up by init_sieve);
   root_sieve_run adds the line sieve beyond lattice_ring */

void lattice_sieve_run(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm);

/* the root sieve's per-prime score grid mod m = p^k over (c0, c1)
   (root_lattice_deg5.c): score[c0*m + c1] for f mod m in fm[0..d],
   g mod m in lm[0..1]; cnt and nq are m*m scratch */

void lat_score_grid(uint32 p, uint32 k, const uint32 *fm, uint32 d,
		const uint32 *lm, uint32 *cnt, uint32 *nq, double *score);

/* degree 6 isolated rotations (root_isolated_deg6.c, optional,
   'isolated_caps=' in the options): a collision search over
   residue classes of (c0, c1) on the planes c2 = z with the most
   expected tail mass, whose best rotations go to the root heap */

void isolated_search_run(poly_rootopt_t *data, root_sieve_t *rs,
			curr_poly_t *c, double initial_norm);

#ifdef __cplusplus
}
#endif

#endif /* !_STAGE2_H_ */
