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

#ifndef _GNFS_POLY_POLY_SKEW_H_
#define _GNFS_POLY_POLY_SKEW_H_

#include "poly.h"
#include <thread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* external interface to skewed polynomial selector */

/* interface to stage 1. The search uses num_threads threads
   (a GPU build supports at most POLY_STAGE1_MAX_GPU_THREADS).
   The callback is made from stage 1 worker threads, possibly 
   several at once, so it must be thread-safe; the inputs are 
   only valid during the call */

#define POLY_STAGE1_MAX_GPU_THREADS 4

typedef void (*stage1_callback_t)(mpz_t ad, mpz_t p, mpz_t m, void *extra);

typedef struct {
	mpz_t gmp_N;
	mpz_t gmp_high_coeff_begin;
	mpz_t gmp_high_coeff_end;
	uint32 degree;
	double norm_max;
	uint32 deadline;
	uint32 num_threads;
	stage1_callback_t callback;
	void *callback_data;
} poly_stage1_t;

void poly_stage1_init(poly_stage1_t *data, 
			stage1_callback_t callback,
			void *callback_data);
void poly_stage1_free(poly_stage1_t *data);
void poly_stage1_run(msieve_obj *obj, poly_stage1_t *data);


/* interface to size optimization: configuration, and a
   callback for polynomials that pass the size bound */

typedef void (*sizeopt_callback_t)(uint32 deg, mpz_t *alg_coeffs, 
			mpz_t *rat_coeffs, double sizeopt_norm, 
			double projective_alpha, double eff_norm,
			void *extra);
typedef struct {
	mpz_t gmp_N;
	uint32 degree;
	double max_stage1_norm;
	double max_sizeopt_norm;

	sizeopt_callback_t callback;
	void *callback_data;
} poly_sizeopt_t;

void poly_sizeopt_init(poly_sizeopt_t *data,
		      uint32 degree,
		      sizeopt_callback_t callback,
		      void *callback_data);
void poly_sizeopt_free(poly_sizeopt_t *data);


/* interface to root optimization: configuration, and a
   callback for polynomials that pass the E-value bound */

typedef void (*rootopt_callback_t)(void *extra, uint32 deg,
				mpz_t * coeff1, mpz_t * coeff2,
				double skewness, double size_score,
				double root_score, double combined_score,
				uint32 num_real_roots);
#define MAX_LATTICE_CAPS 8

typedef struct {
	msieve_obj *obj;

	mpz_t gmp_N;
	uint32 degree;
	uint32 murphy_p_bound;
	double max_sizeopt_norm;
	double min_e;
	double min_e_bernstein;

	rootopt_callback_t callback;
	void *callback_data;

	/* lattice corpus mode ('lattice_corpus' in the options):
	   instead of root sieving, each degree 5 polynomial gets
	   the per-line bounds of its rotation region and a corpus
	   of coset lattices at each of the num_lattice_caps caps
	   (multiples of its size), written as one JSON record
	   through lattice_callback(callback_data, record).
	   lattice_log2_points is the log2 of the points per
	   coset the conditions aim for, and lattice_cosets the
	   number of cosets written per cap. Only available in
	   a build with ROOT_LATTICE_DEBUG defined; otherwise
	   lattice_callback stays NULL */

	void (*lattice_callback)(void *extra, const char *record);

	/* lattice sieve mode ('lattice_sieve'): the degree 5 root
	   sieve sieves the first lattice_mix[i] cosets of cap i of
	   the same corpus instead */

	uint32 lattice_sieve;
	uint32 lattice_mix[MAX_LATTICE_CAPS];
	double lattice_line_frac;	/* fraction of each coset beyond
					   lattice_ring sieved, on its
					   lines of highest potential */
	double lattice_ring;	/* the line sieve covers sizes beyond
				   this multiple of the input's (0 none) */
	double lattice_caps[MAX_LATTICE_CAPS];
	uint32 num_lattice_caps;
	double lattice_log2_points;
	uint32 lattice_cosets;
	uint32 lattice_planes;	/* degree 6: the c2 planes each cap's
				   cosets are split over */

	/* the root sieve ranks rotations by rank_size_weight *
	   log(size) plus alpha ('rank_size_weight=' in the options,
	   default 0.7 at degree 6 and 1 otherwise) */

	double rank_size_weight;

	/* degree 6 isolated rotation search (root_isolated_deg6.c;
	   'isolated_caps=' in the options, off by default): a
	   collision search over residue classes for rotations the
	   sieves sample sparsely, at these caps (multiples of the
	   input's size), on isolated_planes planes c2 per cap */

	double isolated_caps[MAX_LATTICE_CAPS];
	uint32 num_isolated_caps;
	uint32 isolated_planes;
} poly_rootopt_t;

void poly_rootopt_init(poly_rootopt_t *data, msieve_obj *obj,
		      rootopt_callback_t callback,
		      void *callback_data);
void poly_rootopt_free(poly_rootopt_t *data);


/* stage 2 runs size and/or root optimization on a pool of
   num_threads threads, where each thread has private state
   for both. sizeopt or rootopt may be NULL if that part is
   not wanted, and must be fully configured before work is
   submitted.

   If both are present, a size-optimized polynomial that
   passes the size bound goes straight to root optimization
   in the same thread, and the size optimization callback 
   is not made; otherwise that callback gets the polynomial.

   The submit functions copy their inputs and may be called
   from several threads at once; they block only while the
   queue is full. Callbacks are made from the worker threads,
   concurrently with each other, so they must be thread-safe.
   poly_stage2_drain() waits for all queued work to finish;
   poly_stage2_free() stops the pool, abandoning work that 
   has not started */

typedef struct {
	uint32 num_threads;
	struct threadpool *pool;
	void *threads;

	poly_sizeopt_t *sizeopt;
	poly_rootopt_t *rootopt;
} poly_stage2_t;

void poly_stage2_init(poly_stage2_t *s, uint32 num_threads,
			poly_sizeopt_t *sizeopt,
			poly_rootopt_t *rootopt);
void poly_stage2_free(poly_stage2_t *s);
void poly_stage2_drain(poly_stage2_t *s);

/* queue a stage 1 hit for size optimization */

void poly_stage2_submit_sizeopt(poly_stage2_t *s, 
			mpz_t ad, mpz_t p, mpz_t d);

/* queue a polynomial for root optimization; a sizeopt_norm of
   zero means the size score has to be recomputed */

void poly_stage2_submit_rootopt(poly_stage2_t *s, 
			mpz_t *alg_coeffs, mpz_t *rat_coeffs, 
			double sizeopt_norm, double projective_alpha);

#ifdef __cplusplus
}
#endif

#endif /* _GNFS_POLY_POLY_SKEW_H_ */
