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

#include "sqrt.h"
#include "sqrt_gpu.h"

	/* This code computes the algebraic square root by
	   brute force. Given a collection of relations, each
	   of which is a polynomial p(x) = a*c-b*x for constant c
	   and various (a,b):

	   - Multiply all the relations together, modulo the
	     monic version of the algebraic polynomial f(x), 
	     of degree d. The result is a polynomial S(x) of degree
	     d-1 with arbitrary precision (very large) coefficients

	   - Find the polynomial that equals S(x) when squared
	     modulo f(x), using q-adic Newton iteration. This will
	     have coefficients about half the size of those in S(x)

	   - Convert the result to an integer modulo n by substituting
	     the root m of f(x) modulo n for x

	   None of the basic NFS papers consider this method to be
	   a viable option, but all of those papers were written
	   in the early to mid 1990s and computers were expensive and
	   limited then. On a modern machine, the memory consumed
	   by the direct method is not excessive (it's comparable to
	   the memory needed for the NFS linear algebra) and the 
	   runtime for optimized code using FFT-based multiplication
	   is quite reasonable. The big advantage of this method is
	   its simplicity; properly implementing the more standard
	   algorithms by Montgomery / Nguyen for the algebraic square
	   root would require approximately 100x as much code, plus
	   large amounts of very difficult algebraic number theory */
	     
/* When an mpz_poly_t is monic, the highest-order coefficient
   (i.e. one) is considered implicit, and is *not* reflected
   in the degree */

/* Where the relation product tree spends its time, by level.

   The tree's parallelism runs opposite to the size of its work. The
   leaves are millions of tiny multiplies that thread perfectly; the root
   is one huge multiply that mpz_poly_mul can only spread over its d1+1
   coefficients, with splitting deliberately off. So "slow because of the
   thread count" and "slow because of the big multiplies" look alike from
   the outside and have completely different fixes -- more cores, or an
   FFT on a card -- and this says which.

   It times the multiply at each node and nothing else. Timing whole
   subtrees does not work here: driver.c raises max_active_levels to
   log2(threads)+1, so the top levels really do nest, and a subtree timer
   spends most of its life blocked in taskwait. Summing those across the
   thousands that are live at once gives numbers larger than the run.

   Each node's multiply is real work, and at most num_threads of them run
   at a time, so these sums are thread-seconds. */

#define SQRT_PROF_DEPTH 16

/* below this the transform is all launch overhead; it is the same
   number sqrt_gpu.cu uses, and the two should move together */

#define SQRT_GPU_TREE_BITS 2000000

/* one timing of one node read 10.6x and 23.1x on two dependencies of
   the same run, and at a high thread count those admit different
   numbers of levels. Take the smallest of a few samples: they cost a
   CPU multiply each, at the smallest size that qualifies */

#define SQRT_GPU_CALIB 3

/* A level's worth of timings, indexed by depth below the root, so
   0 is the root itself. Twenty-four covers every level the gate can
   ever say yes to -- past about six the nodes outnumber the cores by
   more than any card is going to make up. */

#define SQRT_GATE_DEPTH 24

/* A level has to be this wide before one node is spent finding out
   what the card does with it, since the probe is one node of the
   level whichever way it goes. Sixteen puts the cost at a sixteenth
   of a level that the other fifteen nodes are running through in
   parallel anyway, and still lands within a few doublings of the
   narrow levels at the top that it is there to inform. */

#define SQRT_GATE_MIN_NODES 16

/* and not at all if the card is already known to be this much worse
   than the host, since the probe would then cost several nodes to
   confirm something the level below already said. A quarter still
   lets a card that reads badly at two megabits -- where it is all
   fixed cost -- prove itself at two hundred. */

#define SQRT_GATE_PROBE_MIN 0.25

static struct {
	int on;
	uint32 count[SQRT_PROF_DEPTH];
	double time[SQRT_PROF_DEPTH];
	uint64 bits[SQRT_PROF_DEPTH];
	double wall;

	/* and the lift that follows, split the one way that matters:
	   the three multiplies run on the card, the reduction of
	   prod(x) does not and cannot until Barrett learns to chunk */

	double lift_modq;
	double lift_chain;
	double lift_mul;
	uint32 lift_steps;
	uint32 lift_modq_gpu;
} sqrt_prof;

/* NOT read_clock(): on gcc x86 that is a raw rdtsc, so the numbers come
   out in cycles and read like seconds. Wall seconds, from the clock */

#if !defined(WIN32) && !defined(_WIN64)
#include <sys/time.h>
#endif

static double prof_now(void) {

#if defined(WIN32) || defined(_WIN64)
	static double scale = 0;
	LARGE_INTEGER t;

	if (scale == 0) {
		LARGE_INTEGER f;
		QueryPerformanceFrequency(&f);
		scale = 1.0 / (double)f.QuadPart;
	}
	QueryPerformanceCounter(&t);
	return (double)t.QuadPart * scale;
#else
	struct timeval tv;

	gettimeofday(&tv, NULL);
	return (double)tv.tv_sec + (double)tv.tv_usec / 1000000.0;
#endif
}

/* bag of quantities needed for computing S(x) */

typedef struct {
	mpz_poly_t *monic_poly;
	abpair_t *rlist;
	mpz_t c;

	/* the card, if the top of the tree is worth its trouble. It is
	   made on first use rather than up front, because its size is
	   the root's product and only a node partway up knows that:
	   at depth d a node's own product doubles d more times. The
	   lift inherits the same context -- it wants exactly the same
	   width, the final modulus being half the root's product */

	msieve_obj *obj;
	void *gpu;
	int gpu_tried;
	int gpu_calib;		/* samples claimed so far */
	int gpu_nratio;		/* and how many came back */
	double gpu_ratio[SQRT_GPU_CALIB];

	/* what one node of each level actually cost, each way. The
	   calibration at the bottom of the tree answers a question
	   nobody asked: it measures two megabit operands and the gate
	   then rules on six gigabit ones, three thousand times larger,
	   where the card's fixed costs have long since amortised. A
	   level's own nodes are all the same size, so sending one to
	   the card and letting one go to the host measures both at the
	   size being decided, for the price of work that had to happen
	   anyway. */

	double lvl_gpu[SQRT_GATE_DEPTH];
	double lvl_cpu[SQRT_GATE_DEPTH];
	uint64 lvl_bits[SQRT_GATE_DEPTH];
	uint8 lvl_wait[SQRT_GATE_DEPTH];	/* a host probe in flight */
	double gpu_speedup;	/* the median of those */
} relation_prod_t;

/*-------------------------------------------------------------------*/
static void mpz_poly_mod_q(mpz_poly_t *p, mpz_t q, mpz_poly_t *res) {

	uint32 i;

	/* also trim aggressively the memory use of the
	   computed remainders; the algebraic square root has
	   comparatively few arithmetic operations but the
	   memory use for large problems is a concern */

#pragma omp parallel for
	for (i = 0; i <= p->degree; i++) {
		uint64 pbits, resbits;
		pbits = mpz_sizeinbase(p->coeff[i], 2);
		mpz_fdiv_r(res->coeff[i], p->coeff[i], q);
		resbits = mpz_sizeinbase(res->coeff[i], 2);

		if (pbits > resbits + 1000)
			mpz_realloc2(res->coeff[i], resbits + 500);
	}

	/* recalculate the degree */

	for (i = p->degree; i; i--) {
		if (mpz_sgn(res->coeff[i]) != 0)
			break;
	}
	res->degree = i;
}

/*-------------------------------------------------------------------*/
static void mpz_poly_bits(mpz_poly_t *p, 
			uint64 *total_bits, uint64 *max_bits) {

	uint32 i;
	uint64 bits1, bits2;

	for (i = bits1 = bits2 = 0; i <= p->degree; i++) {
		uint64 curr_bits = mpz_sizeinbase(p->coeff[i], 2);
		bits1 += curr_bits;
		bits2 = MAX(bits2, curr_bits);
	}

	*total_bits = bits1;
	*max_bits = bits2;
}

/*-------------------------------------------------------------------*/
static void mpz_poly_monic_derivative(mpz_poly_t *src, mpz_poly_t *dest) {
	
	uint32 i;

	/* compute the coefficients of the derivative of src,
	   assumed to be monic */

	for (i = 0; i < src->degree; i++) {
		mpz_mul_ui(dest->coeff[i], src->coeff[i+1], 
				(unsigned long)(i+1));
	}
	mpz_set_ui(dest->coeff[i], (unsigned long)(i+1));

	dest->degree = src->degree;
	for (i++; i <= MAX_POLY_DEGREE; i++)
		mpz_realloc2(dest->coeff[i], 1);
}

/*-------------------------------------------------------------------*/
/* GMP multiplies on one thread, and the Newton iteration below only has
   as many multiplications to offer at a time as the algebraic polynomial
   has coefficients -- six for a sextic. On a node with many more cores
   than that, most of them sit idle through the part of the square root
   that costs the most. One level of Karatsuba splits each multiplication
   into three of half the size, which can go to the same OpenMP team:
   1.5x the total work for up to 3x the multiplications in flight.

   Whether that trade wins depends on how many cores are going spare, so
   poly_mul_should_split() decides per call. Six in flight reach 4.45x of
   single-thread multiply throughput on 8 cores and eighteen only reach
   6.24x -- a gain of 1.40x against 1.5x more work, so splitting loses
   there. On 48 cores the same two figures are 5.61x and 14.02x, a gain
   of 2.50x, so it wins. (bench/mulscale.c measures this.) */

#define MUL_PAR_MIN_LIMBS 60000

static int poly_mul_should_split(uint32 num_concurrent) {

#ifdef HAVE_OMP
	/* inside a parallel region we are being called from the relation
	   product tree, which already offers more independent multiplies
	   than any machine has cores; splitting there only adds work */

	if (omp_in_parallel())
		return 0;

	/* A level of Karatsuba triples the multiplications in flight, so
	   ask for room for all of them before paying for the extra work.
	   Two thirds would be the break-even if threads were cores, but
	   omp_get_max_threads() counts SMT siblings, which buy very little
	   on this kind of arithmetic: the 8-core machine where splitting
	   loses reports 16. */

	return omp_get_max_threads() >= (int)(3 * num_concurrent);
#else
	return 0;
#endif
}

static void mpz_mul_par(mpz_t r, mpz_t a, mpz_t b) {

	size_t na = mpz_size(a);
	size_t nb = mpz_size(b);
	size_t n;
	mpz_t a0, a1, b0, b1, z0, z1, z2, t1, t2;

	if (na < MUL_PAR_MIN_LIMBS || nb < MUL_PAR_MIN_LIMBS) {
		mpz_mul(r, a, b);
		return;
	}

	n = ((na > nb ? na : nb) + 1) / 2;

	/* the largest shift below is 2 * n * GMP_NUMB_BITS bits, and it is
	   passed as mp_bitcnt_t, which GMP defines as unsigned long -- 32
	   bits on an LLP64 build. The expression is computed in size_t, so
	   it would be truncated on the way in and shift by the wrong
	   amount, silently returning a wrong product. */

	if (n > (size_t)((mp_bitcnt_t)-1) / (2 * GMP_NUMB_BITS)) {
		mpz_mul(r, a, b);
		return;
	}

	mpz_init(a0); mpz_init(a1); mpz_init(b0); mpz_init(b1);
	mpz_init(z0); mpz_init(z1); mpz_init(z2);
	mpz_init(t1); mpz_init(t2);

	/* truncating division keeps a == a1 * 2^k + a0 for negative a too,
	   and the square root's coefficients do go negative */

	mpz_tdiv_q_2exp(a1, a, n * GMP_NUMB_BITS);
	mpz_tdiv_r_2exp(a0, a, n * GMP_NUMB_BITS);
	mpz_tdiv_q_2exp(b1, b, n * GMP_NUMB_BITS);
	mpz_tdiv_r_2exp(b0, b, n * GMP_NUMB_BITS);

	mpz_add(t1, a1, a0);
	mpz_add(t2, b1, b0);

	/* two of the three go to the team and the third stays here, so the
	   thread that got this far keeps working instead of blocking. No
	   task writes anything another task or this thread reads. */

#pragma omp task shared(z0, a0, b0)
	mpz_mul(z0, a0, b0);
#pragma omp task shared(z1, t1, t2)
	mpz_mul(z1, t1, t2);
	mpz_mul(z2, a1, b1);
#pragma omp taskwait

	mpz_clear(a0); mpz_clear(a1); mpz_clear(b0); mpz_clear(b1);
	mpz_clear(t1); mpz_clear(t2);

	/* z1 holds (a1+a0)(b1+b0); the middle term is that less the ends */

	mpz_sub(z1, z1, z0);
	mpz_sub(z1, z1, z2);

	mpz_mul_2exp(r, z2, 2 * n * GMP_NUMB_BITS);
	mpz_clear(z2);
	mpz_mul_2exp(z1, z1, n * GMP_NUMB_BITS);
	mpz_add(r, r, z1);
	mpz_clear(z1);
	mpz_add(r, r, z0);
	mpz_clear(z0);
}

static void mpz_addmul_par(mpz_t r, mpz_t a, mpz_t b) {

	mpz_t p;

	if (mpz_size(a) < MUL_PAR_MIN_LIMBS ||
	    mpz_size(b) < MUL_PAR_MIN_LIMBS) {
		mpz_addmul(r, a, b);
		return;
	}
	mpz_init(p);
	mpz_mul_par(p, a, b);
	mpz_add(r, r, p);
	mpz_clear(p);
}

/*-------------------------------------------------------------------*/
static void mpz_poly_mul(mpz_poly_t *p1, mpz_poly_t *p2,
			mpz_poly_t *mod, uint32 free_p2,
			uint32 allow_split) {

	/* multiply p1(x) by p2(x) modulo mod(x) (assumed monic)
	   If free_p2 is nonzero the coefficients of p2(x) are 
	   freed after being used */

	uint32 i, j;
	uint32 d = mod->degree;
	uint32 d1 = p1->degree;
	uint32 d2 = p2->degree;
	uint32 prod_degree;
	mpz_t tmp[MAX_POLY_DEGREE + 1];
	int split = allow_split && poly_mul_should_split(d1 + 1);

	/* initialize */

	for (i = 0; i < MAX_POLY_DEGREE + 1; i++)
		mpz_init_set_ui(tmp[i], (unsigned long)0);

	/* multiply p1 by the leading coefficient of p2 */

#pragma omp parallel for
	for (i = 0; i <= d1; i++) {
		if (split)
			mpz_mul_par(tmp[i], p1->coeff[i], p2->coeff[d2]);
		else
			mpz_mul(tmp[i], p1->coeff[i], p2->coeff[d2]);
	}
	prod_degree = d1;
	if (free_p2) {
		mpz_realloc2(p2->coeff[d2], 1);
	}

	/* for each of the other coefficients in p2 */

	for (i = d2 - 1; (int32)i >= 0; i--) {

		/* shift the accumulator up by one, bubbling
		   the highest-order coefficient to the lowest */

		for (j = prod_degree; (int32)j >= 0; j--)
			mpz_swap(tmp[j+1], tmp[j]);

		/* add in the product of p1(x) and coefficient
		   i of p2 */

		/* Coefficient 0 is assigned rather than accumulated -- the
		   shift above bubbles a stale value into tmp[0] -- but it is
		   the same size of multiplication as the rest, and leaving it
		   outside the loop left one full-width multiply running on
		   its own while every other core waited. Each of these writes
		   its own tmp[j], so folding it in is just a wider loop. */

#pragma omp parallel for
		for (j = 0; j <= d1; j++) {
			if (j == 0) {
				if (split)
					mpz_mul_par(tmp[0], p1->coeff[0],
							p2->coeff[i]);
				else
					mpz_mul(tmp[0], p1->coeff[0],
							p2->coeff[i]);
			}
			else {
				if (split)
					mpz_addmul_par(tmp[j], p1->coeff[j],
							p2->coeff[i]);
				else
					mpz_addmul(tmp[j], p1->coeff[j],
							p2->coeff[i]);
			}
		}
		if (free_p2) {
			mpz_realloc2(p2->coeff[i], 1);
		}

		/* recalculate the degree of the result */

		prod_degree = d + 1;
		while (prod_degree && mpz_sgn(tmp[prod_degree]) == 0)
			prod_degree--;

		/* if it exceeds the degree of mod(x), subtract
		   mod(x) * (leading accumulator coefficient) */

		if (prod_degree <= d)
			continue;

#pragma omp parallel for
		for (j = 0; j <= d; j++) {
			mpz_submul(tmp[j], mod->coeff[j], tmp[prod_degree]);
		}
		prod_degree--;
	}

	/* move the result in the accumulator over to p1 */

	for (i = 0; i <= prod_degree; i++) {
		mpz_swap(p1->coeff[i], tmp[i]);
		mpz_clear(tmp[i]);
	}
	for (; i < MAX_POLY_DEGREE + 1; i++)
		mpz_clear(tmp[i]);

	/* recalculate the degree */

	i = prod_degree;
	while (i > 0 && mpz_sgn(p1->coeff[i]) == 0) {
		mpz_realloc2(p1->coeff[i], 1);
		i--;
	}
	p1->degree = i;
}

/*-------------------------------------------------------------------*/
static uint32 verify_product(mpz_poly_t *gmp_prod, abpair_t *abpairs, 
			uint32 num_relations, uint32 q, mpz_t c, 
			mpz_poly_t *alg_poly) {

	/* a sanity check on the computed value of S(x): for
	   a small prime q for which alg_poly is irreducible,
	   verify that gmp_prod mod q equals the product
	   mod q of the relations in abpairs[]. The latter can
	   be computed very quickly */

	uint32 i, j;
	uint32 c_mod_q = mpz_fdiv_ui(c, q);
	uint32 d = alg_poly->degree;
	uint32 ref_prod[MAX_POLY_DEGREE];
	uint32 prod[MAX_POLY_DEGREE];
	uint32 mod[MAX_POLY_DEGREE];

	/* compute the product mod q directly. First initialize
	   and reduce the coefficients of alg_poly and gmp_prod mod q */

#pragma omp parallel for
	for (i = 0; i <= d; i++) {
		prod[i] = 0;
		ref_prod[i] = mpz_fdiv_ui(gmp_prod->coeff[i],
					(unsigned long)q);
		mod[i] = mpz_fdiv_ui(alg_poly->coeff[i],
					(unsigned long)q);
	}
	prod[0] = 1;

	/* multiply the product by each relation in
	   turn, modulo q */

	for (i = 0; i < num_relations; i++) {
		int64 a = abpairs[i].a;
		uint32 b = q - (uint32)(abpairs[i].b % q);
		uint32 ac;
		uint32 accum[MAX_POLY_DEGREE + 1];

		a = a % (int64)q;
		if (a < 0)
			a += q;
		ac = mp_modmul_1((uint32)a, c_mod_q, q);

		for (j = accum[0] = 0; j <= d; j++) {
			accum[j+1] = mp_modmul_1(prod[j], b, q);
			accum[j] = mp_modadd_1(accum[j],
					mp_modmul_1(ac, prod[j], q), q);
		}

		for (j = 0; j <= d; j++) {
			prod[j] = mp_modsub_1(accum[j],
					mp_modmul_1(accum[d+1], 
						mod[j], q), q);
		}
	}

	/* do the polynomial compare */

	for (i = 0; i <= d; i++) {
		if (ref_prod[i] != prod[i])
			break;
	}
	if (i > d)
		return 1;
	return 0;
}

/*-------------------------------------------------------------------*/
static void relation_to_poly(abpair_t *abpair, mpz_t c,
				mpz_poly_t *poly) {

	/* given a and b in abpair, along with c, compute
	   poly(x) = a*c - b*x */

	mpz_set(poly->coeff[0], c);
	int64_2gmp(abpair->a, poly->coeff[1]);
	mpz_mul(poly->coeff[0], poly->coeff[0], poly->coeff[1]);
	uint64_2gmp(abpair->b, poly->coeff[1]);

	poly->degree = 0;
	if (abpair->b > 0) {
		poly->degree = 1;
		mpz_neg(poly->coeff[1], poly->coeff[1]);
	}
}

/*-------------------------------------------------------------------*/
/* One multiply, growing the context if this node has outrun it. The
   only size a node can infer is the root's product from its own depth,
   and on a C209 that extrapolation came out a third short -- the lift
   then found its final modulus too large for the buffers and dropped
   its biggest steps back onto the CPU. Rather than guess better, let
   the context be rebuilt at whatever a node actually asks for, with
   room for a couple more levels so this happens a few times and not at
   every one. The caller holds the lock. */

static int gpu_mul_grow(relation_prod_t *prodinfo, mpz_poly_t *prod1,
			mpz_poly_t *prod2) {

	uint64 need = 0;
	int status;

	status = sqrt_gpu_poly_mul(prodinfo->gpu, prod1, prod2,
					prodinfo->monic_poly, &need);
	if (status == 0 || need == 0)
		return status;

	/* Room for one more level if the card has it, and exactly what
	   this node asked for if it does not. Growing by four looks
	   cheap at rsa120 sizes and asked a 40 GB A100 for 44.9 GB on
	   a C209, which declined and left the top of the tree on the
	   CPU -- the levels the card was there for. Regrowing once a
	   level costs a free and an allocate, seconds against the
	   minutes those levels take. */

	sqrt_gpu_free(prodinfo->gpu);
	sqrt_infoprintf(prodinfo->obj, "product tree: growing the GPU context to %.2lf Gbit\n", (double)(2 * need) / 1e9);
	prodinfo->gpu = sqrt_gpu_init(prodinfo->obj, 2 * need,
				(uint32)prodinfo->monic_poly->degree);
	if (prodinfo->gpu == NULL) {

		/* with the same five percent the first sizing takes,
		   and for the same reason. What this node asks for is
		   half the root product, and so is the lift's last
		   modulus -- but the lift arrives there by squaring,
		   so its q is not half of anything in particular and
		   lands just the wrong side. On a C209 it landed
		   368200 bits over a 3.45 Gbit context, a hundredth of
		   one percent, and the last and largest steps of the
		   lift went back to the CPU for want of it. The slack
		   costs a twentieth of the digit buffers and usually
		   nothing at all of the transform, which is a power of
		   two either way. Exactly what was asked for is still
		   worth trying below it, being better than nothing. */

		uint64 slack = need + need / 20;

		sqrt_infoprintf(prodinfo->obj, "product tree: retrying at %.2lf Gbit\n", (double)slack / 1e9);
		prodinfo->gpu = sqrt_gpu_init(prodinfo->obj, slack,
					(uint32)prodinfo->monic_poly->degree);
		if (prodinfo->gpu == NULL) {
			sqrt_infoprintf(prodinfo->obj, "product tree: retrying at %.2lf Gbit\n", (double)need / 1e9);
			prodinfo->gpu = sqrt_gpu_init(prodinfo->obj, need,
						(uint32)prodinfo->monic_poly->degree);
		}
	}
	if (prodinfo->gpu == NULL)
		return -1;

	return sqrt_gpu_poly_mul(prodinfo->gpu, prod1, prod2,
					prodinfo->monic_poly, &need);
}

/* Whether this level still owes one node to the card. A level wide
   enough to carry the cost gets one multiply done each way so that it,
   and the narrow expensive levels above it, are judged on their own
   size rather than on the bottom of the tree. A narrow level pays too
   much for the answer and takes the one from below instead. */

/* What the card is worth at this level, measured as near to it as
   anything has been measured. A level that has been seen both ways
   answers for itself; otherwise the nearest level below it does, each
   step down being half the operand and a little less favourable to the
   card, so an answer from there is a conservative one. Failing that,
   the calibration from the bottom of the tree, which is the figure this
   is trying to get away from and is only a starting point.

   Caller holds the lock. */

static double gate_ratio(relation_prod_t *prodinfo, uint32 depth)
{
	uint32 d;

	for (d = depth; d < depth + 4 && d < SQRT_GATE_DEPTH; d++) {
		if (prodinfo->lvl_gpu[d] > 0 && prodinfo->lvl_cpu[d] > 0)
			return prodinfo->lvl_cpu[d] / prodinfo->lvl_gpu[d];
	}
	return prodinfo->gpu_speedup;
}

/* how wide the level really is, which is what decides whether it
   can afford to spend a node finding out. Not the figure the gate
   compares against: that one is capped at the thread count, because
   beyond that the cores stop being able to take the work in one
   round, and a level of a million nodes can still only spare one. */

static uint64 level_width(uint32 depth)
{
	return (depth < 40) ? ((uint64)1 << depth) : ((uint64)1 << 40);
}

/* 1 to send this node to the card, -1 to keep it on the host, 0 for
   neither: the level has been seen both ways and the gate decides.

   A level wide enough to carry the cost spends one node each way, so
   that it and the narrow expensive levels above it are judged on
   their own size rather than on the bottom of the tree. Both halves
   are needed: a level the gate likes sends every node to the card
   and never learns what the host would have charged, which is the
   number the level above is about to be judged on. */

static int owes_probe(relation_prod_t *prodinfo, uint32 depth)
{
	if (depth >= SQRT_GATE_DEPTH ||
			level_width(depth) < SQRT_GATE_MIN_NODES)
		return 0;
	if (prodinfo->lvl_gpu[depth] == 0) {
		double r = gate_ratio(prodinfo, depth + 1);

		return (r <= 0 || r >= SQRT_GATE_PROBE_MIN) ? 1 : 0;
	}
	if (prodinfo->lvl_cpu[depth] == 0 && !prodinfo->lvl_wait[depth])
		return -1;
	return 0;
}

/* Say what the level cost each way as soon as both are in, since this
   is the number the levels above are about to be judged on and there is
   no other way to see it. Caller holds the lock. */

static uint64 level_nodes(relation_prod_t *prodinfo, uint32 depth)
{
	uint64 nodes = (depth < 40) ? ((uint64)1 << depth)
					: ((uint64)1 << 40);

	if (prodinfo->obj->num_threads > 1 &&
			nodes > prodinfo->obj->num_threads)
		nodes = prodinfo->obj->num_threads;
	return nodes;
}

static void note_level(relation_prod_t *prodinfo, uint32 depth)
{
	double g = prodinfo->lvl_gpu[depth];
	double c = prodinfo->lvl_cpu[depth];
	uint64 nodes = level_nodes(prodinfo, depth);

	if (g <= 0 || c <= 0)
		return;
	sqrt_infoprintf(prodinfo->obj, "product tree: level %u "
		"(%" PRIu64 " nodes, %.1lf Mbit): GPU %.2lf s, "
		"CPU %.2lf s, %.2lfx, card %s here\n",
		depth, nodes,
		(double)prodinfo->lvl_bits[depth] / 1e6, g, c, c / g,
		(c / g > (double)nodes) ? "wins" : "loses");
}


/* The host's side of the measurement. Every node the gate turns away is
   one the host times for nothing, so the level it belongs to has a cost
   to compare against as soon as one node of it has gone the other way.
   The first figure stands: later ones are measured against a machine
   with fewer cores left to spare and say less about the node. */

static void sqrt_note_cpu_mul(relation_prod_t *prodinfo,
			uint32 depth, double sec)
{
	if (prodinfo == NULL || depth >= SQRT_GATE_DEPTH)
		return;

	/* Every node in the tree comes through here and there are
	   tens of millions of them, so the lock is taken only for
	   the one node a level that still needs pricing. The read
	   races with the thread recording it and the worst that
	   comes of losing the race is a second node taking the
	   lock to find the work already done. */

	if (prodinfo->lvl_cpu[depth] != 0)
		return;
#pragma omp critical(sqrt_gpu)
	{
		if (prodinfo->lvl_cpu[depth] == 0) {
			prodinfo->lvl_cpu[depth] = sec;
			note_level(prodinfo, depth);
		}
	}
}

/* Hand one node to the card, or say why not. Returns 0 if the card did
   it and prod1 holds the answer.

   Everything here is under one lock: the context has a single set of
   scratch buffers and several threads are inside this tree at once. That
   costs nothing where it matters -- the levels big enough to qualify
   have one, two, four nodes, and one GPU multiply beats several CPU ones
   running side by side.

   The size is the one thing a node cannot read off itself. A node at
   depth d sits d doublings below the root, so the root's product is this
   node's shifted left by d, and the context wants half of that in bits
   (its own nc is twice what it is told). Five percent of slack, because
   the lift afterwards wants the same buffers for a modulus that is half
   the root product and the two must not be one digit apart. */

/* The middle sample rather than the smallest.

   A minimum is the wrong estimator here. Half of every sample is a CPU
   multiply, and what that costs depends on how much of the machine is
   busy at the time: on a C209 the three read 0.115, 1.051 and 1.752
   seconds for the same work, the first having landed before the tree
   had filled the cores. A minimum therefore picks the moment the
   machine was idlest, which is the one moment unlike the levels this
   gate rules on -- where every core is busy and a CPU multiply is
   slow. It picks the card's first multiply too, which pays once for
   the context's allocations and the first launch of each kernel.

   The median drops both ends and needs no special case for either. On
   those C209 samples it reads 6.6x where the minimum read 4.1x; on a
   C330 that measured 0.11x, 15.11x and 13.19x it reads 13.19x where
   the minimum read 0.11x and kept the card out of an eighteen minute
   tree altogether. */

static double sqrt_gpu_median(const double *v, int k) {

	double t[SQRT_GPU_CALIB];
	int i, j;

	if (k < 1)
		return 0;
	if (k > SQRT_GPU_CALIB)
		k = SQRT_GPU_CALIB;
	for (i = 0; i < k; i++)
		t[i] = v[i];

	/* k is three; anything cleverer would be longer than this */

	for (i = 1; i < k; i++) {
		double x = t[i];

		for (j = i; j > 0 && t[j - 1] > x; j--)
			t[j] = t[j - 1];
		t[j] = x;
	}

	/* the lower middle of an even number, which only arises if a
	   sample failed before it could be timed */

	return t[(k - 1) / 2];
}

static int try_gpu_mul(relation_prod_t *prodinfo, mpz_poly_t *prod1,
			mpz_poly_t *prod2, uint32 depth) {

	int status = -1, checking = 0;
	uint64 bits, nodes;
	uint32 i, mysample = 0;
	uint64 wide;
	double tg = 0, tc = 0;
	mpz_poly_t a, b;

	if (prodinfo->obj == NULL)
		return -1;
	if (prodinfo->gpu_tried && prodinfo->gpu == NULL)
		return -1;

	bits = (uint64)mpz_sizeinbase(prod1->coeff[0], 2) +
	       (uint64)mpz_sizeinbase(prod2->coeff[0], 2);

	/* the constant term is what the threshold above has always
	   been read against, but the card sizes its transform from
	   the widest coefficient, and on a degree five row those are
	   not the same number. Carry both so the log says which size
	   the measured ratio belongs to */

	wide = 0;
	for (i = 0; i <= (uint32)prod1->degree; i++) {
		uint64 b = (uint64)mpz_sizeinbase(prod1->coeff[i], 2);

		if (b > wide) wide = b;
	}
	for (i = 0; i <= (uint32)prod2->degree; i++) {
		uint64 b = (uint64)mpz_sizeinbase(prod2->coeff[i], 2);

		if (b > wide) wide = b;
	}
	wide *= 2;
	if (bits < SQRT_GPU_TREE_BITS)
		return -1;

	/* One context means one lock, so a level's nodes cross the card
	   one after another while the cores wait on it. That is a win
	   only where there are few enough of them: N nodes cost N GPU
	   multiplies against ceil(N/threads) rounds of CPU ones, so the
	   card must be more than min(N, threads) times faster than one
	   multiply to come out ahead.

	   That ratio is measured, on the node the check below already
	   runs both ways, rather than guessed. Guessing it from a four
	   thread run sent every node of a 2048 node level over one card
	   while forty-six cores idled, and cost a C209 four minutes
	   against not using the card at all. */

	nodes = level_nodes(prodinfo, depth);
	/* Turned away before the lock, because the lock is held
	   across a GPU multiply and a level can have thousands of
	   nodes queueing behind it. The read races with another
	   thread recording a level's cost, which is harmless: the
	   worst of it is one node gated on the figure from a
	   moment ago, and the decision is taken again under the
	   lock before any work happens. */

	if (prodinfo->gpu_calib >= SQRT_GPU_CALIB &&
			owes_probe(prodinfo, depth) == 0) {
		double r = gate_ratio(prodinfo, depth);

		if (r <= 0 || (double)nodes >= r)
			return -1;
	}

#pragma omp critical(sqrt_gpu)
	{
		if (!prodinfo->gpu_tried) {
			uint64 root = bits << depth;

			/* the flag goes up only once the context exists.
			   Setting it first leaves a window as long as a
			   cudaMalloc of several hundred megabytes, and every
			   node that looks during it reads "tried, and there
			   is none" and goes to the CPU. That cost nine of
			   sixteen nodes at the first level that qualified. */

			prodinfo->gpu = sqrt_gpu_init(prodinfo->obj,
					root / 2 + root / 40,
					(uint32)prodinfo->monic_poly->degree);
			prodinfo->gpu_tried = 1;
		}

		if (prodinfo->gpu == NULL) {
			status = -1;
		}
		else if (prodinfo->gpu_calib < SQRT_GPU_CALIB) {

			/* keep the operands, so the multiply that ships can
			   be run on them afterwards and compared */

			mpz_poly_init(&a);
			mpz_poly_init(&b);
			for (i = 0; i <= prod1->degree; i++)
				mpz_set(a.coeff[i], prod1->coeff[i]);
			a.degree = prod1->degree;
			for (i = 0; i <= prod2->degree; i++)
				mpz_set(b.coeff[i], prod2->coeff[i]);
			b.degree = prod2->degree;

			/* claimed here, not read back at the log: the gate
			   lets SQRT_GPU_CALIB threads calibrate at once, so
			   by then the counter has moved on */

			mysample = ++prodinfo->gpu_calib;
			checking = 1;
			tg = prof_now();
			status = gpu_mul_grow(prodinfo, prod1, prod2);
			tg = prof_now() - tg;
			if (status != 0) {
				mpz_poly_free(&a);
				mpz_poly_free(&b);
				checking = 0;
			}
		}
		else {
			int probe = owes_probe(prodinfo, depth);
			double r = gate_ratio(prodinfo, depth);

			/* Either the ratio is not known yet or it is and this
			   level does not clear it. The first case matters as
			   much as the second: the calibration multiplies run
			   outside this lock, and every node arriving in that
			   window used to find no ratio to fail and went over
			   the card anyway. On a C209 that put seventy nodes
			   of a two thousand node level through it.

			   A level that owes a probe goes to the card whatever
			   the ratio says, once. The lock is what makes that
			   one node and not several: whoever gets here first
			   holds it until the multiply is timed and recorded,
			   and everyone behind reads the answer. */

			if (probe < 0) {

				/* one node held back so the host prices the level.
				   Flagged until the answer comes in, or every node
				   arriving before it would be held back too */

				prodinfo->lvl_wait[depth] = 1;
				status = -1;
			}
			else if (probe == 0 && (r <= 0 || (double)nodes >= r)) {
				status = -1;
			}
			else {
				double t = prof_now();

				status = gpu_mul_grow(prodinfo, prod1, prod2);
				t = prof_now() - t;
				if (status == 0 && depth < SQRT_GATE_DEPTH &&
						prodinfo->lvl_gpu[depth] == 0) {
					prodinfo->lvl_gpu[depth] = t;
					prodinfo->lvl_bits[depth] = bits;
					note_level(prodinfo, depth);
				}
			}
		}
	}

	/* The check, and the other half of the ratio, deliberately outside
	   the lock. Timed inside it every other thread is parked on that
	   lock, so the CPU multiply gets a machine it would never have in
	   the tree proper: on rsa120 that read 3.5x at four threads and
	   6.9x at one, for the same card, node and operands. The gate was
	   then twice as cautious as it needed to be at four threads. */

	if (checking) {
		int bad;

		tc = prof_now();
		mpz_poly_mul(&a, &b, prodinfo->monic_poly, 1, 0);
		tc = prof_now() - tc;

		bad = (a.degree != prod1->degree);
		for (i = 0; !bad && i <= a.degree; i++)
			if (mpz_cmp(a.coeff[i], prod1->coeff[i]) != 0)
				bad = 1;

#pragma omp critical(sqrt_gpu)
		{
			if (bad) {
				logprintf(prodinfo->obj, "product tree: GPU "
					"and CPU disagree, using CPU for the "
					"tree\n");
				sqrt_gpu_free(prodinfo->gpu);
				prodinfo->gpu = NULL;
			}
			else {
				double r = (tg > 1e-9) ? tc / tg : 1.0;

				/* The first multiply on the card pays for what the
				   card only pays for once: the context's first
				   allocations, the first launch of each kernel. A
				   minimum then remembers that for the rest of the
				   run. On a C330 it read 42 ms against well under
				   one for the two samples after it, and the gate
				   shut on an eighteen minute tree over a cost paid
				   before the tree had started.

				   So let the first sample prove the answer is right,
				   which is the other half of its job and the half
				   that cannot be skipped, and let the ones after it
				   say how fast the card is. The minimum stays: it is
				   there for the spread between warm multiplies, and
				   that spread is real. */

				if (prodinfo->gpu_nratio < SQRT_GPU_CALIB)
					prodinfo->gpu_ratio[
						prodinfo->gpu_nratio++] = r;
				prodinfo->gpu_speedup = sqrt_gpu_median(
						prodinfo->gpu_ratio,
						prodinfo->gpu_nratio);

				/* this sample, not the running median the line
				   below reports, so the spread is visible and
				   the first one can be seen for what it is.
				   Both times, because a ratio alone does not
				   say whether the card was slow or the host
				   was quick, and on an SNFS polynomial with
				   tiny coefficients it is the latter: the
				   reduction the CPU does is nearly free. */

				sqrt_infoprintf(prodinfo->obj, "product tree: GPU "
					"sample %u of %u at %.2lf Mbit "
					"(widest %.2lf): GPU %.1lf ms, "
					"CPU %.1lf ms, %.2lfx\n",
					mysample, (uint32)SQRT_GPU_CALIB,
					(double)bits / 1e6, (double)wide / 1e6,
					1e3 * tg, 1e3 * tc, r);

				/* no verdict until there is one to pass */

				if (prodinfo->gpu_speedup > 0)
					sqrt_infoprintf(prodinfo->obj, "product tree: GPU "
						"verified against CPU at %.2lf Mbit, "
						"%.1lfx one CPU multiply, so "
						"levels up to %u nodes\n",
						(double)bits / 1e6,
						prodinfo->gpu_speedup,
						(uint32)prodinfo->gpu_speedup);
			}
		}
		if (bad) {
			for (i = 0; i <= a.degree; i++)
				mpz_set(prod1->coeff[i], a.coeff[i]);
			prod1->degree = a.degree;
		}
		mpz_poly_free(&a);
		mpz_poly_free(&b);
	}

	/* the CPU version consumes prod2; so does the card's, in the sense
	   that nothing reads it afterwards, but it does not free it */

	if (status == 0) {
		for (i = 0; i <= prod2->degree; i++)
			mpz_realloc2(prod2->coeff[i], 1);
	}
	return status;
}

static void multiply_relations(relation_prod_t *prodinfo,
			uint32 index1, uint32 index2,
			mpz_poly_t *prod, uint32 depth) {

	/* multiply together the relations from index1 
	   to index2, inclusive. We proceed recursively to
	   assure that polynomials with approximately equal-
	   size coefficients get multiplied, and also to
	   avoid wasting huge amounts of memory in the
	   beginning when all the polynomials are small
	   but the memory allocated for them is large */

	uint32 i;
	mpz_poly_t prod1, prod2;

	if (index1 == index2) {
		/* base case of recursion */

		relation_to_poly(prodinfo->rlist + index1,
				 prodinfo->c, prod);
		return;
	}

	mpz_poly_init(&prod1);
	mpz_poly_init(&prod2);
	
	if (index1 == index2 - 1) {
		/* base case of recursion */

		relation_to_poly(prodinfo->rlist + index1,
				 prodinfo->c, &prod1);
		relation_to_poly(prodinfo->rlist + index2,
				 prodinfo->c, &prod2);
	}
	else {
		/* recursively compute the product of the first
		   half and the last half of the relations */

		uint32 mid = (index1 + index2) / 2;
#pragma omp parallel
#pragma omp single
		{
#pragma omp task
		multiply_relations(prodinfo, index1, mid, &prod1,
					depth + 1);
#pragma omp task
		multiply_relations(prodinfo, mid + 1, index2, &prod2,
					depth + 1);
#pragma omp taskwait
		}
	}

	/* Multiply them together and save the result. No splitting: the
	   top level of this recursion runs outside any parallel region,
	   so it would qualify, but it is also the point where prod1,
	   prod2 and the accumulator are all live at full size -- the
	   memory peak of the whole square root. One multiply out of a
	   tree of millions is not worth several GB there. */

	if (!try_gpu_mul(prodinfo, &prod1, &prod2, depth)) {
		/* done on the card */
	}
	else if (!sqrt_prof.on) {

		/* timed even with the profiler off, because this is the
		   half of the gate's ratio the host provides: a node the
		   gate turned away is a free measurement of what the level
		   costs without the card. One clock read either side of a
		   multiply that runs for seconds */

		double el = prof_now();

		mpz_poly_mul(&prod1, &prod2, prodinfo->monic_poly, 1, 0);
		sqrt_note_cpu_mul(prodinfo, depth, prof_now() - el);
	}
	else {
		uint32 L = (depth < SQRT_PROF_DEPTH) ?
				depth : SQRT_PROF_DEPTH - 1;
		double el = prof_now();
		uint64 b;

		mpz_poly_mul(&prod1, &prod2, prodinfo->monic_poly, 1, 0);
		el = prof_now() - el;
		sqrt_note_cpu_mul(prodinfo, depth, el);
		b = (uint64)mpz_sizeinbase(prod1.coeff[0], 2);

#pragma omp atomic
		sqrt_prof.time[L] += el;
#pragma omp atomic
		sqrt_prof.count[L]++;
		if (b > sqrt_prof.bits[L]) {
#pragma omp critical(sqrtprof)
			if (b > sqrt_prof.bits[L])
				sqrt_prof.bits[L] = b;
		}
	}

	for (i = 0; i <= prod1.degree; i++)
		mpz_swap(prod->coeff[i], prod1.coeff[i]);
	prod->degree = prod1.degree;
	mpz_poly_free(&prod1);
	mpz_poly_free(&prod2);
}

/*-------------------------------------------------------------------*/
#define ISQRT_NUM_ATTEMPTS 10

static uint32 get_initial_inv_sqrt(msieve_obj *obj, mpz_poly_t *alg_poly,
				mpz_poly_t *prod, mpz_poly_t *init_roots,
				uint32 max_roots, uint32 *num_roots_out,
				mpz_t q_out) {

	/* find the prime q_out and all sign-distinct initial reciprocal
	   square roots of prod(x) mod q_out to use for the Newton iteration.
	   When alg_poly has no irreducible prime (e.g. Phi_24, Phi_15, Phi_20),
	   pick a squarefree prime with the fewest irreducible factors and no
	   linear roots, then factor mod q and combine per-factor roots via CRT. */

	uint32 i;
	uint32 q = 0, start_q;
	uint32 nroots = 0;
	int logged_crt = 0;

	*num_roots_out = 0;
	alg_poly->degree++;

	start_q = mpz_get_ui(q_out);

	for (i = 0; i < ISQRT_NUM_ATTEMPTS; i++) {
		if (!logged_crt && get_prime_for_sqrt(alg_poly, start_q + 1, &q) == 0) {
			nroots = inv_sqrt_mod_q_all(init_roots, max_roots, prod,
					alg_poly, q, &obj->seed1, &obj->seed2);
			if (nroots > 0)
				break;
			start_q = q;
			continue;
		}

		/* no irreducible prime found in 100 tries: pick a squarefree
		   prime with no linear roots and minimal factor count */
		if (!logged_crt) {
			logprintf(obj, "note: no irreducible prime found, "
				"factoring mod q for CRT square roots\n");
			logged_crt = 1;
		}

		{
			prime_sieve_t ps;
			uint32 j, best_q = 0, best_k = 0, last_q = start_q + 1;

			init_prime_sieve(&ps, start_q + 1, (uint32)(-1));
			for (j = 0; j < 100; j++) {
				uint32 tmp_q = get_next_prime(&ps);
				uint32 roots[MAX_POLY_DEGREE];
				uint32 high_coeff = 0, k;

				last_q = tmp_q;
				if (poly_get_zeros(roots, alg_poly, tmp_q,
						&high_coeff, 1) > 0 ||
				    high_coeff == 0)
					continue;

				k = count_poly_factors_mod_q(alg_poly, tmp_q,
						&obj->seed1, &obj->seed2);
				if (k >= 2 && (best_k == 0 || k < best_k)) {
					best_k = k;
					best_q = tmp_q;
					if (k == 2)
						break;
				}
			}
			free_prime_sieve(&ps);

			if (best_q == 0) {
				start_q = last_q;
				continue;
			}
			q = best_q;
			nroots = inv_sqrt_mod_q_all(init_roots, max_roots, prod,
					alg_poly, q, &obj->seed1, &obj->seed2);
			if (nroots > 0)
				break;
			start_q = q;
		}
	}

	alg_poly->degree--;

	if (nroots == 0) {
		logprintf(obj, "error: cannot recover square root mod q\n");
		return 0;
	}

	if (nroots > 1)
		logprintf(obj, "initial square root is modulo %u (%u CRT roots)\n",
				q, nroots);
	else
		logprintf(obj, "initial square root is modulo %u\n", q);
	*num_roots_out = nroots;
	mpz_set_ui(q_out, (unsigned long)q);
	return 1;
}

/*-------------------------------------------------------------------*/
static uint32 get_final_sqrt(msieve_obj *obj, mpz_poly_t *alg_poly,
			mpz_poly_t *prod, mpz_poly_t *init_roots,
			uint32 num_roots, mpz_poly_t *isqrt_mod_q,
			mpz_t q, void **gpu_io) {

	/* the main q-adic Newton iteration. On input, init_roots[0..num_roots-1]
	   contains the starting values of the reciprocal square root R[0](x) of
	   the polynomial prod(x) modulo q. The iteration is

	   R[k](x) = R[k-1](x) * (3 - prod(x)*R[k-1](x)^2) / 2 mod (q^(2^k))

	   and at the end of iteration k, prod(x)*R[k-1](x)^2 mod (q^(2^k))
	   is 1. We keep iterating until q^(2^k) is larger than the
	   size of the coefficients of the square root (i.e. about half
	   the size of the coefficients of prod(x)). Then the square
	   root to use is R[k](x) * prod(x) mod (q^(2^k)), which is
	   written to isqrt_mod_q */

	uint32 i, j;
	uint64 prod_bits, prod_max_bits;
	uint32 num_iter;
	double t0 = 0, t1 = 0, prev_modq = 0, prev_mul = 0;
	uint32 prev_gpu = 0;
	int halved = 0;
	mpz_poly_t *chain = NULL;
	mpz_t *qs = NULL;
	mpz_poly_t tmp_poly;
	uint32 qs_alloc = 0;
	void *gpu = *gpu_io;

	/* initialize */

	mpz_poly_bits(prod, &prod_bits, &prod_max_bits);

	/* since prod(x) only matters mod q^(2^(final_k)), we can
	   cut the memory use in half by changing prod(x) to this.
	   Remember final_k as well */

	/* Squaring q up to its final size is not cheap at the top --
	   the last one is a multiply the size of the modulus itself,
	   single threaded inside GMP, and it is the gap between two
	   bursts of work on the card. It was being paid three times
	   over: here to find the count, again to build the chain of
	   residues, and again in the iteration. Keep the sequence. */

	i = mpz_get_ui(q);
	for (num_iter = 0; mpz_sizeinbase(q, 2) < 
				prod_max_bits / 2 + 4000; num_iter++) {
		if (num_iter == qs_alloc) {
			qs_alloc = qs_alloc ? 2 * qs_alloc : 16;
			qs = (mpz_t *)xrealloc(qs, qs_alloc *
						sizeof(mpz_t));
		}
		mpz_mul(q, q, q);
		mpz_init_set(qs[num_iter], q);
	}

	/* q is at its final size here, before being wound back to the
	   seed, so this is where the card can be told how big the lift
	   will get -- and it is the only place that knows. Whatever
	   context the product tree left behind was sized for something
	   else: either a guess at the root product made from one node
	   partway up the tree, or whatever a node later asked it to
	   grow to. Neither is this.

	   The guess is low on a C209 by about a quarter, and the tree
	   only corrects it by growing when it actually sends a node to
	   the card. So a tree that declines every node -- which is what
	   a gate reading under one node does -- leaves the lift holding
	   a context too small for its last and largest step, and that
	   step is two thirds of the lift. Measured: 683 seconds on the
	   CPU where the step before it, half the size, took 178 on the
	   card.

	   Free the old one before building the new one rather than
	   after. They do not both fit: on that C209 the tree's was
	   19.3 GB and the lift wants 23.2 of a 39.1 GB card. A NULL
	   context means every call below declines and the CPU path
	   runs exactly as it did; it is not an error */

	{
		uint64 want = (uint64)mpz_sizeinbase(q, 2);

		if (gpu != NULL && sqrt_gpu_max_q(gpu) < want) {
			sqrt_infoprintf(obj, "square root: lift needs %.0lf Mbit, "
					"the tree left %.0lf, rebuilding\n",
					(double)want / 1e6,
					(double)sqrt_gpu_max_q(gpu) / 1e6);
			sqrt_gpu_free(gpu);
			gpu = NULL;
			*gpu_io = NULL;
		}
		if (gpu == NULL) {
			gpu = sqrt_gpu_init(obj, want, alg_poly->degree);
			*gpu_io = gpu;
		}
	}

	mpz_poly_mod_q(prod, q, prod);

	/* The loop below wants prod(x) mod q at every step, and q is
	   squared each time, so every modulus divides the next and
	   prod mod q[j] is (prod mod q[j+1]) mod q[j]. Reducing the
	   same fixed prod(x) by each modulus from scratch -- which is
	   what this did -- is a full width division every step, and on
	   rsa120 that was 38.8% of the lift. A chain built downward is
	   balanced divisions of halving size instead: a geometric
	   series costing about twice the first one.

	   It costs another prod(x) in memory, give or take, which is
	   why no_sqrt_chain turns it off. The memory comes back as the
	   loop climbs, since each residue is handed over and freed, so
	   the peak is here at the bottom rather than at the top where
	   the square root's own peak is. */

	t0 = prof_now();
	if (num_iter > 1 && (obj->nfs_args == NULL ||
			strstr(obj->nfs_args, "no_sqrt_chain") == NULL)) {
		uint32 cj;
		uint64 kept = 0;

		chain = (mpz_poly_t *)xcalloc((size_t)num_iter - 1,
					sizeof(mpz_poly_t));

		for (cj = 0; cj < num_iter - 1; cj++)
			mpz_poly_init(chain + cj);

		/* r[n-1] is prod itself, already reduced against the
		   modulus the lift ends at, so start from it */

		for (cj = num_iter - 1; cj-- > 0; ) {
			mpz_poly_mod_q(cj + 1 < num_iter - 1 ?
					chain + (cj + 1) : prod,
					qs[cj], chain + cj);
			kept += (uint64)mpz_sizeinbase(qs[cj], 2) *
					(chain[cj].degree + 1);
		}
		sqrt_prof.lift_chain = prof_now() - t0;
		sqrt_infoprintf(obj, "square root: prod mod q chained over %u steps, %.2lf GB, %.1lf s\n",
				num_iter - 1, (double)kept / 8e9,
				sqrt_prof.lift_chain);
	}

	mpz_set_ui(q, (unsigned long)i);
	mpz_realloc2(q, 33);

	/* do the main iteration across each CRT starting root, reusing
	   prod, qs[], chain[], and the GPU context on retries. */

	mpz_poly_init(&tmp_poly);
	{
		uint32 r_idx;
		int chain_freed = 0;
		uint32 converged = 0;
		mpz_ptr final_q = num_iter ? qs[num_iter - 1] : q;

		for (r_idx = 0; r_idx < num_roots; r_idx++) {
			int is_last = (r_idx + 1 == num_roots);

			for (j = 0; j <= init_roots[r_idx].degree; j++)
				mpz_set(isqrt_mod_q->coeff[j],
					init_roots[r_idx].coeff[j]);
			isqrt_mod_q->degree = init_roots[r_idx].degree;
			for (; j <= MAX_POLY_DEGREE; j++)
				mpz_set_ui(isqrt_mod_q->coeff[j], 0);

			for (i = 0; i < num_iter; i++) {
				mpz_t *qi = &qs[i];

				t0 = sqrt_prof.on ? prof_now() : 0;
				if (chain != NULL && i + 1 < num_iter) {
					if (is_last) {
						for (j = 0; j <= chain[i].degree; j++)
							mpz_swap(tmp_poly.coeff[j],
								 chain[i].coeff[j]);
						tmp_poly.degree = chain[i].degree;
						mpz_poly_free(chain + i);
					}
					else {
						for (j = 0; j <= chain[i].degree; j++)
							mpz_set(tmp_poly.coeff[j],
								chain[i].coeff[j]);
						tmp_poly.degree = chain[i].degree;
					}
				}
				else if (sqrt_gpu_mod_q(gpu, prod, *qi, &tmp_poly))
					mpz_poly_mod_q(prod, *qi, &tmp_poly);
				else if (sqrt_prof.on)
					sqrt_prof.lift_modq_gpu++;
				if (sqrt_prof.on) {
					t1 = prof_now();
					sqrt_prof.lift_modq += t1 - t0;
					t0 = t1;
				}

				if (sqrt_gpu_mul_mod_q(gpu, &tmp_poly, isqrt_mod_q,
							alg_poly, *qi, 0)) {
					mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1);
					mpz_poly_mod_q(&tmp_poly, *qi, &tmp_poly);
				}

				halved = 0;
				if (sqrt_gpu_mul_mod_q(gpu, &tmp_poly, isqrt_mod_q,
							alg_poly, *qi, 1)) {
					mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1);
					mpz_poly_mod_q(&tmp_poly, *qi, &tmp_poly);
				}
				else {
					halved = 1;
				}

				if (!halved) {
				mpz_sub_ui(tmp_poly.coeff[0], tmp_poly.coeff[0],
						(unsigned long)3);

#pragma omp parallel for
				for (j = 0; j <= tmp_poly.degree; j++) {
					mpz_t *c = tmp_poly.coeff + j;
					if (mpz_sgn(*c) != 0) {
						mpz_neg(*c, *c);
						if (mpz_tstbit(*c, (unsigned long)0))
							mpz_add(*c, *c, *qi);
						mpz_tdiv_q_2exp(*c, *c, (unsigned long)1);
					}
				}
				}

				if (sqrt_gpu_mul_mod_q(gpu, &tmp_poly, isqrt_mod_q,
							alg_poly, *qi, 0)) {
					mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 1, 1);
					mpz_poly_mod_q(&tmp_poly, *qi, isqrt_mod_q);
				}
				else {
					for (j = 0; j <= tmp_poly.degree; j++)
						mpz_set(isqrt_mod_q->coeff[j],
							tmp_poly.coeff[j]);
					isqrt_mod_q->degree = tmp_poly.degree;
				}
				if (sqrt_prof.on) {
					sqrt_prof.lift_mul += prof_now() - t0;
					sqrt_prof.lift_steps++;
					if (num_roots > 1)
						logprintf(obj, "  lift step %2u (root %u/%u): q %8.3lf Mbit, prod mod q %7.2lf s%s, multiplies %7.2lf s\n",
								i, r_idx + 1, num_roots,
								(double)mpz_sizeinbase(*qi, 2) / 1e6,
								sqrt_prof.lift_modq - prev_modq,
								(sqrt_prof.lift_modq_gpu > prev_gpu) ?
									" (gpu)" : "",
								sqrt_prof.lift_mul - prev_mul);
					else
						logprintf(obj, "  lift step %2u: q %8.3lf Mbit, prod mod q %7.2lf s%s, multiplies %7.2lf s\n",
								i, (double)mpz_sizeinbase(*qi, 2) / 1e6,
								sqrt_prof.lift_modq - prev_modq,
								(sqrt_prof.lift_modq_gpu > prev_gpu) ?
									" (gpu)" : "",
								sqrt_prof.lift_mul - prev_mul);
					prev_modq = sqrt_prof.lift_modq;
					prev_mul = sqrt_prof.lift_mul;
					prev_gpu = sqrt_prof.lift_modq_gpu;
				}
			}
			if (is_last && chain != NULL && num_iter > 1)
				chain_freed = 1;

			mpz_poly_mul(isqrt_mod_q, prod, alg_poly, is_last ? 1 : 0, 0);
			mpz_poly_mod_q(isqrt_mod_q, final_q, isqrt_mod_q);

#pragma omp parallel for
			for (i = 0; i <= isqrt_mod_q->degree; i++) {
				mpz_t *c = isqrt_mod_q->coeff + i;
				size_t limbs = mpz_size(*c);

				if (limbs == mpz_size(final_q) &&
				    mpz_getlimbn(*c, (mp_size_t)(limbs-1)) ==
					mpz_getlimbn(final_q, (mp_size_t)(limbs-1)) &&
				    mpz_getlimbn(*c, (mp_size_t)(limbs-2)) ==
					mpz_getlimbn(final_q, (mp_size_t)(limbs-2)) &&
				    mpz_getlimbn(*c, (mp_size_t)(limbs-3)) ==
					mpz_getlimbn(final_q, (mp_size_t)(limbs-3))) {
					mpz_sub(*c, *c, final_q);
				}
			}

			mpz_poly_bits(isqrt_mod_q, &prod_bits, &prod_max_bits);
			if (prod_bits < (isqrt_mod_q->degree + 1) *
					mpz_sizeinbase(final_q, 2) - 100) {
				if (num_roots > 1)
					logprintf(obj, "square root: converged on CRT root %u of %u\n",
							r_idx + 1, num_roots);
				converged = 1;
				break;
			}
			if (num_roots > 1)
				sqrt_infoprintf(obj, "square root: CRT root %u of %u did not converge\n",
						r_idx + 1, num_roots);
		}

		mpz_poly_free(&tmp_poly);
		if (chain != NULL) {
			if (!chain_freed) {
				for (j = 0; j + 1 < num_iter; j++)
					mpz_poly_free(chain + j);
			}
			free(chain);
		}
		for (j = 0; j < num_iter; j++)
			mpz_clear(qs[j]);
		free(qs);

		if (sqrt_prof.on) {
			double tot = sqrt_prof.lift_modq + sqrt_prof.lift_mul +
					sqrt_prof.lift_chain;

			logprintf(obj, "lift: %u steps, chain %.1lf s (%.1lf%%), prod mod q %.1lf s (%.1lf%%, %u on the card), multiplies %.1lf s (%.1lf%%)\n",
					sqrt_prof.lift_steps, sqrt_prof.lift_chain,
					100.0 * sqrt_prof.lift_chain / (tot + 1e-9),
					sqrt_prof.lift_modq,
					100.0 * sqrt_prof.lift_modq / (tot + 1e-9),
					sqrt_prof.lift_modq_gpu, sqrt_prof.lift_mul,
					100.0 * sqrt_prof.lift_mul / (tot + 1e-9));
		}

		if (!converged) {
			logprintf(obj, "Newton iteration failed to converge\n");
			return 0;
		}
		return 1;
	}
}

/*-------------------------------------------------------------------*/
static void convert_to_integer(mpz_poly_t *alg_sqrt, mpz_t n,
				mpz_t c, mpz_t m1, 
				mpz_t m0, mpz_t res) {

	/* given the completed square root, apply the homomorphism
	   to convert the polynomial to an integer. We do this
	   by evaluating alg_sqrt at -c*m0/m1, with all calculations
	   performed mod n */

	uint32 i;
	mpz_t m1_pow;
	mpz_t m0c;

	mpz_init_set(m1_pow, m1);
	mpz_poly_mod_q(alg_sqrt, n, alg_sqrt);

	mpz_init_set_ui(m0c, 0);
	mpz_submul(m0c, m0, c);
	mpz_mod(m0c, m0c, n);

	i = alg_sqrt->degree;
	mpz_set(res, alg_sqrt->coeff[i]);
	while (--i) {
		mpz_mul(res, res, m0c);
		mpz_addmul(res, m1_pow, alg_sqrt->coeff[i]);
		mpz_mul(m1_pow, m1_pow, m1);
	}
	mpz_mul(res, res, m0c);
	mpz_addmul(res, m1_pow, alg_sqrt->coeff[i]);
	mpz_mod(res, res, n);

	mpz_clear(m1_pow);
	mpz_clear(m0c);
}

/*-------------------------------------------------------------------*/
void alg_square_root(msieve_obj *obj, mpz_poly_t *alg_poly, 
			mpz_t n, mpz_t c, mpz_t m1, 
			mpz_t m0, abpair_t *rlist, 
			uint32 num_relations, uint32 check_q,
			mpz_t sqrt_a) {
	
	/* external interface for computing the algebraic
	   square root */

	uint32 i;
	mpz_poly_t d_alg_poly;
	mpz_poly_t prod;
	mpz_poly_t alg_sqrt;
	mpz_poly_t *init_roots;
	uint32 num_init_roots = 0;
	relation_prod_t prodinfo;
	double log2_prodsize;
	mpz_t q;

	/* initialize */

	mpz_init(q);
	mpz_poly_init(&d_alg_poly);
	mpz_poly_init(&prod);
	mpz_poly_init(&alg_sqrt);
	init_roots = (mpz_poly_t *)xcalloc(MAX_CRT_SQRT, sizeof(mpz_poly_t));
	for (i = 0; i < MAX_CRT_SQRT; i++)
		mpz_poly_init(init_roots + i);

	if (mpz_cmp_ui(alg_poly->coeff[alg_poly->degree], 1) != 0) {
		printf("error: sqrt requires input poly to be monic\n");
		exit(-1);
	}
	alg_poly->degree--;

	/* multiply all the relations together */

	prodinfo.monic_poly = alg_poly;
	prodinfo.rlist = rlist;
	mpz_init_set(prodinfo.c, c);
	prodinfo.obj = obj;
	prodinfo.gpu = NULL;
	prodinfo.gpu_tried = 0;
	prodinfo.gpu_calib = 0;
	prodinfo.gpu_nratio = 0;
	prodinfo.gpu_speedup = 0;

	/* zero means never measured, and these are read before
	   anything writes them */

	memset(prodinfo.lvl_gpu, 0, sizeof(prodinfo.lvl_gpu));
	memset(prodinfo.lvl_cpu, 0, sizeof(prodinfo.lvl_cpu));
	memset(prodinfo.lvl_bits, 0, sizeof(prodinfo.lvl_bits));
	memset(prodinfo.lvl_wait, 0, sizeof(prodinfo.lvl_wait));

	memset(&sqrt_prof, 0, sizeof(sqrt_prof));
	sqrt_prof.on = (obj->nfs_args != NULL &&
			strstr(obj->nfs_args, "sqrt_profile") != NULL);
	sqrt_prof.wall = prof_now();

	logprintf(obj, "multiplying %u relations\n", num_relations);
	multiply_relations(&prodinfo, 0, num_relations - 1, &prod, 0);
	sqrt_prof.wall = prof_now() - sqrt_prof.wall;

	if (sqrt_prof.on) {
		uint32 L;
		double tot = 0;

		for (L = 0; L < SQRT_PROF_DEPTH; L++)
			tot += sqrt_prof.time[L];
		logprintf(obj, "relation product tree: %.1lf s wall, %.1lf s in multiplies\n",
				sqrt_prof.wall, tot);
		for (L = 0; L < SQRT_PROF_DEPTH; L++) {
			if (sqrt_prof.count[L] == 0)
				continue;
			logprintf(obj, "  level %2u: %8u nodes, %8.2lf s (%5.1lf%%), top coefficient %8.4lf Mbit%s\n",
					L, sqrt_prof.count[L], sqrt_prof.time[L],
					100.0 * sqrt_prof.time[L] / (tot + 1e-9),
					(double)sqrt_prof.bits[L] / 1e6,
					(L + 1 == SQRT_PROF_DEPTH) ?
						" (and everything below)" : "");
		}
	}
	logprintf(obj, "multiply complete, coefficients have about "
			"%3.2lf million bits\n",
			(double)mpz_sizeinbase(prod.coeff[0], 2) / 1e6);

	/* perform a sanity check on the result */

	i = verify_product(&prod, rlist, num_relations, 
				check_q, c, alg_poly);
	free(rlist);
	mpz_clear(prodinfo.c);
	if (i == 0) {
		logprintf(obj, "error: relation product is incorrect\n");
		goto finished;
	}

	/* multiply by the square of the derivative of alg_poly;
	   this will guarantee that the square root of prod actually 
	   is an element of the number field defined by alg_poly.
	   If we didn't do this, we run the risk of the main Newton
	   iteration not converging */

	mpz_poly_monic_derivative(alg_poly, &d_alg_poly);
	mpz_poly_mul(&d_alg_poly, &d_alg_poly, alg_poly, 0, 0);
	mpz_poly_mul(&prod, &d_alg_poly, alg_poly, 1, 0);

	/* pick the initial small prime to start the Newton iteration.
	   To save both time and memory, choose an initial prime 
	   such that squaring it a large number of times will produce
	   a value just a little larger than we need to calculate
	   the square root.
	
	   Note that contrary to what some authors write, pretty much
	   any starting prime is okay. The Newton iteration has a division
	   by 2, so that 2 must be invertible mod the prime (this is
	   guaranteed for odd primes). Also, the Newton iteration will
	   fail if both square roots have the same value mod the prime;
	   however, even a 16-bit prime makes this very unlikely */

	i = mpz_size(prod.coeff[0]);
	log2_prodsize = (double)GMP_LIMB_BITS * (i - 2) +
			log(mpz_getlimbn(prod.coeff[0], (mp_size_t)(i-1)) *
				pow(2.0, (double)GMP_LIMB_BITS) +
			    mpz_getlimbn(prod.coeff[0], (mp_size_t)(i-2))) / 
			M_LN2 + 10000;

	while (log2_prodsize > 31.5)
		log2_prodsize *= 0.5;

	mpz_set_d(q, (uint32)pow(2.0, log2_prodsize) + 1);

	/* get the initial inverse square root(s) */

	if (!get_initial_inv_sqrt(obj, alg_poly, &prod,
				init_roots, MAX_CRT_SQRT, &num_init_roots, q)) {
		goto finished;
	}

	/* compute the actual square root */

	if (get_final_sqrt(obj, alg_poly, &prod, init_roots, num_init_roots,
				&alg_sqrt, q, &prodinfo.gpu))
		convert_to_integer(&alg_sqrt, n, c, m1, m0, sqrt_a);

finished:
	sqrt_gpu_free(prodinfo.gpu);
	for (i = 0; i < MAX_CRT_SQRT; i++)
		mpz_poly_free(init_roots + i);
	free(init_roots);
	mpz_poly_free(&prod);
	mpz_poly_free(&alg_sqrt);
	mpz_poly_free(&d_alg_poly);
	mpz_clear(q);
	alg_poly->degree++;
}
