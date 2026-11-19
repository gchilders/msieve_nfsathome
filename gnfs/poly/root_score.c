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

#include "poly.h"

#define ROOT_BUF_SIZE 200

/*------------------------------------------------------------------*/
static double get_root_freq(mpz_poly_t *poly, 
			uint32 initial_root, uint32 p,
			uint32 reversed) {
	
	/* find the number of roots of poly mod p^k for
	   all k where p^k <= PRIME_BOUND, then add up
	   the resulting contribution to random values of
	   poly. If reversed is nonzero, use the reversed
	   polynomial x^d * poly(1/x) instead, which is how
	   projective roots are handled */

	uint32 i, j, k, t;
	uint32 coeffs[MAX_POLY_DEGREE + 1];
	uint32 roots[2][ROOT_BUF_SIZE];
	uint32 max_power, power, degree;
	uint32 num_roots, num_new_roots, cur;
	double contrib;

	/* find the largest power of p that does not exceed 65000 */

	max_power = 1;
	power = p;
	while (1) {
		uint32 next_power = power * p;
		if (next_power > 65000)
			break;

		power = next_power;
		max_power++;
	}

	/* compute poly mod power */

	degree = poly->degree;
	for (i = 0; i <= degree; i++) {
		coeffs[i] = mpz_fdiv_ui(poly->coeff[reversed ? 
					degree - i : i], power);
	}
	while (degree > 0 && coeffs[degree] == 0)
		degree--;

	/* there is only one root mod p */

	cur = 0;
	num_roots = 1;
	roots[cur][0] = initial_root;
	power = p;
	contrib = 1.0 / power;

	for (i = 2; i <= max_power; i++) {

		uint32 next_power = power * p;
		uint32 *old_roots = roots[cur];
		uint32 *new_roots = roots[1 - cur];

		/* search for roots mod p^i using the roots
		   mod p^(i-1). All roots mod p^i must have a 
		   known value r mod p^(i-1), and since 
		   2*(i-1) >= i,

		   	poly(r + t*p^(i-1)) = poly(r) + 
		   		t*p^(i-1)*poly'(r)  mod p^i

		   so the values at the p candidates r + t*p^(i-1)
		   are a chain of modular additions starting from
		   poly(r). One root mod p^(i-1) can be a multiple
		   root, and can give rise to several roots mod 
		   p^i, or to no roots at all */

		for (j = num_new_roots = 0; j < num_roots; j++) {

			uint32 r = old_roots[j];
			uint32 val = coeffs[degree] % next_power;
			uint32 dval = 0;
			uint32 step, x;

			/* Horner's rule for poly(r) mod p^i and
			   poly'(r) mod p */

			for (k = degree; k; k--) {
				dval = (dval * r + val) % p;
				val = (val * r + coeffs[k-1]) % next_power;
			}
			step = dval * power;

			for (t = 0, x = r; t < p; t++, x += power) {
				if (val == 0 && 
				    num_new_roots < ROOT_BUF_SIZE) {
					new_roots[num_new_roots++] = x;
				}
				val = mp_modadd_1(val, step, next_power);
			}
		}

		if (num_new_roots == 0)
			break;

		/* add in the contribution due to roots mod p^i 
		   and make the new roots into the old roots */

		contrib += (double)num_new_roots / next_power;
		cur = 1 - cur;
		power = next_power;
		num_roots = num_new_roots;
	}

	/* for ordinary roots, contrib would be 1/(p-1)
	   asymptotically */

	return contrib * p / (p + 1);
}

/*------------------------------------------------------------------*/
#define SMALL_PRIME_BOUND 100

uint32 analyze_poly_roots(mpz_poly_t *poly, uint32 prime_bound,
				double *result) {

	/* analyze a polynomial for root properties (i.e.
	   compute Murphy's 'alpha' value) */

	uint32 i, j;
	double root_score;
	uint32 prime;

	/* all linear polynomials have the same root properties;
	   note that we still must treat them as generating 
	   homogeneous polynomial values and *not* as random
	   numbers. A linear NFS polynomial will always have one
	   root modulo each prime p, leading to a fixed but
	   nonzero alpha value */

	if (poly->degree == 1) {
		*result = 0.569959993064325;
		return 0;
	}

	/* roots of (poly mod p) can be either ordinary or special.
	   An ordinary root mod p corresponds to exactly one root
	   mod p^k for all k > 1. Murphy shows that for each ordinary 
	   root of (poly mod p) the contribution to the size of a
	   random sieve value due to all powers of p is log(p) * 
	   p/(p^2-1). 
	   
	   We compare this to the contribution of powers of p to 
	   the size of a random number. 1 in p random numbers are 
	   divisible by p, 1 in p^2 random numbers are divisible by
	   p^2, etc. Adding up all of these contributions and summing
	   the resulting geometric series yields an average contribution
	   of log(p) / (p-1). 
	   
	   Hence the root score for poly is the sum of the difference 
	   between the contribution of powers of p in sieve values 
	   compared to the contribution to a random number. When there 
	   are k ordinary roots mod p, root_score is the sum of 

	               log(p) * (1/(p-1) - k*p/(p^2-1))

	   for the first few p, meaning that dividing the small primes 
	   out of sieve values makes their size exp(root_score) times 
	   smaller than dividing the small primes out of a random number.

	   When the number of roots mod p^k changes with k, Murphy's 
	   formula for the contribution is inaccurate (usually it's too
	   small), so we have to take special measures to compute the 
	   contribution of the roots accurately. Roots become special 
	   if p divides the discriminant of poly, and basically the only 
	   effective way to compute the size of the contribution from 
	   special roots is to find the number of roots mod p^k for the
	   first few k and then explicitly sum the first few terms in 
	   the (formerly geometric) series. Many thanks to Kleinjung 
	   and Franke whose pol5 code handles special roots efficiently */

	root_score = 0;
	for (i = prime = 0; i < PRECOMPUTED_NUM_PRIMES; i++) {

		uint32 roots[MAX_POLY_DEGREE];
		uint32 mult[MAX_POLY_DEGREE];
		uint32 high_coeff;
		uint32 num_roots, num_ordinary_roots;
		double contrib;

		/* test if next prime will exceed the bound */

		if (prime + prime_delta[i] > SMALL_PRIME_BOUND || 
		    prime + prime_delta[i] > prime_bound)
			break;

		/* find the roots of poly mod prime and determine if
		   any are multiple roots (this is the telltale sign
		   that the root is special) */

		prime += prime_delta[i];
		num_roots = poly_get_zeros_and_mult(roots, mult, poly, 
					prime, &high_coeff);

		contrib = 1.0 / (prime - 1);

		/* test each root for specialness */

		for (j = num_ordinary_roots = 0; j < num_roots; j++) {
			if (mult[j] == 0)
				num_ordinary_roots++;
			else
				contrib -= get_root_freq(poly, roots[j], 
							prime, 0);
		}
		
		/* projective roots are always handled specially; 
		   they are the roots of poly(1/x) at zero */

		if (high_coeff == 0)
			contrib -= get_root_freq(poly, 0, prime, 1);

		/* add in the root score contribution for prime */

		root_score += log((double)prime) * (contrib - 
						(double)num_ordinary_roots * 
						prime / (prime * prime - 1));
	}

	/* for the larger primes, assume that all roots are
	   ordinary, so that only the number of roots modulo
	   prime i matter */

	for (; i < PRECOMPUTED_NUM_PRIMES; i++) {
		uint32 num_roots;
		uint32 dummy_roots[MAX_POLY_DEGREE];
		uint32 high_coeff;

		prime += prime_delta[i];
		if (prime > prime_bound)
			break;

		num_roots = poly_get_zeros(dummy_roots, poly, 
					prime, &high_coeff, 1);
		if (high_coeff == 0)
			num_roots++;

		root_score += (1.0 - (double)num_roots * prime / 
					(prime + 1)) * log((double)prime) / 
					(prime - 1);
	}

	*result = root_score;
	return 0;
}

/*------------------------------------------------------------------*/
uint32 analyze_poly_roots_projective(mpz_poly_t *poly, 
				uint32 prime_bound,
				double *result) {

	/* compute the contribution of projective roots
	   to random vaues of poly() */

	uint32 i;
	double root_score;
	uint32 prime;

	root_score = 0;
	for (i = prime = 0; i < PRECOMPUTED_NUM_PRIMES; i++) {

		prime += prime_delta[i];
		if (prime > prime_bound)
			break;

		/* only projective roots contribute */

		if (mpz_fdiv_ui(poly->coeff[poly->degree], prime) == 0) {
			root_score -= log((double)prime) *
					get_root_freq(poly, 0, prime, 1);
		}
	}

	*result = root_score;
	return 0;
}

/*------------------------------------------------------------------*/
/* A fast approximation to the projective part of alpha, counting
   only p = 2, 3, 5, 7 and roots mod p^k for p^k up to 2^8, 3^5, 
   5^3, 7^2.

   The projective roots are the roots y = 0 mod p of the reversed
   polynomial r(y) = y^d * poly(1/y). With K the largest exponent,
   each residue class mod p^i contains p^(K-i) residues y mod p^K,
   which all have the same r(y) mod p^i, so

	sum_{i=1..K} (number of roots mod p^i) / p^i
		= sum_{y mod p^K, y = 0 mod p} min(v_p(r(y)), K) / p^K

   Every residue y therefore contributes min(v_p(r(y)), K), which 
   only depends on r(y) mod p^K and is tabulated. The valuations
   are summed as integers, and the sum is scaled once by
   -log(p) * p/(p+1) / p^K as in get_root_freq. If p does not 
   divide the leading coefficient there are no projective roots, 
   and r(y) is a unit for every y = 0 mod p */

#define PROJ_APPROX_MOD (256 * 243 * 125 * 49)

static const uint8 proj_val_2[256] = {
	8, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	5, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	6, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	5, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	7, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	5, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	6, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	5, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
	4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
};

static const uint8 proj_val_3[243] = {
	5, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1,
	0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0, 1, 0,
	0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0,
	1, 0, 0, 1, 0, 0, 3, 0, 0, 1, 0, 0, 1, 0, 0, 2,
	0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0,
	0, 4, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0,
	1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0, 1,
	0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0,
	0, 1, 0, 0, 1, 0, 0, 3, 0, 0, 1, 0, 0, 1, 0, 0,
	2, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1,
	0, 0, 4, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0,
	0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0,
	1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 2,
	0, 0, 1, 0, 0, 1, 0, 0, 3, 0, 0, 1, 0, 0, 1, 0,
	0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0,
	1, 0, 0,
};

static const uint8 proj_val_5[125] = {
	3, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
	0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0,
	0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
	0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0,
	0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0,
	1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
	0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
	0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0,
};

static const uint8 proj_val_7[49] = {
	2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0,
	0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
	0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
	0,
};

/* the weight of one unit of valuation, -log(p) * p/(p+1) / p^K */

#define PROJ_WEIGHT_2 (-0.0018050707827081908)
#define PROJ_WEIGHT_3 (-0.0033907786687287335)
#define PROJ_WEIGHT_5 (-0.010729586082894002)
#define PROJ_WEIGHT_7 (-0.034748395518844878)

uint32 analyze_poly_roots_projective_approx(mpz_poly_t *poly, 
					double *result) {

	uint32 i, t;
	uint32 degree = poly->degree;
	uint32 r[MAX_POLY_DEGREE + 1];
	uint32 c[MAX_POLY_DEGREE + 1];
	uint32 lead;
	double score = 0;

	/* reduce the coefficients of the reversed polynomial once,
	   mod 2^8 * 3^5 * 5^3 * 7^2, which fits in 32 bits; the 
	   residues for each prime power follow from that */

	lead = mpz_fdiv_ui(poly->coeff[degree], PROJ_APPROX_MOD);
	if (lead % 2 != 0 && lead % 3 != 0 && lead % 5 != 0 && lead % 7 != 0) {
		*result = 0;
		return 0;
	}
	r[0] = lead;
	for (i = 1; i <= degree; i++)
		r[i] = mpz_fdiv_ui(poly->coeff[degree - i], PROJ_APPROX_MOD);

	/* p = 2: arithmetic mod 2^32 agrees mod 2^8, so nothing 
	   is reduced until the table lookup */

	if (lead % 2 == 0) {
		uint32 sum = 0;

		for (i = 0; i <= degree; i++)
			c[i] = r[i] & 255;

		for (t = 0; t < 256; t += 2) {
			uint32 v = c[degree];
			for (i = degree; i; i--)
				v = v * t + c[i - 1];
			sum += proj_val_2[v & 255];
		}
		score += sum * PROJ_WEIGHT_2;
	}

	/* for the odd primes, with y = p*s the reversed polynomial 
	   is sum_i (c_i * p^i) s^i, and the terms with p^i a multiple
	   of p^K vanish mod p^K; so it has degree at most K-1 in s, 
	   and its values are small enough to be reduced only at the 
	   table lookup */

	if (lead % 3 == 0) {
		uint32 sum = 0;
		uint32 deg3 = MIN(degree, 4);
		uint64 c3[5];

		for (i = 0, t = 1; i <= deg3; i++, t *= 3)
			c3[i] = (r[i] % 243) * t % 243;

		for (t = 0; t < 81; t++) {
			uint64 v = c3[deg3];
			for (i = deg3; i; i--)
				v = v * t + c3[i - 1];
			sum += proj_val_3[v % 243];
		}
		score += sum * PROJ_WEIGHT_3;
	}

	if (lead % 5 == 0) {
		uint32 sum = 0;
		uint32 deg5 = MIN(degree, 2);

		for (i = 0, t = 1; i <= deg5; i++, t *= 5)
			c[i] = (r[i] % 125) * t % 125;

		for (t = 0; t < 25; t++) {
			uint32 v = c[deg5];
			for (i = deg5; i; i--)
				v = v * t + c[i - 1];
			sum += proj_val_5[v % 125];
		}
		score += sum * PROJ_WEIGHT_5;
	}

	if (lead % 7 == 0) {
		uint32 sum = 0;
		uint32 c0 = r[0] % 49;
		uint32 c1 = (r[1] % 49) * 7 % 49;

		for (t = 0; t < 7; t++)
			sum += proj_val_7[(c0 + c1 * t) % 49];
		score += sum * PROJ_WEIGHT_7;
	}

	*result = score;
	return 0;
}
