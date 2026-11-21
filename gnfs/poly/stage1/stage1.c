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

#include <stage1.h>

/* main driver for stage 1 */

/*------------------------------------------------------------------------*/
static void
stage1_bounds_update(poly_search_t *poly, poly_coeff_t *c)
{
	/* determine the parameters for the collision search,
	   given one leading algebraic coefficient a_d */

	uint32 degree = poly->degree;
	double N = mpz_get_d(poly->N);
	double high_coeff = mpz_get_d(c->high_coeff);
	double m0 = pow(N / high_coeff, 1./degree);
	double skewness_min, coeff_max;

	/* we don't know the optimal skewness for this polynomial
	   but at least can bound the skewness. The value of the
	   third-highest coefficient is from Kleinjung's 2006
	   poly selection algorithm as published in Math. Comp. */

	switch (degree) {
	case 4:
		skewness_min = sqrt(m0 / poly->norm_max);
		coeff_max = poly->norm_max;
		break;

	case 5:
		skewness_min = pow(m0 / poly->norm_max, 2./3.);
		coeff_max = poly->norm_max / sqrt(skewness_min);
		break;

	case 6:
		skewness_min = sqrt(m0 / poly->norm_max);
		coeff_max = poly->norm_max / skewness_min;
		break;

	default:
		printf("error: unexpected poly degree %d\n", degree);
		exit(-1);
	}

	c->degree = degree;
	c->m0 = m0;
	c->coeff_max = coeff_max;
	c->p_size_max = coeff_max / skewness_min;

	/* we perform the collision search on a transformed version
	   of N and the low-order rational coefficient m. In the
	   transformed coordinates, a_d is 1 and a_{d-1} is 0. When
	   a hit is found, we undo the transformation to recover
	   the correction to m that makes the new polynomial 'work' */

	mpz_mul_ui(c->trans_N, c->high_coeff, degree);
	mpz_pow_ui(c->trans_N, c->trans_N, degree - 1);
	mpz_mul_ui(c->trans_N, c->trans_N, degree);
	mpz_mul(c->trans_N, c->trans_N, poly->N);
	mpz_root(c->trans_m0, c->trans_N, degree);
}

/*------------------------------------------------------------------------*/
uint32
stage1_add_elapsed(stage1_sieve_data_t *d, double elapsed)
{
	if (d->deadline == 0)
		return 0;

	mutex_lock(&d->elapsed_mutex);
	d->elapsed_total += elapsed;
	if (d->elapsed_total > d->deadline)
		d->deadline_hit = 1;
	mutex_unlock(&d->elapsed_mutex);

	return d->deadline_hit;
}

/*------------------------------------------------------------------------*/
void
handle_collision(task_data_t *task, 
		uint64 p, uint64 special_q,
		uint128 special_q_root, int64 res)
{
	/* the proposed rational coefficient is p*special_q;
	   p and special_q must be coprime */

	poly_coeff_t *c = task->c;
	uint64_2gmp(p, c->p);
	uint64_2gmp(special_q, c->tmp1);
	mpz_gcd(c->tmp2, c->p, c->tmp1);
	if (mpz_cmp_ui(c->tmp2, 1))
		return;

	mpz_mul(c->p, c->p, c->tmp1);

	/* the corresponding correction to trans_m0 is 
	   special_q_root + res * special_q^2, and can be
	   positive or negative */

	mpz_import(c->tmp3, 4, -1, sizeof(uint32), 0, 0, special_q_root.w);
	int64_2gmp(res, c->tmp2);

	mpz_mul(c->tmp1, c->tmp1, c->tmp1);
	mpz_addmul(c->tmp3, c->tmp2, c->tmp1);
	if (fabs(mpz_get_d(c->tmp3)) >
	    c->coeff_max / c->m0 * mpz_get_d(c->p) * mpz_get_d(c->p)) {

		return;
	} 
	mpz_add(c->m, c->trans_m0, c->tmp3);

	/* a lot can go wrong before this function is called!
	   Check that Kleinjung's modular condition is satisfied */

	mpz_pow_ui(c->tmp1, c->m, c->degree);
	mpz_mul(c->tmp2, c->p, c->p);
	mpz_sub(c->tmp1, c->trans_N, c->tmp1);
	mpz_tdiv_r(c->tmp3, c->tmp1, c->tmp2);
	if (mpz_cmp_ui(c->tmp3, 0)) {
		gmp_printf("crap %Zd %Zd %Zd\n", c->high_coeff, c->p, c->m);
		return;
	}

	/* the pair works, now translate the computed m back
	   to the original polynomial. We have

	   computed_m = degree * high_coeff * real_m +
	   			(second_highest_coeff) * p

	   and need to solve for real_m and second_highest_coeff.
	   Per the CADO code: reducing the above modulo
	   degree*high_coeff causes the first term on the right
	   to disappear, so second_highest_coeff can be found
	   modulo degree*high_coeff and real_m then follows */

	mpz_mul_ui(c->tmp1, c->high_coeff, c->degree);
	mpz_tdiv_r(c->tmp2, c->m, c->tmp1);
	mpz_invert(c->tmp3, c->p, c->tmp1);
	mpz_mul(c->tmp2, c->tmp3, c->tmp2);
	mpz_tdiv_r(c->tmp2, c->tmp2, c->tmp1);

	/* make second_highest_coeff as small as possible in
	   absolute value */

	mpz_tdiv_q_2exp(c->tmp3, c->tmp1, 1);
	if (mpz_cmp(c->tmp2, c->tmp3) > 0) {
		mpz_sub(c->tmp2, c->tmp2, c->tmp1);
	}

	/* solve for real_m */
	mpz_submul(c->m, c->tmp2, c->p);
	mpz_tdiv_q(c->m, c->m, c->tmp1);

	/* pass the hit on; the callback is thread-safe, and
	   copies what it needs if it works asynchronously */

	task->d->poly->callback(c->high_coeff, c->p, c->m,
				task->d->poly->callback_data);
}

/*------------------------------------------------------------------------*/
uint64
stage1_sieve_size(poly_coeff_t *c, uint32 p_min, uint32 p_max)
{
	/* A collision at sieve offset res (measured from the
	   middle of the sieve) gives a correction to trans_m0 of
	   about res * q^2, and handle_collision only accepts it 
	   when the correction is below (coeff_max / m0) * P^2, 
	   where P = p1 * p2 * q. So q cancels, and a collision is
	   only useful when |res| is below (coeff_max / m0) * 
	   (p1 * p2)^2, which ranges from (coeff_max / m0) * 
	   p_min^4 to (coeff_max / m0) * p_max^4.

	   When p is as large as the coefficient bound allows,
	   even the smallest of these windows is about the size of
	   p_max^2, the smallest sieve that gives every p at least
	   one entry. For smaller p (e.g. when min_specialq is 
	   large) the windows are much smaller than p_max^2, and 
	   sieving all of p_max^2 finds mostly collisions that will 
	   be rejected, so only sieve a window. Roots of p with p^2
	   larger than the sieve then sometimes have no entry.

	   Sizing the sieve for the smallest window loses most of 
	   the collisions that the larger pairs of p would allow,
	   while sizing it for the largest window makes the 
	   collision search do much more work. Experiments found
	   the window for the middle of the range of p1 * p2, 
	   that is p_min * p_max, to work best */

	double pp = (double)p_min * p_max;
	double window = 2 * c->coeff_max / c->m0 * pp * pp;

	/* round up to an even number; rounding down would make
	   sieve_size smaller than p_max^2 when the latter is odd,
	   so that a p equal to p_max would have no room in the
	   sieve */

	uint64 sieve_size = ((uint64)p_max * p_max + 1) & (uint64)(~1);

	if (window < sieve_size)
		sieve_size = ((uint64)window + 1) & (uint64)(~1);

	return MAX(sieve_size, 2);
}

/*------------------------------------------------------------------------*/
void
stage1_yield_init(stage1_yield_t *y, uint32 p_min, uint32 p_max)
{
	memset(y, 0, sizeof(stage1_yield_t));
	y->log_p_min = log(MAX(p_min, 1) * 0.999);
	y->log_p_max = log(MAX(p_max, 1) * 1.001);
}

/*------------------------------------------------------------------------*/
void
stage1_yield_add(stage1_yield_t *y, uint32 p, uint32 num_roots)
{
	int32 b = (int32)(YIELD_BINS * (log(p) - y->log_p_min) /
				(y->log_p_max - y->log_p_min));

	b = MAX(0, MIN(YIELD_BINS - 1, b));
	y->count[b] += num_roots;
}

/*------------------------------------------------------------------------*/
void
stage1_yield_finish(stage1_yield_t *y, poly_coeff_t *c,
			uint64 sieve_size, double *entries, 
			double *collisions)
{
	/* each bin stands for p at the middle of the bin; then
	   sum over all pairs of bins, including pairs of roots 
	   within the same bin */

	uint32 i, j;
	double n[YIELD_BINS];
	double p[YIELD_BINS];
	double S = (double)sieve_size;
	double k = c->coeff_max / c->m0;
	double step = (y->log_p_max - y->log_p_min) / YIELD_BINS;
	double e = 0;
	double sum = 0;

	for (i = 0; i < YIELD_BINS; i++) {
		p[i] = exp(y->log_p_min + (i + 0.5) * step);
		n[i] = y->count[i] * S / (p[i] * p[i]);
		e += n[i];
	}

	for (i = 0; i < YIELD_BINS; i++) {
		if (n[i] == 0)
			continue;

		for (j = i; j < YIELD_BINS; j++) {
			double pp = p[i] * p[j];
			double pairs = n[i] * n[j];

			if (j == i)
				pairs *= 0.5;

			sum += pairs / S * MIN(1.0, 2 * k * pp * pp / S);
		}
	}

	*entries = e;
	*collisions = sum;
}

/*------------------------------------------------------------------------*/
static void
poly_search_init(poly_search_t *poly, poly_stage1_t *data)
{
	mpz_init_set(poly->N, data->gmp_N);

	mpz_init_set(poly->gmp_high_coeff_begin, 
			data->gmp_high_coeff_begin);
	mpz_init_set(poly->gmp_high_coeff_end, 
			data->gmp_high_coeff_end);
	mpz_init(poly->tmp1);

	poly->degree = data->degree;
	poly->norm_max = data->norm_max;
	poly->callback = data->callback;
	poly->callback_data = data->callback_data;
}

static void
poly_search_free(poly_search_t *poly)
{
	mpz_clear(poly->N);
	mpz_clear(poly->gmp_high_coeff_begin);
	mpz_clear(poly->gmp_high_coeff_end);
	mpz_clear(poly->tmp1);
}

/*------------------------------------------------------------------------*/
poly_coeff_t *
poly_coeff_init(void)
{
	poly_coeff_t *c = (poly_coeff_t *)xmalloc(sizeof(poly_coeff_t));

	mpz_init(c->high_coeff);
	mpz_init(c->trans_N);
	mpz_init(c->trans_m0);
	mpz_init(c->m);
	mpz_init(c->p);
	mpz_init(c->tmp1);
	mpz_init(c->tmp2);
	mpz_init(c->tmp3);
	return c;
}

void
poly_coeff_free(poly_coeff_t *c)
{
	mpz_clear(c->high_coeff);
	mpz_clear(c->trans_N);
	mpz_clear(c->trans_m0);
	mpz_clear(c->m);
	mpz_clear(c->p);
	mpz_clear(c->tmp1);
	mpz_clear(c->tmp2);
	mpz_clear(c->tmp3);
	free(c);
}

void
poly_coeff_copy(poly_coeff_t *dest, poly_coeff_t *src)
{
	dest->degree = src->degree;
	dest->coeff_max = src->coeff_max;
	dest->m0 = src->m0;
	dest->p_size_max = src->p_size_max;

	mpz_set(dest->high_coeff, src->high_coeff);
	mpz_set(dest->trans_N, src->trans_N);
	mpz_set(dest->trans_m0, src->trans_m0);
}

/*------------------------------------------------------------------------*/
typedef struct {
	uint32 p, r;
	uint8 log_val;
} sieve_prime_t;

#define SIEVE_ARRAY_SIZE 8192

typedef struct {
	uint8 *sieve_array;
	sieve_prime_t *primes;
	uint32 num_primes;
	uint32 num_primes_alloc;
	uint32 curr_offset;
	uint32 high_coeff_multiplier; /* divides all a_d */
	uint32 high_coeff_power_limit;
} sieve_t;

static void
sieve_ad_block(sieve_t *sieve, poly_search_t *poly)
{
	uint32 i;
	uint32 log_target;
	double target;

	target = mpz_get_d(poly->gmp_high_coeff_begin) /
				sieve->high_coeff_multiplier;
	target = MIN(target, HIGH_COEFF_SIEVE_LIMIT);

	log_target = floor(log(target) / M_LN2 + 0.5);
	memset(sieve->sieve_array, (int)(log_target - 4),
			SIEVE_ARRAY_SIZE);

	for (i = 0; i < sieve->num_primes; i++) {
		uint32 p = sieve->primes[i].p;
		uint32 r = sieve->primes[i].r;
		uint8 log_val = sieve->primes[i].log_val;

		while (r < SIEVE_ARRAY_SIZE) {
			sieve->sieve_array[r] -= log_val;
			r += p;
		}
		sieve->primes[i].r = r - SIEVE_ARRAY_SIZE;
	}
}

/*------------------------------------------------------------------------*/
static int
find_next_ad(sieve_t *sieve, poly_search_t *poly, mpz_t next_coeff)
{
	uint32 i, j, p, k;
	double td_test;
	uint8 *sieve_array = sieve->sieve_array;

	while (1) {

		for (i = sieve->curr_offset; i < SIEVE_ARRAY_SIZE; i++) {

			if (!(sieve_array[i] & 0x80))
				continue;

			mpz_divexact_ui(poly->tmp1, poly->gmp_high_coeff_begin,
					sieve->high_coeff_multiplier);
			mpz_add_ui(poly->tmp1, poly->tmp1, i);
			mpz_mul_ui(next_coeff, poly->tmp1,
					sieve->high_coeff_multiplier);

			if (mpz_cmp(next_coeff, poly->gmp_high_coeff_end) > 0)
				break;

			/* trial divide the a_d and skip it if it
			   does not have enough small factors */

			td_test = ceil(mpz_get_d(poly->tmp1) /
						HIGH_COEFF_SIEVE_LIMIT);

			for (j = p = 0; j < PRECOMPUTED_NUM_PRIMES; j++) {
				p += prime_delta[j];

				if (p > HIGH_COEFF_PRIME_LIMIT)
					break;

				for (k = 0; k < sieve->high_coeff_power_limit; k++) {
					if (mpz_divisible_ui_p(poly->tmp1, p))
						mpz_divexact_ui(poly->tmp1, 
							poly->tmp1, p);
					else
						break;
				}
			}
			if (mpz_get_d(poly->tmp1) > td_test)
				continue;

			/* a_d is okay, search it */

			sieve->curr_offset = i + 1;
			return 0;
		}

		/* update lower bound for next sieve block */

		mpz_set_ui(poly->tmp1, SIEVE_ARRAY_SIZE);
		mpz_mul_ui(poly->tmp1, poly->tmp1, sieve->high_coeff_multiplier);
		mpz_add(poly->gmp_high_coeff_begin,
				poly->gmp_high_coeff_begin, poly->tmp1);

		if (mpz_cmp(poly->gmp_high_coeff_begin,
					poly->gmp_high_coeff_end) > 0)
			break;

		sieve->curr_offset = 0;
		sieve_ad_block(sieve, poly);
	}

	return 1;
}

/*------------------------------------------------------------------------*/
static void
init_ad_sieve(sieve_t *sieve, poly_search_t *poly)
{
	uint32 i, j, p;
	uint32 digits = mpz_sizeinbase(poly->N, 10);

	if (poly->degree == 4) {
		sieve->high_coeff_multiplier = 420;
		sieve->high_coeff_power_limit = 4;
	}
	else if (digits > 200) {
		sieve->high_coeff_multiplier = 120120;
		sieve->high_coeff_power_limit = 4;
	}
	else if (digits > 120) {
		sieve->high_coeff_multiplier = 60;
		sieve->high_coeff_power_limit = 2;
	}
	else {
		sieve->high_coeff_multiplier = 12;
		sieve->high_coeff_power_limit = 2;
	}

	sieve->num_primes = 0;
	sieve->num_primes_alloc = 100;
	sieve->primes = (sieve_prime_t *)xmalloc(sizeof(sieve_prime_t) *
						sieve->num_primes_alloc);
	sieve->sieve_array = (uint8 *)xmalloc(sizeof(uint8) *
						SIEVE_ARRAY_SIZE);

	mpz_divexact_ui(poly->tmp1, poly->gmp_high_coeff_begin,
			(mp_limb_t)sieve->high_coeff_multiplier);
	for (i = p = 0; i < PRECOMPUTED_NUM_PRIMES; i++) {
		uint32 power;
		uint8 log_val;

		p += prime_delta[i];
		if (p > HIGH_COEFF_PRIME_LIMIT)
			break;

		log_val = floor(log(p) / M_LN2 + 0.5);
		power = p;
		for (j = 0; j < sieve->high_coeff_power_limit; j++) {
			uint32 r = mpz_cdiv_ui(poly->tmp1, (mp_limb_t)power);

			if (sieve->num_primes >= sieve->num_primes_alloc) {
				sieve->num_primes_alloc *= 2;
				sieve->primes = (sieve_prime_t *)xrealloc(
					sieve->primes,
					sieve->num_primes_alloc *
						sizeof(sieve_prime_t));
			}

			sieve->primes[sieve->num_primes].p = power;
			sieve->primes[sieve->num_primes].r = r;
			sieve->primes[sieve->num_primes].log_val = log_val;
			sieve->num_primes++;

			if ((uint32)(-1) / power < p)
				break;

			power *= p;
		}
	}

	sieve->curr_offset = 0;
	sieve_ad_block(sieve, poly);
}

/*------------------------------------------------------------------------*/
static void
free_ad_sieve(sieve_t *sieve)
{
	free(sieve->primes);
	free(sieve->sieve_array);
}

/*------------------------------------------------------------------------*/
static void
stage1_sieve_data_init(stage1_sieve_data_t *d, 
		msieve_obj *obj, poly_search_t *poly,
		uint32 num_threads, uint32 deadline)
{
	uint32 i;
	thread_control_t thread_control;

	d->obj = obj;
	d->poly = poly;

	d->deadline = deadline;
	d->elapsed_total = 0;
	d->deadline_hit = 0;
	mutex_init(&d->elapsed_mutex);

	/* stage 1 can optionally be restricted to large special-q */

	d->min_specialq = 0;
	if (obj->nfs_args != NULL) {
		const char *tmp = strstr(obj->nfs_args, "min_specialq=");

		if (tmp != NULL) {
			d->min_specialq = strtod(tmp + 13, NULL);
			logprintf(obj, "minimum special-q: %.3e\n", 
					d->min_specialq);
		}
	}
	d->auto_specialq = (d->min_specialq == 0);

	/* special-q need as many roots as the degree, except 
	   for inputs that are small for their degree */

	{
		uint32 digits = mpz_sizeinbase(poly->N, 10);
		uint32 degree = poly->degree;

		d->q_min_roots = degree;
		if ((degree == 4 && digits < 100) ||
		    (degree == 5 && digits < 110))
			d->q_min_roots = 1;
	}
	d->tune_state = TUNE_NONE;
	d->p_scale = 1;
	mutex_init(&d->tune_mutex);

	d->coeffs_per_thread = 10;
	d->job_index = 0;
	d->job_count = 1;
	if (obj->nfs_args != NULL) {
		const char *tmp = strstr(obj->nfs_args, "coeffs_per_thread=");

		if (tmp != NULL) {
			d->coeffs_per_thread = MAX(1, strtoul(tmp + 18, 
							NULL, 10));
		}

		tmp = strstr(obj->nfs_args, "job=");
		if (tmp != NULL) {
			uint32 i, n;

			if (sscanf(tmp + 4, "%u/%u", &i, &n) == 2 &&
			    n > 0 && i >= 1 && i <= n) {
				d->job_index = i - 1;
				d->job_count = n;
				logprintf(obj, "stage 1 job %u of %u\n", i, n);
			}
			else {
				logprintf(obj, "warning: ignoring job=; "
					"expected job=i/n with 1 <= i <= n\n");
			}
		}
	}

	/* we allocate a thread pool with the number of threads
	   the caller chose, where each thread deals with a single
	   leading coefficient. Hits go straight to the stage 1 
	   callback, which typically queues them for the stage 2 
	   thread pool */

	d->num_threads = num_threads = MAX(1, num_threads);

#ifdef HAVE_CUDA
	d->hw_data = gpu_sieve_data_init(obj, d->num_threads);

	thread_control.init = gpu_thread_data_init;
	thread_control.shutdown = gpu_thread_data_free;
	thread_control.data = d;
#else
	thread_control.init = cpu_thread_data_init;
	thread_control.shutdown = cpu_thread_data_free;
	thread_control.data = d;
#endif

	d->threads = (stage1_sieve_thread_data_t *)xcalloc(
					num_threads,
					sizeof(stage1_sieve_thread_data_t));
	for (i = 0; i < num_threads; i++) {
		d->threads[i].sieve_p_fb = sieve_fb_alloc();
		d->threads[i].sieve_q_fb = sieve_fb_alloc();
	}

	d->stage1_threadpool = threadpool_init(num_threads,
					MAX(10, num_threads),
					&thread_control);
}

/*------------------------------------------------------------------------*/
void stage1_sieve_data_free(stage1_sieve_data_t *d)
{
	uint32 i;

	if (!(d->obj->flags & MSIEVE_FLAG_STOP_SIEVING)) {
		/* we're allowed to try to shut down gracefully */

		threadpool_drain(d->stage1_threadpool, 1);
	}

	/* once this returns, no more hits are produced */

	threadpool_free(d->stage1_threadpool);
	mutex_free(&d->elapsed_mutex);
	mutex_free(&d->tune_mutex);

	for (i = 0; i < d->num_threads; i++) {
		sieve_fb_free(d->threads[i].sieve_p_fb);
		sieve_fb_free(d->threads[i].sieve_q_fb);
	}
	free(d->threads);

#ifdef HAVE_CUDA
	gpu_sieve_data_free(d->hw_data);
#endif
}

/*------------------------------------------------------------------------*/
static void
search_coeff_range(task_data_t *task, uint32 threadid, 
			uint32 p_max, double min_specialq,
			stage1_trial_t *trial)
{
	/* search the current coefficient with p up to p_max and
	   special-q of at least min_specialq */

	msieve_obj *obj = task->obj;
	poly_coeff_t *c = task->c;
	stage1_sieve_data_t *d = task->d;
	uint32 degree = d->poly->degree;
	uint32 p_min;
	uint64 special_q_min, special_q_max, special_q_start;
	uint32 special_q_fb_max;

	p_min = MAX(1, p_max / P_SCALE);

	special_q_max = MIN(MAX_SPECIAL_Q, 
			    c->p_size_max / p_min / p_min);
	special_q_max = MAX(special_q_max, 1);
	special_q_min = MAX(1, MIN(min_specialq, special_q_max));

	/* set up the special q factory; special-q may have 
	   arbitrary factors, but many small factors are 
	   preferred since that will allow for many more roots
	   per special q, so we choose the factors to be as 
	   small as possible */

	special_q_fb_max = MIN(200000, special_q_max);
	sieve_fb_init(d->threads[threadid].sieve_q_fb, c,
			2, special_q_fb_max,
			1, degree,
			1);

	/* because special-q can have any factors, we require that
	   the progressions we generate use p that have somewhat
	   large factors. This minimizes the chance that a given
	   special-q has factors in common with many progressions
	   in the set */

	sieve_fb_init(d->threads[threadid].sieve_p_fb, c, 
			100, 5000,
			1, degree,
		       	0);

	/* if this is one of several coordinated jobs, restrict
	   the special-q to this job's part of the range */

	if (d->job_count > 1) {
		uint64 len = (special_q_max - special_q_min + 1) / 
				d->job_count;

		if (len > 0) {
			special_q_min += d->job_index * len;
			if (d->job_index < d->job_count - 1)
				special_q_max = special_q_min + len - 1;
		}
		else if (d->job_index > 0) {
			/* too few special-q to split; the first
			   job searches them all */

			return;
		}
	}

	/* the search starts at a random special-q and works
	   upward, wrapping around to special_q_min after reaching
	   special_q_max, until either the whole range is searched
	   or the time for this coefficient runs out. For large
	   problems the time runs out long before the range does,
	   so that independent runs on the same leading coefficient
	   (with different random seeds) will rarely overlap */

	special_q_start = special_q_min;
	if (special_q_max > special_q_min) {
		uint64 r = (uint64)get_rand(&obj->seed1, &obj->seed2) << 32 |
				get_rand(&obj->seed1, &obj->seed2);

		special_q_start += r % (special_q_max - special_q_min + 1);
	}

	gmp_printf("coeff %Zd specialq %" PRIu64 " - %" PRIu64 
			" start %" PRIu64 " p %u - %u%s\n",
			c->high_coeff,
			special_q_min, special_q_max, special_q_start,
			p_min, p_max, trial ? " (trial)" : "");

#ifdef HAVE_CUDA
	stage1_specialq_gpu(task, threadid,
			special_q_min, special_q_max, special_q_start,
			p_min, p_max, trial);
#else
	stage1_specialq_cpu(task, threadid,
			special_q_min, special_q_max, special_q_start,
			p_min, p_max, trial);
#endif
}

/*------------------------------------------------------------------------*/
/* parameters for choosing the size of special-q automatically */

#define AUTO_MAX_STEPS 12     /* candidates, each p_max / sqrt(2) */
#define AUTO_TRIAL_TIME 1.0   /* seconds of search per candidate */
#define AUTO_STOP_FRAC 0.7    /* stop below this fraction of the best */
#define AUTO_KEEP_FRAC 0.9    /* choose among those above this */

static double
choose_p_scale(task_data_t *task, uint32 threadid, uint32 p_max0)
{
	/* Making p smaller lets special-q be larger, so that the 
	   collision search works on more but smaller arrays. Each
	   array is cheaper and has fewer entries, and the
	   acceptance window of handle_collision shrinks with p; the
	   best balance depends on the input and on the hardware.
	   So try a sequence of smaller p_max on the current 
	   coefficient, predict the number of hits per special-q 
	   root with the yield model (stage1_yield_finish) and 
	   measure the time per special-q root with a short trial
	   search, until the predicted rate of hits has clearly 
	   passed its peak. 

	   The rate is flat near its peak, while the share of hits
	   whose third coefficient is well under the bound is
	   about the same for every candidate that uses a 
	   window-sized sieve, so choose the smallest p among the
	   candidates whose rate is within AUTO_KEEP_FRAC of the 
	   best. Hits found by the trials are kept as usual */

	msieve_obj *obj = task->obj;
	poly_coeff_t *c = task->c;
	stage1_sieve_data_t *d = task->d;
	double rate[AUTO_MAX_STEPS];
	double best = 0;
	uint32 i, num_steps;

	for (i = 0; i < AUTO_MAX_STEPS; i++) {
		stage1_trial_t trial;
		double f = pow(0.5, 0.5 * i);
		uint32 p_max = MAX(1, p_max0 * f);
		double min_specialq = 1;

		if (p_max / P_SCALE < 100)
			break;

		if (i > 0)
			min_specialq = c->p_size_max / ((double)p_max * p_max);

		memset(&trial, 0, sizeof(trial));
		trial.time_limit = AUTO_TRIAL_TIME;
		search_coeff_range(task, threadid, p_max, 
				min_specialq, &trial);

		if ((obj->flags & MSIEVE_FLAG_STOP_SIEVING) ||
		    d->deadline_hit)
			break;

		if (trial.num_qroots == 0 || trial.elapsed <= 0)
			break;

		rate[i] = trial.collisions * trial.num_qroots / 
				trial.elapsed;

		logprintf(obj, "p scale %.3f: p %u - %u, %.0f entries, "
				"%.2e hits per special-q root, %.1f us per "
				"root, %.1f hits/s expected\n",
				f, (uint32)MAX(1, p_max / P_SCALE), p_max,
				trial.entries, trial.collisions,
				1e6 * trial.elapsed / trial.num_qroots,
				rate[i]);

		if (rate[i] > best) {
			best = rate[i];
		}
		else if (rate[i] < AUTO_STOP_FRAC * best) {
			i++;
			break;
		}
	}
	num_steps = i;

	if (best == 0) {
		logprintf(obj, "collision search arrays are too small "
				"to tune; using the default special-q\n");
		return 1.0;
	}

	for (i = num_steps; i > 0; i--) {
		if (rate[i - 1] >= AUTO_KEEP_FRAC * best)
			break;
	}

	logprintf(obj, "chose p scale %.3f\n", pow(0.5, 0.5 * (i - 1)));
	return pow(0.5, 0.5 * (i - 1));
}

/*------------------------------------------------------------------------*/
static uint32
default_p_max(poly_coeff_t *c)
{
	uint32 p_max;

	/* Kleinjung shows that the third-to-largest algebraic
	   polynomial coefficient is of size approximately

	             (correction to m0) * m0
		    --------------------------
		    (leading rational coeff)^2
	
	   We have a bound 'coeff_max' on what this number is 
	   supposed to be, and we know m0 and an upper bound on 
	   the size of the leading rational coefficient P. Let 
	   P = p1*p2*q, where p1 and p2 are drawn from a fixed
	   set of candidates, and q (the 'special-q') is arbitrary
	   except that gcd(q,p1,p2)=1. Then the correction to
	   m0 is < q0 + 0.5 * q^2 * max(p1,p2)^2 so that

	   coeff_max   0.5 * q^2 * max(p1,p2)^2
	   --------- < ------------------------ 
	      m0         (q * min(p1,p2)^2)^2

	   if p_max = P_SCALE * p_min then

	             0.5 * m0 * P_SCALE^4
	   p_max^2 < --------------------
	                  coeff_max
	*/

	p_max = MIN(MAX_P, sqrt(c->p_size_max));
	p_max = MIN(p_max, P_SCALE * P_SCALE *
			sqrt(0.5 * c->m0 / c->coeff_max));
	return p_max;
}

/*------------------------------------------------------------------------*/
static void
search_coeff_core(task_data_t * task, uint32 threadid)
{
	poly_coeff_t *c = task->c;
	stage1_sieve_data_t *d = task->d;
	uint32 p_max = default_p_max(c);

	/* if special-q must be at least min_specialq, then 
	   P = p1*p2*q staying below p_size_max means that p can 
	   be no larger than sqrt(p_size_max / min_specialq). The
	   collision search then works on more, smaller arrays.
	   Unless min_specialq is given, the size of p is chosen
	   automatically */

	if (d->min_specialq > 1) {
		p_max = MIN(p_max, sqrt(c->p_size_max / d->min_specialq));
		p_max = MAX(p_max, 1);
		search_coeff_range(task, threadid, p_max, 
				d->min_specialq, NULL);
		return;
	}

	if (!d->auto_specialq) {
		search_coeff_range(task, threadid, p_max, 1, NULL);
		return;
	}

	/* a tuner task chooses the size of p; until it finishes,
	   search at the default size, then switch to the chosen
	   size, keeping this coefficient's remaining time */

	while (1) {
		uint32 state;
		double scale;

		mutex_lock(&d->tune_mutex);
		state = d->tune_state;
		scale = d->p_scale;
		mutex_unlock(&d->tune_mutex);

		if ((task->obj->flags & MSIEVE_FLAG_STOP_SIEVING) ||
		    d->deadline_hit)
			return;

		if (state == TUNE_DONE) {
			double min_specialq = 1;
			uint32 p_max2 = p_max;

			if (scale < 1) {
				p_max2 = MAX(1, p_max * scale);
				min_specialq = c->p_size_max / 
						((double)p_max2 * p_max2);
			}
			task->stop_when_tuned = 0;
			search_coeff_range(task, threadid, p_max2, 
					min_specialq, NULL);
			return;
		}

		task->stop_when_tuned = 1;
		task->stopped_for_tuning = 0;
		search_coeff_range(task, threadid, p_max, 1, NULL);

		if (!task->stopped_for_tuning)
			return;
	}
}

/*------------------------------------------------------------------------*/
static void
tune_core(task_data_t * task, uint32 threadid)
{
	/* choose the size of p, using trial searches on the
	   coefficient of this task, and publish the choice */

	stage1_sieve_data_t *d = task->d;
	double scale = choose_p_scale(task, threadid, 
					default_p_max(task->c));

	mutex_lock(&d->tune_mutex);
	d->p_scale = scale;
	d->tune_state = TUNE_DONE;
	mutex_unlock(&d->tune_mutex);
}

/*------------------------------------------------------------------------*/
/* infrastructure for submitting new leading
   coeffs to the stage 1 thread pool */

static void
task_data_free(void *data, int threadid)
{
	task_data_t *task_data = (task_data_t *)data;

	poly_coeff_free(task_data->c);
	free(task_data);
}

static void
task_data_run(void *data, int threadid)
{
	task_data_t *task = (task_data_t *)data;

	/* coefficients still queued when the deadline
	   passes, or after an interrupt, are skipped */

	if (task->d->deadline_hit ||
	    (task->obj->flags & MSIEVE_FLAG_STOP_SIEVING))
		return;

	if (task->is_tuner)
		tune_core(task, threadid);
	else
		search_coeff_core(task, threadid);
}

static void search_coeff_async(stage1_sieve_data_t * d,
			poly_coeff_t *c, double coeff_deadline,
			uint32 is_tuner)
{
	/* submit a leading coefficient asynchronously to the
	   thread pool, either to search it or to tune the size
	   of special-q with it; we copy the coefficient so the 
	   input one can be overwritten by calling code */

	task_control_t task_control;
	task_data_t *task_data = (task_data_t *)xmalloc(sizeof(task_data_t));
	poly_coeff_t *c2 = poly_coeff_init();

	poly_coeff_copy(c2, c);

	task_data->obj = d->obj;
	task_data->c = c2;
	task_data->d = d;
	task_data->coeff_deadline = coeff_deadline;
	task_data->coeff_used = 0;
	task_data->stop_when_tuned = 0;
	task_data->stopped_for_tuning = 0;
	task_data->is_tuner = is_tuner;

	task_control.init = NULL;
	task_control.run = task_data_run;
	task_control.shutdown = task_data_free;
	task_control.data = task_data;

	threadpool_add_task(d->stage1_threadpool, &task_control, 1);
}

/*------------------------------------------------------------------------*/
static void
search_coeffs(stage1_sieve_data_t *d)
{
	double deadline_per_coeff;
	sieve_t ad_sieve;
	poly_search_t *poly = d->poly;
	poly_coeff_t *c = poly_coeff_init();

	/* give each leading coefficient a share of the overall
	   deadline, so that each thread searches about 
	   coeffs_per_thread coefficients before the deadline 
	   passes. Without this, large problems would spend the 
	   entire search on the first few coefficients */

	deadline_per_coeff = 0;
	if (d->deadline > 0) {
		deadline_per_coeff = d->deadline / 
				(d->num_threads * d->coeffs_per_thread);
		logprintf(d->obj, "time limit per coefficient: "
				"%.2f CPU-hours\n", 
				deadline_per_coeff / 3600);
	}

	/* set up lower limit on a_d */

	init_ad_sieve(&ad_sieve, poly);

	mpz_sub_ui(poly->tmp1, poly->gmp_high_coeff_begin, 1);
	mpz_fdiv_q_ui(poly->tmp1, poly->tmp1, 
			ad_sieve.high_coeff_multiplier);
	mpz_add_ui(poly->tmp1, poly->tmp1, 1);
	mpz_mul_ui(poly->gmp_high_coeff_begin, poly->tmp1, 
			ad_sieve.high_coeff_multiplier);

	while (1) {
		/* we only use a_d which are composed of
		   many small prime factors, in order to
		   have lots of projective roots going
		   into stage 2 */

		if (find_next_ad(&ad_sieve, poly, c->high_coeff))
			break;

		/* recalculate internal parameters used
		   for search */

		stage1_bounds_update(poly, c);

		/* execute search. The overall deadline is enforced 
		   by the worker threads, which stop as soon as their 
		   shared CPU time passes it */

		/* if special-q are sized automatically, the first
		   task is a tuner using the first coefficient; it
		   starts before any search, since the thread pool 
		   runs tasks in order */

		if (d->auto_specialq && d->tune_state == TUNE_NONE) {
			d->tune_state = TUNE_RUNNING;
			search_coeff_async(d, c, deadline_per_coeff, 1);
		}

		search_coeff_async(d, c, deadline_per_coeff, 0);

		if (d->obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;

		if (d->deadline_hit)
			break;
	}

	free_ad_sieve(&ad_sieve);
	poly_coeff_free(c);
}

/*------------------------------------------------------------------------*/
void
poly_stage1_init(poly_stage1_t *data,
		 stage1_callback_t callback, void *callback_data)
{
	memset(data, 0, sizeof(poly_stage1_t));
	mpz_init_set_ui(data->gmp_N, (mp_limb_t)0);
	mpz_init_set_ui(data->gmp_high_coeff_begin, (mp_limb_t)0);
	mpz_init_set_ui(data->gmp_high_coeff_end, (mp_limb_t)0);
	data->callback = callback;
	data->callback_data = callback_data;
}

/*------------------------------------------------------------------------*/
void
poly_stage1_free(poly_stage1_t *data)
{
	mpz_clear(data->gmp_N);
	mpz_clear(data->gmp_high_coeff_begin);
	mpz_clear(data->gmp_high_coeff_end);
}

/*------------------------------------------------------------------------*/
void
poly_stage1_run(msieve_obj *obj, poly_stage1_t *data)
{
	/* pass external configuration in and run the search */

	poly_search_t poly;
	stage1_sieve_data_t sieve_data;

	poly_search_init(&poly, data);
	stage1_sieve_data_init(&sieve_data, obj, &poly, 
				data->num_threads, data->deadline);

	search_coeffs(&sieve_data);

	stage1_sieve_data_free(&sieve_data);
	poly_search_free(&poly);
}
