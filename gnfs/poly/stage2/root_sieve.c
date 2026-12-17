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

#define MAX_SIEVE_PRIME_POWER 1000

/*-------------------------------------------------------------------------*/
static double
init_sieve_core(curr_poly_t *c, sieve_power_t *sp, uint32 deg, uint32 p)
{
	uint32 i, j;
	uint32 fi, mi, md, mp, step;
	uint32 co[MAX_POLY_DEGREE + 1];
	double contrib = 0;
	uint32 num_roots = 0;
	uint32 pk = sp->power;

	for (i = 0; i <= deg; i++)
		co[i] = mpz_fdiv_ui(c->gmp_a[i], (mp_limb_t)pk);
	md = mpz_fdiv_ui(c->gmp_d, (mp_limb_t)pk);
	mp = mpz_fdiv_ui(c->gmp_p, (mp_limb_t)pk);

	for (i = 0; i < pk; i++) {
		mi = mp_modsub_1(md, mp_modmul_1(i, mp, pk), pk);

		fi = co[deg];
		for (j = deg; j; j--)
			fi = (fi * i + co[j - 1]) % pk;

		if (mi != 0) {
			step = pk;
			while (mi % p == 0 && fi % p == 0) {
				mi /= p;
				fi /= p;
				step /= p;
			}
			if (mi % p) {
				sieve_root_t *r = sp->roots + num_roots++;
				r->resclass = i;
				r->step = step;
				r->start = mp_modmul_1(fi, 
						mp_modinv_1(mi, step), step);
			}	/* otherwise no solutions */
		}
		else if (fi == 0) {
			/* p^k | fi+j*(p*i-m) for all j */
			contrib += sp->root_contrib;
		}
	}

	sp->num_roots = num_roots;
	return contrib;
}

/*-------------------------------------------------------------------------*/
static void
init_sieve(curr_poly_t *c, root_sieve_t *rs, 
		uint32 deg, double sieve_bias)
{
	uint32 i, j;

	for (i = 0; i < rs->num_primes; i++) {
		sieve_prime_t *sp = rs->primes + i;

		for (j = 0; j < sp->num_powers; j++) {
			sieve_bias += init_sieve_core(c, sp->powers + j,
							deg, sp->prime);
		}
	}

	rs->sieve_bias = sieve_bias;
}


/*-------------------------------------------------------------------------*/
/* boilerplate code for managing heaps */

#define HEAP_SWAP(a,b) { tmp = a; a = b; b = tmp; }
#define HEAP_PARENT(i)  (((i)-1) >> 1)
#define HEAP_LEFT(i)    (2 * (i) + 1)
#define HEAP_RIGHT(i)   (2 * (i) + 2)

static void
heapify(rotation_t *h, uint32 index, uint32 size) {

	uint32 c;
	rotation_t tmp;
	for (c = HEAP_LEFT(index); c < (size-1); 
			index = c, c = HEAP_LEFT(index)) {

		if (h[c].score < h[c+1].score)
			c++;

		if (h[index].score < h[c].score) {
			HEAP_SWAP(h[index], h[c]);
		}
		else {
			return;
		}
	}
	if (c == (size-1) && h[index].score < h[c].score) {
		HEAP_SWAP(h[index], h[c]);
	}
}

static void
make_heap(rotation_t *h, uint32 size) {

	int32 i;
	for (i = HEAP_PARENT(size); i >= 0; i--)
		heapify(h, (uint32)i, size);
}

void
save_rotation(root_heap_t *heap, mpz_t x, mpz_t y,
		int64 z, float score, double log_size)
{
	rotation_t *h = heap->entries;

	if (heap->num_entries <= heap->max_entries - 1) {
		rotation_t *r = h + heap->num_entries++;
		mpz_set(r->x, x);
		mpz_set(r->y, y);
		r->z = z;
		r->score = score;
		r->log_size = log_size;
		if (heap->num_entries == heap->max_entries)
			make_heap(h, heap->max_entries);
	}
	else if (h->score > score) {
		mpz_set(h->x, x);
		mpz_set(h->y, y);
		h->z = z;
		h->score = score;
		h->log_size = log_size;
		heapify(h, 0, heap->max_entries);
	}
}

/*-------------------------------------------------------------------------*/
static int
compare_rotations(const void *x, const void *y)
{
	const rotation_t *xx = (const rotation_t *)x;
	const rotation_t *yy = (const rotation_t *)y;

	if (xx->score < yy->score)
		return -1;
	return (xx->score > yy->score);
}

static uint32
rescore_heap(root_sieve_t *rs, curr_poly_t *c, uint32 deg)
{
	/* replace the sieve's alpha of each candidate in the root
	   heap by its alpha to ROOT_RESCORE_BOUND, and sort; returns
	   how many of the best go to optimize_final. c->gmp_b is
	   scratch space here, as in optimize_final */

	uint32 i, j;
	root_heap_t *heap = &rs->root_heap;

	if (heap->num_entries <= ROOT_HEAP_SIZE)
		return heap->num_entries;

	for (i = 0; i < heap->num_entries; i++) {
		rotation_t *r = heap->entries + i;
		double alpha;

		for (j = 0; j <= deg; j++)
			mpz_set(c->gmp_b[j], c->gmp_a[j]);

		int64_2gmp(r->z, c->gmp_help1);
		mpz_addmul(c->gmp_b[3], c->gmp_p, c->gmp_help1);
		mpz_submul(c->gmp_b[2], c->gmp_d, c->gmp_help1);

		mpz_addmul(c->gmp_b[2], c->gmp_p, r->y);
		mpz_submul(c->gmp_b[1], c->gmp_d, r->y);

		mpz_addmul(c->gmp_b[1], c->gmp_p, r->x);
		mpz_submul(c->gmp_b[0], c->gmp_d, r->x);

		if (stage2_root_score(deg, c->gmp_b, ROOT_RESCORE_BOUND,
					&alpha, 0) != 0)
			alpha = 0;
		r->score = rs->data->rank_size_weight * r->log_size +
				alpha;
	}

	qsort(heap->entries, heap->num_entries, sizeof(rotation_t),
			compare_rotations);
	return ROOT_HEAP_SIZE;
}

/*-------------------------------------------------------------------------*/
typedef struct {
	double max_norm;
	double line_min;
	double line_max;
	uint64 lattice_size;
} bound_t;

#define MAX_BOUNDS 5

/* the largest bound, as a multiple of initial_norm (the radial
   size from size optimization). On the rootsize corpus, 30 and
   smaller lost on large degree 5 inputs and 1000 was no better
   than 100 at several times the cost */

#ifndef ROOT_NORM_CAP
#define ROOT_NORM_CAP 100.0
#endif

/* the degree 6 line sieve's ellipsoid region: regrown when the
   bound has risen by this factor, seeding at most this many planes */

#define LINE_ELL_GROW 1.5
#define LINE_ELL_PLANES 32

/* instrumentation for comparing with the lattice sieve prototype
   (polysize-work/latsieve): with RS_DUMP=<file> in the environment
   the heap is written to <file> after sieving, each entry with its
   log size (size_min) and its alpha to ROOT_RESCORE_BOUND, and
   optimize_final is skipped. With RS_CANDS=<file> as well, the
   sieve is skipped and the heap is filled with the rotations
   'x y' read from that file instead */

static void
dump_heap(root_sieve_t *rs, curr_poly_t *c, uint32 deg, 
		const char *name)
{
	uint32 i, j;
	root_heap_t *heap = &rs->root_heap;
	FILE *fp = fopen(name, "a");

	if (fp == NULL)
		return;

	for (i = 0; i < heap->num_entries; i++) {
		rotation_t *r = heap->entries + i;
		double alpha;

		for (j = 0; j <= deg; j++)
			mpz_set(c->gmp_b[j], c->gmp_a[j]);

		int64_2gmp(r->z, c->gmp_help1);
		mpz_addmul(c->gmp_b[3], c->gmp_p, c->gmp_help1);
		mpz_submul(c->gmp_b[2], c->gmp_d, c->gmp_help1);
		mpz_addmul(c->gmp_b[2], c->gmp_p, r->y);
		mpz_submul(c->gmp_b[1], c->gmp_d, r->y);
		mpz_addmul(c->gmp_b[1], c->gmp_p, r->x);
		mpz_submul(c->gmp_b[0], c->gmp_d, r->x);

		if (stage2_root_score(deg, c->gmp_b, ROOT_RESCORE_BOUND,
					&alpha, 0) != 0)
			alpha = 0;
		gmp_fprintf(fp, "%Zd %Zd %" PRId64 " %.6f %.6f %.6f\n", 
				r->x, r->y, r->z, r->log_size, alpha,
				r->score);
	}
	fclose(fp);
}

static void
load_candidates(root_sieve_t *rs, const char *name)
{
	FILE *fp = fopen(name, "r");
	char buf[1024];
	double n = 0;

	if (fp == NULL)
		return;

	while (fgets(buf, sizeof(buf), fp) != NULL) {
		dpoly_t apoly = rs->apoly;
		double size_score, best_skew, best_xlate;

		if (gmp_sscanf(buf, "%Zd %Zd", rs->curr_x, 
					rs->curr_y) != 2)
			continue;

		apoly.coeff[2] += rs->dbl_p * mpz_get_d(rs->curr_y);
		apoly.coeff[1] -= rs->dbl_d * mpz_get_d(rs->curr_y);
		apoly.coeff[1] += rs->dbl_p * mpz_get_d(rs->curr_x);
		apoly.coeff[0] -= rs->dbl_d * mpz_get_d(rs->curr_x);
		size_score = size_min(&apoly, &best_skew, &best_xlate);

		/* keep the file's order as the heap's */
		save_rotation(&rs->root_heap, rs->curr_x, rs->curr_y,
				0, n, log(size_score));
		n += 1;
	}
	fclose(fp);
}

static void
root_sieve_setup(poly_rootopt_t *data, stage2_curr_data_t *s)
{
	uint32 i;
	root_sieve_t *rs = &s->root_sieve;
	curr_poly_t *c = s->curr_poly;

	rs->data = data;
	rs->root_heap.num_entries = 0;
	rs->dbl_p = mpz_get_d(c->gmp_p);
	rs->dbl_d = mpz_get_d(c->gmp_d);
	rs->apoly.degree = data->degree;
	for (i = 0; i <= data->degree; i++)
		rs->apoly.coeff[i] = mpz_get_d(c->gmp_a[i]);

	rs->curr_poly = c;
	rs->proj_poly.degree = data->degree;
	for (i = 0; i <= data->degree; i++)
		mpz_set(rs->proj_poly.coeff[i], c->gmp_a[i]);
	analyze_poly_roots_projective_approx(&rs->proj_poly, 
					&rs->proj_base);
	rs->curr_z = 0;
	mpz_set_ui(rs->curr_y, 0);

	rs->xyzdata.lattice_size = 1;
	mpz_set_ui(rs->xydata.mp_lattice_size, 1);
	mpz_set_ui(rs->xdata.mp_lattice_size, 1);
}

static void
root_sieve_finish(poly_rootopt_t *data, stage2_curr_data_t *s)
{
	/* the heap to optimize_final, or to the RS_DUMP file */

	uint32 i;
	msieve_obj *obj = data->obj;
	root_sieve_t *rs = &s->root_sieve;
	curr_poly_t *c = s->curr_poly;
	uint32 num_final;
	const char *dump_name = getenv("RS_DUMP");

	if (dump_name != NULL) {
		dump_heap(rs, c, data->degree, dump_name);
		return;
	}

	num_final = rescore_heap(rs, c, data->degree);
	for (i = 0; i < num_final; i++) {
		rotation_t *r = rs->root_heap.entries + i;

		optimize_final(r->x, r->y, r->z, data, s);

		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			return;
	}
}

static void
root_sieve_lines(poly_rootopt_t *data, stage2_curr_data_t *s,
			double initial_norm, double alpha_proj)
{
	/* the line sieve, over nested bounds up to the largest;
	   bounds at or below rs->min_norm are skipped */

	uint32 i;
	msieve_obj *obj = data->obj;
	root_sieve_t *rs = &s->root_sieve;
	double alpha_bias = exp(-alpha_proj);
	uint32 num_bounds;
	bound_t bounds[MAX_BOUNDS];
	double norm_multiple = 1.01;
	double curr_norm;
	double line_min, line_max;
	double direction[3] = {0};
	double rotation[MAX_POLY_DEGREE + 1];
	double max_norm;
	double t_grow = 0;
	uint32 num_grow = 0;

	direction[data->degree - 4] = 1.0;

	/* degree 6 lines get their bounds from a union of
	   ellipsoids, grown as the bound rises */

	rs->ell.num = 0;
	rs->ell.n = 0;
	rs->ell.form_valid = 0;
	rs->ell_norm = 0;

	/* polynomial size is allowed to grow a little larger than 
	   the overall search bound on the size */
	max_norm = MIN(5.0 * data->max_sizeopt_norm * alpha_bias,
			ROOT_NORM_CAP * initial_norm);

	/* one size model, at the largest bound, sizes the 
	   line for every bound */

	size_rotation(rotation, rs->dbl_p, rs->dbl_d, direction);
	size_model_build(&rs->size_model, &rs->apoly, rotation, NULL,
			max_norm);

	num_bounds = 0;
	for (curr_norm = 0; curr_norm < max_norm;
			norm_multiple *= 1.10) {

		uint64 lattice_size = 1;
		bound_t tmp_bound;

		curr_norm = initial_norm * norm_multiple;
		if (curr_norm > max_norm)
			curr_norm = max_norm;

		tmp_bound.max_norm = curr_norm;
		size_model_line(&rs->size_model, curr_norm,
				&line_min, &line_max);

		if (line_min >= line_max) {
			if (curr_norm == max_norm)
				break;
			else
				continue;
		}
		tmp_bound.line_min = line_min;
		tmp_bound.line_max = line_max;

		switch (data->degree) {
		case 4:
			lattice_size = 
				find_lattice_size_x(rs->xydata.mp_lattice_size,
						line_max - line_min,
						XLINE_POINTS);
			break;
		case 5:
			lattice_size = 
				find_lattice_size_y(line_max - line_min);
			break;
		case 6: 
			lattice_size = 
				find_lattice_size_z(line_max - line_min);
			break;
		}

		if (num_bounds == 0 ||
		    lattice_size > bounds[num_bounds - 1].lattice_size) {

			if (num_bounds < MAX_BOUNDS)
				num_bounds++;
		}

		tmp_bound.lattice_size = lattice_size;
		bounds[num_bounds - 1] = tmp_bound;
	}

	for (i = 0; i < num_bounds; i++) {
		bound_t *curr_bound = bounds + i;

		if (curr_bound->max_norm <= rs->min_norm)
			continue;

		rs->max_norm = curr_bound->max_norm;
		switch (data->degree) {
		case 4:
			sieve_x_run_deg4(rs, curr_bound->lattice_size,
					curr_bound->line_min,
					curr_bound->line_max);
			break;
		case 5:
			sieve_xy_run_deg5(rs, curr_bound->lattice_size,
					curr_bound->line_min,
					curr_bound->line_max);
			break;
		case 6:
			/* the region is grown (new planes and line
			   floors seeded) when the bound has risen by
			   LINE_ELL_GROW since it last was, and only
			   widened in between */

			if (rs->ell.num == 0 || curr_bound->max_norm >
					LINE_ELL_GROW * rs->ell_norm) {
				double tg = get_cpu_time();

				ell_region_grow(&rs->ell, rs->curr_poly,
					initial_norm, curr_bound->max_norm *
					curr_bound->max_norm, LINE_ELL_PLANES);
				rs->ell_norm = curr_bound->max_norm;
				t_grow += get_cpu_time() - tg;
				num_grow++;
			}
			else {
				ell_region_set_bound(&rs->ell,
					curr_bound->max_norm *
					curr_bound->max_norm);
			}
			sieve_xyz_run_deg6(rs, curr_bound->lattice_size,
					curr_bound->line_min,
					curr_bound->line_max);
			break;
		}

		if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
			break;
	}

	if (data->degree == 6 && num_grow > 0) {
		logprintf(obj, "line sieve bounds: %u ellipsoids, grown %u "
			"times (%.2fs)\n", rs->ell.num, num_grow, t_grow);
	}
}

void
line_size_deg6(root_sieve_t *rs, dpoly_t *apoly, double c1, int64 c2,
		double direction[3], double *line_min, double *line_max)
{
	/* from the ellipsoid region (root_sieve_lines grows it),
	   or if it is empty the per-line size model */

	if (rs->ell.num > 0) {
		double base[3];

		base[0] = 0;
		base[1] = c1;
		base[2] = (double)c2;
		ell_region_range(&rs->ell, base, direction, line_min,
				line_max);
		return;
	}
	compute_line_size(&rs->size_model, rs->max_norm, apoly,
			rs->dbl_p, rs->dbl_d, direction, line_min, line_max);
}

/*-------------------------------------------------------------------------*/
void
root_sieve_run_core(poly_rootopt_t *data, stage2_curr_data_t *s,
			double initial_norm, double alpha_proj)
{
	root_sieve_t *rs = &s->root_sieve;
	curr_poly_t *c = s->curr_poly;
	const char *dump_name = getenv("RS_DUMP");
	const char *cand_name = getenv("RS_CANDS");

	root_sieve_setup(data, s);

	if (dump_name != NULL && cand_name != NULL) {
		load_candidates(rs, cand_name);
		dump_heap(rs, c, data->degree, dump_name);
		return;
	}

	root_sieve_lines(data, s, initial_norm, alpha_proj);
	if (!(data->obj->flags & MSIEVE_FLAG_STOP_SIEVING))
		isolated_search_run(data, rs, c, initial_norm);
	if (!(data->obj->flags & MSIEVE_FLAG_STOP_SIEVING))
		root_sieve_finish(data, s);
}

/*-------------------------------------------------------------------------*/
void
root_sieve_run(poly_rootopt_t *data, stage2_curr_data_t *s,
		double curr_norm, double alpha_proj)
{
	curr_poly_t *c = s->curr_poly;
	root_sieve_t *rs = &s->root_sieve;

	init_sieve(c, rs, data->degree, -alpha_proj);

	/* the lattice sieve (degree 5 or 6) fills the heap instead; with
	   lattice_ring > 0 the line sieve adds the rotations whose
	   size is beyond lattice_ring times the input's */

	if (data->lattice_sieve &&
			(data->degree == 5 || data->degree == 6)) {
		root_sieve_setup(data, s);
		lattice_sieve_run(data, rs, c, curr_norm);
		if (data->lattice_ring > 0 &&
				!(data->obj->flags & MSIEVE_FLAG_STOP_SIEVING)) {
			double t0 = get_cpu_time();
			uint32 n0 = rs->root_heap.num_entries;

			rs->min_norm = data->lattice_ring * curr_norm;
			root_sieve_lines(data, s, curr_norm, alpha_proj);
			rs->min_norm = 0;
			logprintf(data->obj, "line sieve beyond %gx: %.1fs, "
				"root heap %u -> %u\n", data->lattice_ring,
				get_cpu_time() - t0, n0,
				rs->root_heap.num_entries);
		}

		/* the optional degree 6 isolated rotation search
		   adds to the same heap */

		if (!(data->obj->flags & MSIEVE_FLAG_STOP_SIEVING))
			isolated_search_run(data, rs, c, curr_norm);
		if (!(data->obj->flags & MSIEVE_FLAG_STOP_SIEVING))
			root_sieve_finish(data, s);
		return;
	}

	root_sieve_run_core(data, s, curr_norm, alpha_proj);
}

/*-------------------------------------------------------------------------*/
void root_sieve_init(root_sieve_t *rs)
{
	uint32 i, j;
	uint32 p;
	uint32 num_primes;

	memset(rs, 0, sizeof(root_sieve_t));

	rs->root_heap.max_entries = ROOT_HEAP_SIZE * ROOT_HEAP_WIDEN;
	rs->root_heap.entries = (rotation_t *)xmalloc(
				rs->root_heap.max_entries * 
				sizeof(rotation_t));
	for (i = 0; i < rs->root_heap.max_entries; i++) {
		mpz_init(rs->root_heap.entries[i].x);
		mpz_init(rs->root_heap.entries[i].y);
	}

	rs->sieve_block = (uint16 *)aligned_malloc(MAX(DEFAULT_BLOCK_SIZE,
						      MAX_SIEVE_PRIME_POWER) *
						   sizeof(uint16), 64);

	for (i = p = 0; i < PRECOMPUTED_NUM_PRIMES; i++) {
		p += prime_delta[i];
		if (p > MAX_SIEVE_PRIME)
			break;

		rs->random_root_score += log((double)p) / (p - 1);
	}

	num_primes = rs->num_primes = i;
	rs->primes = (sieve_prime_t *)xmalloc(num_primes * 
						sizeof(sieve_prime_t));

	for (i = p = 0; i < num_primes; i++) {

		uint32 num_powers;
		uint32 power;
		double dlog;
		sieve_prime_t *curr_prime = rs->primes + i;

		p += prime_delta[i];
		num_powers = 1;
		power = p;
		while (power * p < MAX_SIEVE_PRIME_POWER) {
			num_powers++;
			power *= p;
		}

		dlog = log((double)p) * p / (p + 1);
		curr_prime->prime = p;
		curr_prime->num_powers = num_powers;
		curr_prime->powers = (sieve_power_t *)xmalloc(num_powers *
						sizeof(sieve_power_t));
		curr_prime->contrib_array_size = power * 
					(MAX_SIEVE_PRIME_POWER / power);
		curr_prime->contrib_array = (uint16 *)aligned_malloc(
					UNROLL * sizeof(uint16) * 
					curr_prime->contrib_array_size, 64);

		for (j = 0, power = p; j < num_powers; j++, power *= p) {

			sieve_power_t *curr_power = curr_prime->powers + j;

			curr_power->power = power;
			curr_power->root_contrib = dlog / power;
			curr_power->sieve_contrib = (uint16)(0.5 +
						LOG_SCALE_FACTOR * 
						curr_power->root_contrib);
			curr_power->roots = (sieve_root_t *)xmalloc(power *
							sizeof(sieve_root_t));
		}
	}

	sieve_xyz_alloc(&rs->xyzdata);
	sieve_xy_alloc(&rs->xydata);
	sieve_x_alloc(&rs->xdata);
	mpz_init(rs->curr_x);
	mpz_init(rs->curr_y);
	mpz_poly_init(&rs->proj_poly);
	mpz_init(rs->proj_tmp);
	coset_init(&rs->coset);
}

/*-------------------------------------------------------------------------*/
void root_sieve_free(root_sieve_t *rs)
{
	uint32 i, j;

	for (i = 0; i < rs->root_heap.max_entries; i++) {
		mpz_clear(rs->root_heap.entries[i].x);
		mpz_clear(rs->root_heap.entries[i].y);
	}

	for (i = 0; i < rs->num_primes; i++) {
		sieve_prime_t *prime = rs->primes + i;

		for (j = 0; j < prime->num_powers; j++) {
			free(prime->powers[j].roots);
		}
		aligned_free(prime->contrib_array);
	}
	pass_sieve_free(&rs->pass_sieve);
	free(rs->primes);
	size_model_free(&rs->size_model);
	free(rs->root_heap.entries);

	aligned_free(rs->sieve_block);

	sieve_xyz_free(&rs->xyzdata);
	sieve_xy_free(&rs->xydata);
	sieve_x_free(&rs->xdata);
	mpz_clear(rs->curr_x);
	mpz_clear(rs->curr_y);
	mpz_poly_free(&rs->proj_poly);
	mpz_clear(rs->proj_tmp);
	coset_free(&rs->coset);
	ell_region_free(&rs->ell);

	memset(rs, 0, sizeof(root_sieve_t));
}

/*------------------------------------------------------------------*/
uint32
group_sieve_passes(const uint32 *per, uint32 n, uint32 limit,
			uint32 max_num, uint32 *mem, uint32 *num,
			uint32 *prod)
{
	/* sort the items by period (stably, so ties keep their
	   order), then pair the largest left with the smallest */

	uint32 ord[MAX_SIEVE_PRIME];
	uint32 i, j, lo, hi, g = 0, k = 0;

	for (i = 0; i < n; i++) {
		for (j = i; j > 0 && per[ord[j - 1]] > per[i]; j--)
			ord[j] = ord[j - 1];
		ord[j] = i;
	}

	for (lo = 0, hi = n; lo < hi; g++) {
		uint32 p = per[ord[--hi]];

		num[g] = 1;
		mem[k++] = ord[hi];
		while (lo < hi && num[g] < max_num &&
				(uint64)p * per[ord[lo]] <= limit) {
			p *= per[ord[lo]];
			mem[k++] = ord[lo++];
			num[g]++;
		}
		prod[g] = p;
	}
	return g;
}
