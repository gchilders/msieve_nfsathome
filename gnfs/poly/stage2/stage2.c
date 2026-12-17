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

/*----------------------------------------------------------------------*/
void
assess_init(assess_t *a)
{
	integrate_init(&a->integ_aux, SIZE_EPS,
			double_exponential);
	integrate_init(&a->murphy_aux, MURPHY_EPS,
			gauss_patterson);
	dickman_init(&a->dickman_aux);
}

/*----------------------------------------------------------------------*/
void
assess_free(assess_t *a)
{
	integrate_free(&a->integ_aux);
	integrate_free(&a->murphy_aux);
	dickman_free(&a->dickman_aux);
}

/*-------------------------------------------------------------------------*/
static uint32
check_poly(curr_poly_t *c, mpz_t *coeffs, mpz_t lin0, 
		mpz_t gmp_N, uint32 degree) {

	uint32 i;

	mpz_set(c->gmp_help1, coeffs[degree]);
	mpz_set(c->gmp_help2, c->gmp_p);
	for (i = degree; i; i--) {
		mpz_mul(c->gmp_help1, c->gmp_help1, lin0);
		mpz_neg(c->gmp_help1, c->gmp_help1);
		mpz_addmul(c->gmp_help1, coeffs[i-1], c->gmp_help2);
		mpz_mul(c->gmp_help2, c->gmp_help2, c->gmp_p);
	}
	mpz_tdiv_r(c->gmp_help1, c->gmp_help1, gmp_N);
	if (mpz_cmp_ui(c->gmp_help1, (mp_limb_t)0) != 0) {
		printf("error: corrupt polynomial expand\n");
		return 0;
	}
	return 1;
}

/*-------------------------------------------------------------------------*/
#define MAX_CORRECT_STEPS 10

static int
pol_expand(curr_poly_t *c, mpz_t gmp_N, mpz_t high_coeff,
		mpz_t gmp_p, mpz_t gmp_d, 
		double coeff_bound, uint32 degree)
{
	uint32 i, j;
	mpz_t *dpow = c->gmp_dpow;

	if (mpz_cmp_ui(c->gmp_p, (mp_limb_t)1) == 0)
		mpz_set_ui(c->gmp_help1, (mp_limb_t)1);
	else {
		if (!mpz_invert(c->gmp_help1, gmp_d, gmp_p))
			return 0;
	}

	mpz_set(c->gmp_b[1], c->gmp_help1);
	for (i = 2; i < degree; i++)
		mpz_mul(c->gmp_b[i], c->gmp_b[i-1], c->gmp_help1);

	mpz_set(dpow[1], gmp_d);
	for (i = 2; i <= degree; i++)
		mpz_mul(dpow[i], dpow[i-1], gmp_d);

	mpz_set(c->gmp_a[degree], high_coeff);
	mpz_set(c->gmp_help2, gmp_N);

	for (i = degree - 1; (int32)i >= 0; i--) {

		mpz_mul(c->gmp_help3, c->gmp_a[i+1], dpow[i+1]);
		mpz_sub(c->gmp_help3, c->gmp_help2, c->gmp_help3);
		mpz_tdiv_q(c->gmp_help2, c->gmp_help3, gmp_p);

		if (i > 0) {
			mpz_tdiv_q(c->gmp_a[i], c->gmp_help2, dpow[i]);
			mpz_mul(c->gmp_help3, c->gmp_help2, c->gmp_b[i]);
			mpz_sub(c->gmp_help3, c->gmp_help3, c->gmp_a[i]);
			mpz_tdiv_r(c->gmp_help4, c->gmp_help3, gmp_p);

			if (mpz_sgn(c->gmp_help4) < 0)
				mpz_add(c->gmp_help4, c->gmp_help4, gmp_p);

			mpz_add(c->gmp_a[i], c->gmp_a[i], c->gmp_help4);
		}
	}
	mpz_set(c->gmp_a[0], c->gmp_help2);

	mpz_tdiv_q_2exp(c->gmp_help1, gmp_d, (mp_limb_t)1);
	for (i = 0; i < degree; i++) {
		for (j = 0; j < MAX_CORRECT_STEPS &&
			    mpz_cmpabs(c->gmp_a[i], c->gmp_help1) > 0; j++) {

			if (mpz_sgn(c->gmp_a[i]) < 0) {
				mpz_add(c->gmp_a[i], c->gmp_a[i], gmp_d);
				mpz_sub(c->gmp_a[i+1], c->gmp_a[i+1], gmp_p);
			}
			else {
				mpz_sub(c->gmp_a[i], c->gmp_a[i], gmp_d);
				mpz_add(c->gmp_a[i+1], c->gmp_a[i+1], gmp_p);
			}
		}

		if (j == MAX_CORRECT_STEPS)
			return 0;
	}

#if 1
	gmp_printf("%+Zd\n", c->gmp_lina[0]);
	gmp_printf("%+Zd\n", c->gmp_lina[1]);
	for (i = 0; i <= degree; i++)
		gmp_printf("%+Zd\n", c->gmp_a[i]);

	printf("coeff ratio = %.5lf\n",
		fabs(mpz_get_d(c->gmp_a[degree-2])) / coeff_bound);
#endif

	if (check_poly(c, c->gmp_a, 
			c->gmp_lina[0], gmp_N, degree) != 1) {
		return 0;
	}

	if (mpz_cmpabs_d(c->gmp_a[degree - 2], coeff_bound) > 0) {
		return 1;
	}
	return 2;
}

/*-------------------------------------------------------------------------*/
static void
curr_poly_init(curr_poly_t *c, uint32 deg)
{
	int i, j;

	mpz_init(c->gmp_p);
	mpz_init(c->gmp_d);
	for (i = 0; i < 2; i++) {
		mpz_init(c->gmp_lina[i]);
		mpz_init(c->gmp_linb[i]);
	}
	for (i = 0; i < MAX_POLY_DEGREE + 1; i++) {
		mpz_init(c->gmp_a[i]);
		mpz_init(c->gmp_b[i]);
		mpz_init(c->gmp_dpow[i]);
	}
	for (i = 0; i < MAX_SIZEOPT_OUT; i++) {
		for (j = 0; j < MAX_POLY_DEGREE + 1; j++)
			mpz_init(c->out[i].poly[j]);
		mpz_init(c->out[i].lin[0]);
		mpz_init(c->out[i].lin[1]);
	}
	c->num_out = 0;
	mpz_init(c->gmp_help1);
	mpz_init(c->gmp_help2);
	mpz_init(c->gmp_help3);
	mpz_init(c->gmp_help4);

	cvp_search_init(&c->cvp, deg);
	optimize_joint_init(&c->joint);
}

/*-------------------------------------------------------------------------*/
static void
curr_poly_free(curr_poly_t *c)
{
	int i, j;

	mpz_clear(c->gmp_p);
	mpz_clear(c->gmp_d);
	for (i = 0; i < 2; i++) {
		mpz_clear(c->gmp_lina[i]);
		mpz_clear(c->gmp_linb[i]);
	}
	for (i = 0; i < MAX_POLY_DEGREE + 1; i++) {
		mpz_clear(c->gmp_a[i]);
		mpz_clear(c->gmp_b[i]);
		mpz_clear(c->gmp_dpow[i]);
	}
	for (i = 0; i < MAX_SIZEOPT_OUT; i++) {
		for (j = 0; j < MAX_POLY_DEGREE + 1; j++)
			mpz_clear(c->out[i].poly[j]);
		mpz_clear(c->out[i].lin[0]);
		mpz_clear(c->out[i].lin[1]);
	}
	mpz_clear(c->gmp_help1);
	mpz_clear(c->gmp_help2);
	mpz_clear(c->gmp_help3);
	mpz_clear(c->gmp_help4);

	cvp_search_free(&c->cvp);
	optimize_joint_free(&c->joint);
}

/*-------------------------------------------------------------------------*/
void
poly_sizeopt_init(poly_sizeopt_t *data, 
		 uint32 degree,
		 sizeopt_callback_t callback,
		 void *callback_data)
{
	memset(data, 0, sizeof(poly_sizeopt_t));
	mpz_init(data->gmp_N);

	data->degree = degree;
	data->callback = callback;
	data->callback_data = callback_data;
}

/*-------------------------------------------------------------------------*/
void
poly_sizeopt_free(poly_sizeopt_t *data)
{
	mpz_clear(data->gmp_N);
}

/*-------------------------------------------------------------------------*/
static uint32
sizeopt_run(poly_sizeopt_t *data, curr_poly_t *c, 
		mpz_t ad, mpz_t p, mpz_t d)
{
	/* size optimization of one stage 1 hit; returns the
	   number of outputs, which are left in c->out[] */

	int status;

	mpz_set(c->gmp_d, d);
	mpz_set(c->gmp_p, p);
	mpz_neg(c->gmp_lina[0], c->gmp_d);
	mpz_set(c->gmp_lina[1], c->gmp_p);

	status = pol_expand(c, data->gmp_N, ad, p, d, 
			data->max_stage1_norm, data->degree);
	if (status != 2) {
		if (status == 0)
			fprintf(stderr, "expand failed\n");
		return 0;
	}

	return optimize_initial(c, data->degree);
}

/*-------------------------------------------------------------------------*/
void
poly_rootopt_init(poly_rootopt_t *data, 
		 msieve_obj *obj,
		 rootopt_callback_t callback,
		 void *callback_data)
{
	memset(data, 0, sizeof(poly_rootopt_t));

	mpz_init(data->gmp_N);
	data->obj = obj;
	data->murphy_p_bound = PRIME_BOUND;
	data->callback = callback;
	data->callback_data = callback_data;
}

/*-------------------------------------------------------------------------*/
void
poly_rootopt_free(poly_rootopt_t *data)
{
	mpz_clear(data->gmp_N);
}

/*-------------------------------------------------------------------------*/
static void
rootopt_run(poly_rootopt_t *data, stage2_curr_data_t *s,
		mpz_t * alg_coeffs, mpz_t * rat_coeffs, 
		double sizeopt_norm, double projective_alpha,
		double eff_norm)
{
	/* alg_coeffs and rat_coeffs may be an output of size 
	   optimization in s->curr_poly->out[], which the root sieve
	   does not modify. A zero sizeopt_norm means the norms are 
	   not known */

	uint32 i;
	curr_poly_t *c = s->curr_poly;
	dd_precision_t precision = 0;
	uint32 precision_changed = 0;

	if (!dd_precision_is_ieee()) {
		precision_changed = 1;
		precision = dd_set_precision_ieee();
	}

	mpz_set(c->gmp_lina[0], rat_coeffs[0]);
	mpz_set(c->gmp_lina[1], rat_coeffs[1]);
	mpz_neg(c->gmp_d, rat_coeffs[0]);
	mpz_set(c->gmp_p, rat_coeffs[1]);

	for (i = 0; i <= data->degree; i++)
		mpz_set(c->gmp_a[i], alg_coeffs[i]);

	if (sizeopt_norm == 0) {

		/* size optimization possibly did not run
		   previously; check poly and get the norm */

		if (check_poly(c, c->gmp_a, c->gmp_lina[0], 
				data->gmp_N, data->degree) != 1) {
			goto finished;
		}

		optimize_skew(c, data->degree, &sizeopt_norm, 
				&eff_norm, &projective_alpha);
	}

	if (eff_norm <= data->max_sizeopt_norm) {
#ifdef ROOT_LATTICE_DEBUG
		if (data->lattice_callback != NULL)
			lattice_corpus_run(data, &s->root_sieve, c,
					sizeopt_norm, projective_alpha);
		else
#endif
			root_sieve_run(data, s, sizeopt_norm, 
					projective_alpha);
	}

finished:
	if (precision_changed)
		dd_clear_precision(precision);
}

/*-------------------------------------------------------------------------*/
/* queue length of the stage 2 thread pool; producers block
   when this many items are waiting */

#define STAGE2_QUEUE_SIZE 1000

void
poly_stage2_init(poly_stage2_t *s, uint32 num_threads,
		poly_sizeopt_t *sizeopt, poly_rootopt_t *rootopt)
{
	uint32 i;
	stage2_thread_t *t;
	thread_control_t thread_control;

	memset(s, 0, sizeof(poly_stage2_t));
	s->sizeopt = sizeopt;
	s->rootopt = rootopt;

	/* one private copy of the optimization state per thread;
	   only the parts that will be used are set up. Both stages
	   need the size optimization state in curr_poly_t, since
	   root optimization finds the skew of its input there */

	s->num_threads = num_threads = MAX(num_threads, 1);
	t = (stage2_thread_t *)xcalloc(num_threads, 
					sizeof(stage2_thread_t));
	for (i = 0; i < num_threads; i++) {
		curr_poly_init(&t[i].poly, sizeopt != NULL ? 
				sizeopt->degree : rootopt->degree);

		if (rootopt != NULL) {
			t[i].rootopt.curr_poly = &t[i].poly;
			root_sieve_init(&t[i].rootopt.root_sieve);
			assess_init(&t[i].rootopt.assess);
		}
	}
	s->threads = t;

	thread_control.init = NULL;
	thread_control.shutdown = NULL;
	thread_control.data = NULL;
	s->pool = threadpool_init(num_threads, STAGE2_QUEUE_SIZE,
				&thread_control);
}

/*-------------------------------------------------------------------------*/
void
poly_stage2_free(poly_stage2_t *s)
{
	uint32 i;
	stage2_thread_t *t = (stage2_thread_t *)s->threads;

	/* stop the workers before tearing down their state */

	threadpool_free(s->pool);

	for (i = 0; i < s->num_threads; i++) {
		curr_poly_free(&t[i].poly);

		if (s->rootopt != NULL) {
			root_sieve_free(&t[i].rootopt.root_sieve);
			assess_free(&t[i].rootopt.assess);
		}
	}
	free(t);
}

/*-------------------------------------------------------------------------*/
void
poly_stage2_drain(poly_stage2_t *s)
{
	threadpool_drain(s->pool, 1);
}

/*-------------------------------------------------------------------------*/
/* a stage 1 hit waiting for size optimization */

typedef struct {
	poly_stage2_t *s;
	mpz_t ad;
	mpz_t p;
	mpz_t d;
} sizeopt_task_t;

static void
sizeopt_task_run(void *arg, int thread_num)
{
	sizeopt_task_t *task = (sizeopt_task_t *)arg;
	poly_stage2_t *s = task->s;
	poly_sizeopt_t *sizeopt = s->sizeopt;
	stage2_thread_t *t = (stage2_thread_t *)s->threads + thread_num;
	curr_poly_t *c = &t->poly;
	uint32 i, num_out;

	num_out = sizeopt_run(sizeopt, c, task->ad, task->p, task->d);

	/* each output passing the size bound goes on to root 
	   optimization in this thread if that is configured, 
	   or else to the caller. Root optimization works in 
	   c->gmp_a and the other working fields of c, which 
	   leaves c->out[] alone */

	for (i = 0; i < num_out; i++) {
		sizeopt_out_t *o = c->out + i;

		if (o->eff_norm > sizeopt->max_sizeopt_norm)
			continue;

		if (s->rootopt != NULL) {
			rootopt_run(s->rootopt, &t->rootopt, o->poly, 
					o->lin, o->norm, o->alpha_proj,
					o->eff_norm);
		}
		else if (sizeopt->callback != NULL) {
			sizeopt->callback(sizeopt->degree, o->poly, 
					o->lin, o->norm, o->alpha_proj,
					o->eff_norm, sizeopt->callback_data);
		}
	}
}

static void
sizeopt_task_free(void *arg, int thread_num)
{
	sizeopt_task_t *task = (sizeopt_task_t *)arg;

	mpz_clear(task->ad);
	mpz_clear(task->p);
	mpz_clear(task->d);
	free(task);
}

/*-------------------------------------------------------------------------*/
void
poly_stage2_submit_sizeopt(poly_stage2_t *s, mpz_t ad, mpz_t p, mpz_t d)
{
	task_control_t task_control;
	sizeopt_task_t *task = (sizeopt_task_t *)xmalloc(
					sizeof(sizeopt_task_t));

	task->s = s;
	mpz_init_set(task->ad, ad);
	mpz_init_set(task->p, p);
	mpz_init_set(task->d, d);

	task_control.init = NULL;
	task_control.run = sizeopt_task_run;
	task_control.shutdown = sizeopt_task_free;
	task_control.data = task;

	threadpool_add_task(s->pool, &task_control, 1);
}

/*-------------------------------------------------------------------------*/
/* a polynomial waiting for root optimization */

typedef struct {
	poly_stage2_t *s;
	mpz_t alg_coeffs[MAX_POLY_DEGREE + 1];
	mpz_t rat_coeffs[2];
	double sizeopt_norm;
	double projective_alpha;
} rootopt_task_t;

static void
rootopt_task_run(void *arg, int thread_num)
{
	rootopt_task_t *task = (rootopt_task_t *)arg;
	poly_stage2_t *s = task->s;
	stage2_thread_t *t = (stage2_thread_t *)s->threads + thread_num;

	rootopt_run(s->rootopt, &t->rootopt, 
			task->alg_coeffs, task->rat_coeffs,
			task->sizeopt_norm, task->projective_alpha, 0);
}

static void
rootopt_task_free(void *arg, int thread_num)
{
	uint32 i;
	rootopt_task_t *task = (rootopt_task_t *)arg;

	for (i = 0; i <= MAX_POLY_DEGREE; i++)
		mpz_clear(task->alg_coeffs[i]);
	for (i = 0; i <= 1; i++)
		mpz_clear(task->rat_coeffs[i]);
	free(task);
}

/*-------------------------------------------------------------------------*/
void
poly_stage2_submit_rootopt(poly_stage2_t *s, mpz_t * alg_coeffs, 
		mpz_t * rat_coeffs, double sizeopt_norm, 
		double projective_alpha)
{
	uint32 i;
	task_control_t task_control;
	rootopt_task_t *task = (rootopt_task_t *)xmalloc(
					sizeof(rootopt_task_t));

	task->s = s;
	for (i = 0; i <= MAX_POLY_DEGREE; i++) {
		if (i <= s->rootopt->degree)
			mpz_init_set(task->alg_coeffs[i], alg_coeffs[i]);
		else
			mpz_init(task->alg_coeffs[i]);
	}
	for (i = 0; i <= 1; i++)
		mpz_init_set(task->rat_coeffs[i], rat_coeffs[i]);
	task->sizeopt_norm = sizeopt_norm;
	task->projective_alpha = projective_alpha;

	task_control.init = NULL;
	task_control.run = rootopt_task_run;
	task_control.shutdown = rootopt_task_free;
	task_control.data = task;

	threadpool_add_task(s->pool, &task_control, 1);
}
