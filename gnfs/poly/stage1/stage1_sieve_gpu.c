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
#include <cpu_intrinsics.h>
#include <stage1_core_gpu/stage1_core.h>

/*#define GPU_DEBUG*/

enum {
	GPU_BATCH_INVERT_P16_Q32 = 0,
	GPU_BATCH_INVERT_P16_Q64,
	GPU_BATCH_INVERT_P32_Q32,
	GPU_BATCH_INVERT_P32_Q64,
	GPU_TRANSFORM_P16_Q32_K32_D16,
	GPU_TRANSFORM_P16_Q32_K64_D32,
	GPU_TRANSFORM_P16_Q64_K32_D16,
	GPU_TRANSFORM_P16_Q64_K64_D32,
	GPU_TRANSFORM_P32_Q32_K64_D32,
	GPU_TRANSFORM_P32_Q64_K64_D32,
	GPU_BUCKET_PASS1_32,
	GPU_BUCKET_PASS1_64,
	GPU_BUCKET_PASS2,
	GPU_BUCKET_RECOVER_32,
	GPU_BUCKET_RECOVER_64,
	GPU_TRANSPOSE_32,
	GPU_COLLISION_UNSORT32_SMALL,
	GPU_COLLISION_UNSORT32_LARGE,
	NUM_GPU_FUNCTIONS /* must be last */
};

static const char * gpu_kernel_names[] = 
{
	"batch_invert_p16_q32",
	"batch_invert_p16_q64",
	"batch_invert_p32_q32",
	"batch_invert_p32_q64",
	"transform_p16_q32_k32_d16",
	"transform_p16_q32_k64_d32",
	"transform_p16_q64_k32_d16",
	"transform_p16_q64_k64_d32",
	"transform_p32_q32_k64_d32",
	"transform_p32_q64_k64_d32",
	"bucket_sort_pass1_32",
	"bucket_sort_pass1_64",
	"bucket_sort_pass2",
	"bucket_recover_32",
	"bucket_recover_64",
	"transpose_32",
	"collision_search_unsorted32_small",
	"collision_search_unsorted32_large",
};

/*------------------------------------------------------------------------*/
typedef struct {
	uint32 num_p_alloc;
	CUdeviceptr p;
	CUdeviceptr mont_w;
	CUdeviceptr mont_r0;
	CUdeviceptr mont_r1;
	CUdeviceptr mont_r2;
	CUdeviceptr mont_r3;
	CUdeviceptr ss_mod_pp;

	uint32 num_roots_alloc;
	CUdeviceptr which_p;
	CUdeviceptr roots;

	uint32 num_inv_alloc;
	CUdeviceptr q_inv;
	CUdeviceptr scratch;
} dev_soa_t;

static void 
dev_soa_free(dev_soa_t * soa) {
	CUDA_TRY(cuMemFree(soa->p))
	CUDA_TRY(cuMemFree(soa->mont_w))
	CUDA_TRY(cuMemFree(soa->mont_r0))
	CUDA_TRY(cuMemFree(soa->mont_r1))
	CUDA_TRY(cuMemFree(soa->mont_r2))
	CUDA_TRY(cuMemFree(soa->mont_r3))
	CUDA_TRY(cuMemFree(soa->ss_mod_pp))
	CUDA_TRY(cuMemFree(soa->which_p))
	CUDA_TRY(cuMemFree(soa->roots))
	CUDA_TRY(cuMemFree(soa->q_inv))
	CUDA_TRY(cuMemFree(soa->scratch))
}

static void 
dev_soa_realloc(dev_soa_t * soa, uint32 s0, 
		uint32 s1, size_t sizeof_p)
{
	size_t sizeof_root = 2 * sizeof_p;
	if (soa->num_p_alloc < s0) {
		soa->num_p_alloc = s0;
		CUDA_TRY(cuMemFree(soa->p))
		CUDA_TRY(cuMemFree(soa->mont_w))
		CUDA_TRY(cuMemFree(soa->mont_r0))
		CUDA_TRY(cuMemFree(soa->mont_r1))
		CUDA_TRY(cuMemFree(soa->mont_r2))
		CUDA_TRY(cuMemFree(soa->mont_r3))
		CUDA_TRY(cuMemFree(soa->ss_mod_pp))
		CUDA_TRY(cuMemAlloc(&soa->p, s0 * sizeof_p))
		CUDA_TRY(cuMemAlloc(&soa->mont_w, s0 * sizeof_root))
		CUDA_TRY(cuMemAlloc(&soa->mont_r0, s0 * sizeof_root))
		CUDA_TRY(cuMemAlloc(&soa->mont_r1, s0 * sizeof_root))
		CUDA_TRY(cuMemAlloc(&soa->mont_r2, s0 * sizeof_root))
		CUDA_TRY(cuMemAlloc(&soa->mont_r3, s0 * sizeof_root))
		CUDA_TRY(cuMemAlloc(&soa->ss_mod_pp, s0 * sizeof_root))
	}
	if (soa->num_roots_alloc < s1) {
		soa->num_roots_alloc = s1;
		CUDA_TRY(cuMemFree(soa->which_p))
		CUDA_TRY(cuMemFree(soa->roots))
		CUDA_TRY(cuMemAlloc(&soa->which_p, s1 * sizeof(uint32)))
		CUDA_TRY(cuMemAlloc(&soa->roots, s1 * sizeof_root))
	}
}

/*------------------------------------------------------------------------*/
typedef struct {
	size_t sizeof_p;

	uint32 num_p;
	uint32 num_p_alloc;
	void *p;
	void *mont_w;
	void *mont_r0;
	void *mont_r1;
	void *mont_r2;
	void *mont_r3;
	void *ss_mod_pp;

	uint32 num_roots;
	uint32 num_roots_alloc;
	uint32 *which_p;
	void *roots;

	dev_soa_t dev_soa;
} p_soa_t;

static void
p_soa_init(p_soa_t * soa, size_t sizeof_p)
{
	uint32 t0 = 1000;
	uint32 t1 = 10000;
	size_t sizeof_root = 2 * sizeof_p;

	soa->sizeof_p = sizeof_p;
	soa->num_p_alloc = t0;
	soa->p = xmalloc(t0 * sizeof_p);
	soa->mont_w = xmalloc(t0 * sizeof_root);
	soa->mont_r0 = xmalloc(t0 * sizeof_root);
	soa->mont_r1 = xmalloc(t0 * sizeof_root);
	soa->mont_r2 = xmalloc(t0 * sizeof_root);
	soa->mont_r3 = xmalloc(t0 * sizeof_root);
	soa->ss_mod_pp = xmalloc(t0 * sizeof_root);

	soa->num_roots_alloc = t1;
	soa->which_p = (uint32 *)xmalloc(t1 * sizeof(uint32));
	soa->roots = xmalloc(t1 * sizeof_root);
}

static void
p_soa_free(p_soa_t * soa)
{
	free(soa->p);
	free(soa->mont_w);
	free(soa->mont_r0);
	free(soa->mont_r1);
	free(soa->mont_r2);
	free(soa->mont_r3);
	free(soa->ss_mod_pp);
	free(soa->which_p);
	free(soa->roots);
	dev_soa_free(&soa->dev_soa);
}

static void
p_soa_copy(p_soa_t * soa, CUstream stream)
{
	if (soa->num_p) {
		size_t sizeof_root = 2 * soa->sizeof_p;
		dev_soa_realloc(&soa->dev_soa, soa->num_p_alloc,
				soa->num_roots_alloc, soa->sizeof_p);

		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.p, soa->p,
				soa->num_p * soa->sizeof_p, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.mont_w, soa->mont_w,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.mont_r0, soa->mont_r0,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.mont_r1, soa->mont_r1,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.mont_r2, soa->mont_r2,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.mont_r3, soa->mont_r3,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.ss_mod_pp, soa->ss_mod_pp,
				soa->num_p * sizeof_root, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.which_p, soa->which_p,
				soa->num_roots * sizeof(uint32), stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.roots, soa->roots,
				soa->num_roots * sizeof_root, stream))
	}
}

static void
p_soa_realloc_host(p_soa_t * soa, uint32 num_roots)
{
	uint32 curr_p = soa->num_p;
	uint32 curr_roots = soa->num_roots;
	size_t sizeof_root = 2 * soa->sizeof_p;

	if (curr_p >= soa->num_p_alloc) {
		uint32 s0 = 2 * soa->num_p_alloc;
		soa->num_p_alloc = s0;
		soa->p = xrealloc(soa->p, s0 * soa->sizeof_p);
		soa->mont_w = xrealloc(soa->mont_w, s0 * sizeof_root);
		soa->mont_r0 = xrealloc(soa->mont_r0, s0 * sizeof_root);
		soa->mont_r1 = xrealloc(soa->mont_r1, s0 * sizeof_root);
		soa->mont_r2 = xrealloc(soa->mont_r2, s0 * sizeof_root);
		soa->mont_r3 = xrealloc(soa->mont_r3, s0 * sizeof_root);
		soa->ss_mod_pp = xrealloc(soa->ss_mod_pp, s0 * sizeof_root);
	}
	if (curr_roots + num_roots >= soa->num_roots_alloc) {
		uint32 s0 = 2 * (curr_roots + num_roots);
		soa->num_roots_alloc = s0;
		soa->which_p = (uint32 *)xrealloc(soa->which_p,
					s0 * sizeof(uint32));
		soa->roots = xrealloc(soa->roots, s0 * sizeof_root);
	}
}

/*------------------------------------------------------------------------*/
typedef struct {
	uint64 sieve_size;
	p_soa_t soa16;
	p_soa_t soa32;
} p_soa_array_t;

static p_soa_array_t *
p_soa_array_init()
{
	p_soa_array_t *s = (p_soa_array_t *)xcalloc(1, 
					sizeof(p_soa_array_t));
	p_soa_init(&s->soa16, sizeof(uint16));
	p_soa_init(&s->soa32, sizeof(uint32));
	return s;
}

static void
p_soa_array_free(p_soa_array_t *s)
{
	p_soa_free(&s->soa16);
	p_soa_free(&s->soa32);
	free(s);
}

static void
p_soa_array_reset(p_soa_array_t *s, uint64 sieve_size)
{
	s->sieve_size = sieve_size;
	s->soa16.num_p = s->soa32.num_p = 0;
	s->soa16.num_roots = s->soa32.num_roots = 0;
}

static void
p_soa_array_start(p_soa_array_t *s, CUstream stream)
{
	p_soa_copy(&s->soa16, stream);
	p_soa_copy(&s->soa32, stream);
}

static void
store_p_soa(uint64 p, uint32 num_roots, mpz_t *roots, void *extra)
{
	uint32 i;
	p_soa_array_t *s = (p_soa_array_t *)extra;
	uint64 sieve_size = s->sieve_size;

	if (p < 65536) {
		p_soa_t *soa = &s->soa16;
		uint32 curr_p = soa->num_p;
		uint32 curr_roots = soa->num_roots;
		uint32 pp, t0, t1, t2;

		p_soa_realloc_host(soa, num_roots);

		/* form 2^32, 2^64, 2^96 and 2^160 mod p^2 */

		pp = (uint32)p * (uint32)p;
		t0 = -pp % pp;
		t1 = mp_modmul_1(t0, t0, pp);
		t2 = mp_modmul_1(t1, t1, pp);

		((uint16 *)soa->p)[curr_p] = (uint16)p;
		((uint32 *)soa->mont_w)[curr_p] = montmul32_w(pp);
		((uint32 *)soa->mont_r0)[curr_p] = t0;
		((uint32 *)soa->mont_r1)[curr_p] = t1;
		((uint32 *)soa->mont_r2)[curr_p] = mp_modmul_1(t1, t0, pp);
		((uint32 *)soa->mont_r3)[curr_p] = mp_modmul_1(t2, t0, pp);
		((uint32 *)soa->ss_mod_pp)[curr_p] = 
					pp - (uint32)((sieve_size / 2) % pp);

		for (i = 0; i < num_roots; i++) {
			soa->which_p[curr_roots + i] = curr_p;
			((uint32 *)soa->roots)[curr_roots + i] = 
					mpz_get_ui(roots[i]);
		}
		soa->num_p++;
		soa->num_roots += num_roots;
	}
	else {
		p_soa_t *soa = &s->soa32;
		uint32 curr_p = soa->num_p;
		uint32 curr_roots = soa->num_roots;
		uint64 pp, t0, t1;

		p_soa_realloc_host(soa, num_roots);

		/* form 2^64, 2^128 and 2^192 mod p^2 */

		pp = p * p;
		t0 = -pp % pp;
		t1 = mp_modmul_2(t0, t0, pp);

		((uint32 *)soa->p)[curr_p] = (uint32)p;
		((uint64 *)soa->mont_w)[curr_p] = montmul64_w(pp);
		((uint64 *)soa->mont_r0)[curr_p] = t0;
		((uint64 *)soa->mont_r1)[curr_p] = t1;
		((uint64 *)soa->mont_r2)[curr_p] = 0;
		((uint64 *)soa->mont_r3)[curr_p] = mp_modmul_2(t1, t0, pp);
		((uint64 *)soa->ss_mod_pp)[curr_p] = 
				pp - (sieve_size / 2) % pp;

		for (i = 0; i < num_roots; i++) {
			soa->which_p[curr_roots + i] = curr_p;
			((uint64 *)soa->roots)[curr_roots + i] = 
					gmp2uint64(roots[i]);
		}
		soa->num_p++;
		soa->num_roots += num_roots;
	}
}

/*------------------------------------------------------------------------*/

typedef struct {
	uint32 num_q_alloc;
	CUdeviceptr q;

	uint32 num_roots_alloc;
	CUdeviceptr which_q;
	CUdeviceptr roots;
} dev_q_soa_t;

static void 
dev_q_soa_free(dev_q_soa_t * soa) 
{
	CUDA_TRY(cuMemFree(soa->q))
	CUDA_TRY(cuMemFree(soa->which_q))
	CUDA_TRY(cuMemFree(soa->roots))
}

static void 
dev_q_soa_realloc(dev_q_soa_t * soa, uint32 s0, 
		uint32 s1, size_t sizeof_q) 
{
	size_t sizeof_root = 2 * sizeof_q;
	if (soa->num_q_alloc < s0) {
		soa->num_q_alloc = s0;
		CUDA_TRY(cuMemFree(soa->q))
		CUDA_TRY(cuMemAlloc(&soa->q, s0 * sizeof_root))
	}
	if (soa->num_roots_alloc < s1) {
		soa->num_roots_alloc = s1;
		CUDA_TRY(cuMemFree(soa->which_q))
		CUDA_TRY(cuMemFree(soa->roots))
		CUDA_TRY(cuMemAlloc(&soa->which_q, s1 * sizeof(uint32)))
		CUDA_TRY(cuMemAlloc(&soa->roots, s1 * sizeof_root))
	}
}

/*------------------------------------------------------------------------*/
typedef struct {
	size_t sizeof_q;

	uint32 num_q;
	uint32 num_q_alloc;
	void * q;

	uint32 num_roots;
	uint32 num_roots_alloc;
	uint32 * which_q;
	void * roots;

	dev_q_soa_t dev_soa;
} q_soa_t;

static void
q_soa_init(q_soa_t * soa, size_t sizeof_q)
{
	uint32 t0 = 1000;
	uint32 t1 = 5000;
	size_t sizeof_root = 2 * sizeof_q;

	soa->sizeof_q = sizeof_q;
	soa->num_q_alloc = t0;
	soa->q = xmalloc(t0 * sizeof_q);

	soa->num_roots_alloc = t1;
	soa->which_q = (uint32 *)xmalloc(t1 * sizeof(uint32));
	soa->roots = xmalloc(t1 * sizeof_root);
}

static void
q_soa_free(q_soa_t * soa)
{
	free(soa->q);
	free(soa->which_q);
	free(soa->roots);
	dev_q_soa_free(&soa->dev_soa);
}

static void
q_soa_copy(q_soa_t * soa, CUstream stream)
{
	if (soa->num_q) {
		size_t sizeof_root = 2 * soa->sizeof_q;
		dev_q_soa_realloc(&soa->dev_soa, soa->num_q_alloc,
				soa->num_roots_alloc, soa->sizeof_q);

		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.q, soa->q,
				soa->num_q * soa->sizeof_q, stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.which_q, soa->which_q,
				soa->num_roots * sizeof(uint32), stream))
		CUDA_TRY(cuMemcpyHtoDAsync(soa->dev_soa.roots, soa->roots,
				soa->num_roots * sizeof_root, stream))
	}
}

static void
q_soa_realloc_host(q_soa_t * soa, uint32 num_roots)
{
	uint32 curr_q = soa->num_q;
	uint32 curr_roots = soa->num_roots;
	size_t sizeof_root = 2 * soa->sizeof_q;

	if (curr_q >= soa->num_q_alloc) {
		uint32 s0 = 2 * soa->num_q_alloc;
		soa->num_q_alloc = s0;
		soa->q = xrealloc(soa->q, s0 * soa->sizeof_q);
	}
	if (curr_roots + num_roots >= soa->num_roots_alloc) {
		uint32 s0 = 2 * (curr_roots + num_roots);
		soa->num_roots_alloc = s0;
		soa->which_q = (uint32 *)xrealloc(soa->which_q,
					s0 * sizeof(uint32));
		soa->roots = xrealloc(soa->roots, s0 * sizeof_root);
	}
}

/*------------------------------------------------------------------------*/
typedef struct {
	q_soa_t soa32;
	q_soa_t soa64;
} specialq_array_t;

static specialq_array_t *
specialq_array_init(void)
{
	specialq_array_t *sq = (specialq_array_t *)xcalloc(1,
					sizeof(specialq_array_t));

	q_soa_init(&sq->soa32, sizeof(uint32));
	q_soa_init(&sq->soa64, sizeof(uint64));
	return sq;
}

static void
specialq_array_free(specialq_array_t *sq)
{
	q_soa_free(&sq->soa32);
	q_soa_free(&sq->soa64);
	free(sq);
}

static void
specialq_array_reset(specialq_array_t *sq)
{
	sq->soa32.num_q = 0; sq->soa64.num_q = 0;
	sq->soa32.num_roots = 0; sq->soa64.num_roots = 0;
}

static void
store_specialq(uint64 q, uint32 num_roots, mpz_t *roots, void *extra)
{
	uint32 i;
	specialq_array_t *sq = (specialq_array_t *)extra;

	if (q < ((uint64)1 << 32)) {
		q_soa_t * soa = &sq->soa32;
		uint32 curr_q = soa->num_q;
		uint32 curr_roots = soa->num_roots;

		q_soa_realloc_host(soa, num_roots);

		for (i = 0; i < num_roots; i++) {
			((uint64 *)soa->roots)[curr_roots + i] =
					gmp2uint64(roots[i]);
			soa->which_q[curr_roots + i] = curr_q;
		}

		((uint32 *)soa->q)[curr_q] = (uint32)q;
		soa->num_q++;
		soa->num_roots += num_roots;
	}
	else {
		q_soa_t * soa = &sq->soa64;
		uint32 curr_q = soa->num_q;
		uint32 curr_roots = soa->num_roots;

		q_soa_realloc_host(soa, num_roots);

		memset((uint128 *)(soa->roots) + curr_roots, 
			0, num_roots * sizeof(uint128));
		for (i = 0; i < num_roots; i++) {
			mpz_export(((uint128 *)soa->roots)[curr_roots + i].w, 
					NULL, -1, sizeof(uint32), 0, 0, roots[i]);
			soa->which_q[curr_roots + i] = curr_q;
		}

		((uint64 *)soa->q)[curr_q] = q;
		soa->num_q++;
		soa->num_roots += num_roots;
	}
}

/*------------------------------------------------------------------------*/
/* the average number of sieve offsets for all the roots
   in soa, for a sieve of the given size */

static double
expected_offsets(p_soa_t *soa, uint64 sieve_size)
{
	uint32 i;
	double sum = 0;

	for (i = 0; i < soa->num_roots; i++) {
		uint32 which_p = soa->which_p[i];
		double p = (soa->sizeof_p == sizeof(uint16)) ?
				((uint16 *)soa->p)[which_p] :
				((uint32 *)soa->p)[which_p];

		sum += sieve_size / (p * p);
	}
	return sum;
}

/*------------------------------------------------------------------------*/
static void
add_yield(stage1_yield_t *y, p_soa_t *soa)
{
	uint32 i;

	for (i = 0; i < soa->num_roots; i++) {
		uint32 which_p = soa->which_p[i];
		uint32 p = (soa->sizeof_p == sizeof(uint16)) ?
				((uint16 *)soa->p)[which_p] :
				((uint32 *)soa->p)[which_p];

		stage1_yield_add(y, p, 1);
	}
}

/*------------------------------------------------------------------------*/
typedef struct {

	CUcontext gpu_context;
	CUmodule gpu_module;

	p_soa_array_t *p_array;
	specialq_array_t *q_array;

	CUstream stream;

	gpu_launch_t *launch;

	uint32 num_gpu_arrays_alloc;
	CUdeviceptr gpu_array_size;

	size_t indata_alloc;
	CUdeviceptr gpu_all_indata;
	CUdeviceptr gpu_key;
	CUdeviceptr gpu_key_prefix;
	CUdeviceptr gpu_data;

	size_t collision_scratch_alloc;
	uint32 collision_list_size;
	uint32 min_collision_list_size;
	uint64 pass2_dropped;
	CUdeviceptr gpu_collision_scratch;

	CUdeviceptr gpu_found_array;
	found_t *found_array;

	CUevent start_event;
	CUevent end_event;
#ifdef GPU_DEBUG
	CUevent debug_start_event;
	CUevent debug_end_event;
#endif
	double gpu_elapsed;

} device_thread_data_t;

typedef struct {

	gpu_info_t *gpu_info;

	size_t max_collision_workspace;
} device_data_t;

/*------------------------------------------------------------------------*/
/* the bucket sort scratch space holds the bucket offsets from
   pass 1, their transpose, and then the list of pass 2
   collisions, whose first entry holds the list size */

static CUdeviceptr
get_collision_list(device_thread_data_t *t,
		uint32 qroot_batch_size,
		uint32 num_subarrays,
		uint32 bucket_bits)
{
	return t->gpu_collision_scratch + ((2 * sizeof(uint32) *
			num_subarrays * qroot_batch_size) << bucket_bits);
}

/*------------------------------------------------------------------------*/
static void
wait_for_event(CUevent event)
{
	/* wait for the GPU to reach an event. Some drivers
	   (e.g. under WSL2) ignore CU_CTX_BLOCKING_SYNC and
	   CU_EVENT_BLOCKING_SYNC and spin while synchronizing,
	   so that the host thread uses a whole CPU core waiting
	   for the GPU; that core is then unavailable to other 
	   threads, and its time counts twice against the search
	   deadline. So poll the event and sleep in between. A
	   batch of special-q takes milliseconds to seconds, so
	   polling every 50 microseconds adds little delay */

#if defined(WIN32) || defined(_WIN64)
	CUDA_TRY(cuEventSynchronize(event))
#else
	CUresult status;
	struct timespec ts = {0, 50000};

	while ((status = cuEventQuery(event)) == CUDA_ERROR_NOT_READY)
		nanosleep(&ts, NULL);

	CUDA_TRY(status)
#endif
}

/*------------------------------------------------------------------------*/
static void
check_found_array(task_data_t *task, 
		uint32 threadid, 
		q_soa_t * q_soa)
{
	uint32 i;
	uint32 found_array_size;
	uint32 num_lost;
	stage1_sieve_data_t *d = task->d;
	stage1_sieve_thread_data_t *t0 = d->threads + threadid;
	device_thread_data_t *t = (device_thread_data_t *)t0->hw_thread_data;
	found_t *found_array = t->found_array;
	int64 sieve_size = (int64)t->p_array->sieve_size;

	CUDA_TRY(cuMemcpyDtoHAsync(found_array, t->gpu_found_array,
			FOUND_ARRAY_SIZE * sizeof(found_t), t->stream))

	/* we have to synchronize now */

	CUDA_TRY(cuEventRecord(t->end_event, t->stream))
	wait_for_event(t->end_event);

	found_array_size = MIN(FOUND_ARRAY_SIZE - 1,
				*(uint32 *)found_array);

	num_lost = found_array[0].p1;
	t->pass2_dropped += found_array[0].p2;
	if (found_array_size == 0 && num_lost == 0 &&
			found_array[0].p2 == 0)
		return;

	/* clear only the first element */
	CUDA_TRY(cuMemsetD8Async(t->gpu_found_array, 0, 
				sizeof(found_t), t->stream))

	/* the bucket sort found more collisions than it had room
	   for in one batch; the next batches get a larger list */

	if (num_lost > 0) {
		uint32 new_size = MIN(2 * num_lost, MAX_COLLISION_LIST_SIZE);

		if (new_size > t->min_collision_list_size) {
			logprintf(task->obj, "warning: %u collisions overflowed "
					"a list of %u; enlarging to %u\n",
					num_lost, t->collision_list_size,
					new_size);
			t->min_collision_list_size = new_size;
		}
	}

	for (i = 0; i < found_array_size; i++) {
		found_t *f = found_array + i + 1;
		int64 res = (int64)(f->offset) - sieve_size / 2;
		uint64 p = (uint64)f->p1 * f->p2;
		uint32 which_qroot = f->which_qroot;
		uint32 which_q = q_soa->which_q[which_qroot];
		uint64 q;
		uint128 qroot;

		if (q_soa->sizeof_q == 4) {
			uint64 root64 = ((uint64 *)q_soa->roots)[which_qroot];

			q = ((uint32 *)q_soa->q)[which_q];
			qroot.w[0] = (uint32)root64;
			qroot.w[1] = (uint32)(root64 >> 32);
			qroot.w[2] = qroot.w[3] = 0;
		}
		else {
			q = ((uint64 *)q_soa->q)[which_q];
			qroot = ((uint128 *)q_soa->roots)[which_qroot];
		}
		handle_collision(task, p, q, qroot, res);
	}
}

#ifdef GPU_DEBUG  /*------------------------------------------------------*/

static void
check_bucket2(uint32 qroot_batch_size, 
	uint32 num_subarrays,
	uint32 bucket_bits, 
	device_thread_data_t *t)
{
	uint32 num_collisions;
	CUdeviceptr collision_list = get_collision_list(t,
					qroot_batch_size, num_subarrays,
					bucket_bits);

	CUDA_TRY(cuMemcpyDtoH(&num_collisions, collision_list,
			sizeof(uint32)))
	printf("pass 2 collisions: %u%s\n", num_collisions,
			(num_collisions >= t->collision_list_size) ?
			" (list overflowed)" : "");
}

#endif  /*------------------------------------------------------*/

/*------------------------------------------------------------------------*/
static void
handle_batch_invert(p_soa_t * p_soa, 
		q_soa_t * q_soa,
		gpu_launch_t * gpu_kernel,
		uint32 target_blocks,
		CUstream stream)
{
	/* handle batch inversion, computing inv(q^2) mod p^2 */

	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = MIN(TRANSFORM_NUM_THREADS, 
				gpu_kernel->threads_per_block);
	uint32 num_p = p_soa->num_p;
	uint32 num_q = q_soa->num_q;
	uint32 blocks_x = (num_p + threads_x - 1) / threads_x;
	uint32 blocks_y = 1;
	uint32 q_batch = num_q;

	/* make sure there is GPU memory allocated to receive
	   num_p * num_q inverse results; pad the size to 
	   attempt to only do this once */

	if (p_soa->dev_soa.num_inv_alloc < num_p * num_q) {
		uint32 t0 = num_p * (num_q * 13 / 10);

		p_soa->dev_soa.num_inv_alloc = t0;
		CUDA_TRY(cuMemFree(p_soa->dev_soa.q_inv))
		CUDA_TRY(cuMemFree(p_soa->dev_soa.scratch))
		CUDA_TRY(cuMemAlloc(&p_soa->dev_soa.q_inv,
				t0 * 2 * p_soa->sizeof_p))
		CUDA_TRY(cuMemAlloc(&p_soa->dev_soa.scratch,
				t0 * 2 * p_soa->sizeof_p))
	}

	/* we start by assuming each CUDA thread handles all q
	   for a single p, and leave that alone if the resulting
	   number of blocks will occupy the GPU sufficiently.
	   When there are too few p for that to happen, reduce
	   the number of q per thread with a floor that tries
	   to keep the batch inversion efficient */

	blocks_x = MIN(blocks_x, 1000);
	blocks_x = MAX(blocks_x, 1);
	if (blocks_x * blocks_y < target_blocks) {
		uint32 target_y = MAX(1, target_blocks / blocks_x);

		q_batch = MAX(10, num_q / target_y);
		q_batch = MIN(SPECIALQ_BATCH_SIZE, q_batch);
		blocks_y = (num_q + q_batch - 1) / q_batch;

		/* avoid making the last y block too small */
		if (blocks_y > 1) {
			uint32 rem = num_q % q_batch;
			if (rem > 0 && rem < q_batch / 2) {
				q_batch += (q_batch / 2) / 
					(blocks_y - 1);
				blocks_y = (num_q + q_batch - 1) / 
					q_batch;
			}
		}
	}

	/* format kernel arguments and launch */

	args[0] = &p_soa->dev_soa.p;
	args[1] = &p_soa->dev_soa.mont_w;
	args[2] = &p_soa->dev_soa.mont_r1;

	/* pick the constant that will make Montgomery remainder
	   operations work given the selected operand sizes. The GPU
	   kernel needs to compute q mod p^2, and when q and p^2
	   have the same number of 32-bit words the mod operation is a 
	   single Montgomery multiply. When q has more words 
	   than p^2 then we need a different constant for the 
	   multi-word Montgomery modulo operation */

	switch (q_soa->sizeof_q << 3 | p_soa->sizeof_p) {
	case 4 << 3 | 2: args[3] = &p_soa->dev_soa.mont_r0; break;
	case 4 << 3 | 4: args[3] = &p_soa->dev_soa.mont_r0; break;
	case 8 << 3 | 2: args[3] = &p_soa->dev_soa.mont_r2; break;
	case 8 << 3 | 4: args[3] = &p_soa->dev_soa.mont_r0; break;
	default:
		printf("unsupported operand sizes\n");
		exit(-1);
	}
	args[4] = &q_soa->dev_soa.q;
	args[5] = &p_soa->dev_soa.q_inv;
	args[6] = &p_soa->dev_soa.scratch;
	args[7] = &q_batch;
	args[8] = &num_p;
	args[9] = &num_q;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		blocks_x, blocks_y, 1, threads_x, 1, 1, 
		0, stream, args, NULL))

#ifdef GPU_DEBUG
	printf("p%lu %u, q %u x %u x %u roots, threads %u, blocks %u x %u\n", 
			8 * p_soa->sizeof_p, num_p, num_q, 
			q_batch, q_soa->num_roots,
			threads_x, blocks_y, blocks_x);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_transform(p_soa_t * p_soa, 
		q_soa_t * q_soa,
		gpu_launch_t * gpu_kernel,
		uint32 qroot_batch_start,
		uint32 qroot_batch_size,
		uint32 max_out_array_size,
		uint64 sieve_size,
		uint32 target_blocks,
		device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	uint32 num_proots = p_soa->num_roots;
	uint32 blocks_x = (num_proots + threads_x - 1) / threads_x;
	uint32 blocks_y = 1;
	uint32 arrays_per_block = qroot_batch_size;

	/* we start by assuming each CUDA thread handles all 
	   the q roots for a single p root, and leave that alone 
	   if the resulting number of blocks will occupy the 
	   GPU sufficiently.  When there are too few p roots 
	   for that to happen, reduce the number of q roots per 
	   thread */

	blocks_x = MIN(blocks_x, 1000);
	blocks_x = MAX(blocks_x, 1);
	if (blocks_x * blocks_y < target_blocks) {
		uint32 target_y = MAX(1, target_blocks / blocks_x);

		arrays_per_block = MAX(5, qroot_batch_size / target_y);
		arrays_per_block = MIN(SPECIALQ_BATCH_SIZE, 
					arrays_per_block);
		blocks_y = (qroot_batch_size + arrays_per_block - 1) / 
				arrays_per_block;

		/* avoid making the last y block too small */
		if (blocks_y > 1) {
			uint32 rem = qroot_batch_size % arrays_per_block;
			if (rem > 0 && rem < arrays_per_block / 2) {
				arrays_per_block += (arrays_per_block / 2) / 
						(blocks_y - 1);
				blocks_y = (qroot_batch_size + 
						arrays_per_block - 1) / 
						arrays_per_block;
			}
		}
	}

	/* format kernel arguments and launch */

	args[0] = &p_soa->dev_soa.p;
	args[1] = &p_soa->dev_soa.mont_w;

	/* pick the constant that will make Montgomery remainder
	   operations work given the selected operand sizes. The GPU
	   kernel must compute q_root mod p^2, where q_root is
	   bounded by q^2. When this has the same number of 32-bit
	   words as p^2 the modulo operation is a single Montgomery
	   multiply, otherwise (3 cases out of 4) we need multi-
	   digit Montgomery modular reduction, and the constant
	   depends on how many 32-bit or 64-bit words q_root needs */

	switch (q_soa->sizeof_q << 3 | p_soa->sizeof_p) {
	case 4 << 3 | 2: args[2] = &p_soa->dev_soa.mont_r2; break;
	case 4 << 3 | 4: args[2] = &p_soa->dev_soa.mont_r0; break;
	case 8 << 3 | 2: args[2] = &p_soa->dev_soa.mont_r3; break;
	case 8 << 3 | 4: args[2] = &p_soa->dev_soa.mont_r3; break;
	default:
		printf("unsupported operand sizes\n");
		exit(-1);
	}
	args[3] = &p_soa->dev_soa.ss_mod_pp;
	args[4] = &p_soa->dev_soa.q_inv;
	args[5] = &p_soa->dev_soa.which_p;
	args[6] = &p_soa->dev_soa.roots;
	args[7] = &q_soa->dev_soa.which_q;
	args[8] = &q_soa->dev_soa.roots;
	args[9] = &qroot_batch_start;
	args[10] = &sieve_size;
	args[11] = &p_soa->num_p;
	args[12] = &num_proots;
	args[13] = &qroot_batch_size;
	args[14] = &t->gpu_array_size;
	args[15] = &t->gpu_key;
	args[16] = &t->gpu_data;
	args[17] = &max_out_array_size;
	args[18] = &arrays_per_block;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		blocks_x, blocks_y, 1, threads_x, 1, 1, 
		0, t->stream, args, NULL))

#ifdef GPU_DEBUG
	printf("p%luq%lu p roots %u q roots %u-%u, blocks %u x %u qbatch %u\n", 
			8 * p_soa->sizeof_p, 8 * q_soa->sizeof_q,
			num_proots, qroot_batch_start, 
			qroot_batch_start + qroot_batch_size, 
			blocks_y, blocks_x, arrays_per_block);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_collision_search(
	uint32 qroot_batch_start,
	uint32 qroot_batch_size,
	uint32 max_out_array_size,
	gpu_launch_t * gpu_kernel,
	uint32 target_blocks,
	device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	uint32 blocks_x, blocks_y;
	uint32 arrays_per_block;

	blocks_x = 1;
	blocks_y = MIN(target_blocks, qroot_batch_size);
	arrays_per_block = (qroot_batch_size + 
			blocks_y - 1) / blocks_y;

	if (blocks_x * blocks_y < target_blocks) {
		uint32 target_y = MAX(1, target_blocks / blocks_x);

		arrays_per_block = MAX(5, qroot_batch_size / target_y);
		arrays_per_block = MIN(SPECIALQ_BATCH_SIZE, 
					arrays_per_block);
		blocks_y = (qroot_batch_size + arrays_per_block - 1) / 
				arrays_per_block;

		/* avoid making the last y block too small */
		if (blocks_y > 1) {
			uint32 rem = qroot_batch_size % arrays_per_block;
			if (rem > 0 && rem < arrays_per_block / 2) {
				arrays_per_block += (arrays_per_block / 2) / 
						(blocks_y - 1);
				blocks_y = (qroot_batch_size + 
						arrays_per_block - 1) / 
						arrays_per_block;
			}
		}
	}

	/* format kernel args and launch */

	args[0] = &t->gpu_key;
	args[1] = &t->gpu_data;
	args[2] = &t->gpu_key_prefix;
	args[3] = &qroot_batch_start;
	args[4] = &max_out_array_size;
	args[5] = &t->gpu_array_size;
	args[6] = &qroot_batch_size;
	args[7] = &arrays_per_block;
	args[8] = &t->gpu_found_array;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		blocks_x, blocks_y, 1, threads_x, 1, 1, 
		0, t->stream, args, NULL))

#ifdef GPU_DEBUG
	printf("collision: %u arrays of %u keys, blocks %u x %u qbatch %u\n", 
		qroot_batch_size, max_out_array_size,
		blocks_y, blocks_x, arrays_per_block);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_bucket_pass1(
	uint32 qroot_batch_size,
	uint32 max_out_array_size,
	uint32 num_subarrays,
	uint32 bucket_bits,
	uint32 prefix_bits,
	uint32 loc_shift,
	uint32 cache_keys,
	gpu_launch_t * gpu_kernel,
	uint32 target_blocks,
	device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	uint32 blocks_x, blocks_y;
	uint32 arrays_per_block;

	blocks_x = num_subarrays;
	blocks_y = 1;
	arrays_per_block = qroot_batch_size;

	if (blocks_x * blocks_y < target_blocks) {
		uint32 target_y = MAX(1, target_blocks / blocks_x);

		arrays_per_block = MAX(5, qroot_batch_size / target_y);
		arrays_per_block = MIN(SPECIALQ_BATCH_SIZE, 
					arrays_per_block);
		blocks_y = (qroot_batch_size + arrays_per_block - 1) / 
				arrays_per_block;

		/* avoid making the last y block too small */
		if (blocks_y > 1) {
			uint32 rem = qroot_batch_size % arrays_per_block;
			if (rem > 0 && rem < arrays_per_block / 2) {
				arrays_per_block += (arrays_per_block / 2) / 
						(blocks_y - 1);
				blocks_y = (qroot_batch_size + 
						arrays_per_block - 1) / 
						arrays_per_block;
			}
		}
	}

	/* format kernel args and launch */

	args[0] = &t->gpu_key;
	args[1] = &t->gpu_key_prefix;
	args[2] = &t->gpu_collision_scratch;
	args[3] = &t->gpu_array_size;
	args[4] = &max_out_array_size;
	args[5] = &bucket_bits;
	args[6] = &prefix_bits;
	args[7] = &loc_shift;
	args[8] = &qroot_batch_size;
	args[9] = &arrays_per_block;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		blocks_x, blocks_y, 1, threads_x, 1, 1,
		sizeof(uint32) * ((1 << bucket_bits) + cache_keys), t->stream,
		args, NULL))

#ifdef GPU_DEBUG
	printf("bucket_pass1: %u arrays of %u keys, blocks %u x %u qbatch %u\n", 
		qroot_batch_size, max_out_array_size,
		blocks_y, blocks_x, arrays_per_block);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_transpose(
	uint32 qroot_batch_size,
	uint32 num_subarrays,
	uint32 bucket_bits,
	gpu_launch_t * gpu_kernel,
	uint32 target_blocks,
	device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	uint32 num_buckets = 1 << bucket_bits;
	CUdeviceptr res = t->gpu_collision_scratch + 
			num_buckets * num_subarrays * 
			qroot_batch_size * sizeof(uint32);
	

	/* format kernel args and launch */

	args[0] = &t->gpu_collision_scratch;
	args[1] = &res;
	args[2] = &num_subarrays;
	args[3] = &num_buckets;
	args[4] = &qroot_batch_size;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		target_blocks, 1, 1, threads_x, 1, 1, 
		0, t->stream, args, NULL))

#ifdef GPU_DEBUG
	printf("transpose: %u arrays of %u x %u\n",
		qroot_batch_size, num_subarrays, num_buckets);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_bucket_pass2(
	uint32 qroot_batch_size,
	uint32 max_out_array_size,
	uint32 num_subarrays,
	uint32 bucket_bits,
	uint32 prefix_bits,
	gpu_launch_t * gpu_kernel,
	uint32 target_blocks,
	device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	uint32 blocks_x, blocks_y;
	uint32 arrays_per_block;
	uint32 num_buckets = 1 << bucket_bits;

	CUdeviceptr xpose_array = t->gpu_collision_scratch + 
					sizeof(uint32) * num_buckets * 
					num_subarrays * qroot_batch_size;
	CUdeviceptr collision_list = get_collision_list(t,
					qroot_batch_size, num_subarrays,
					bucket_bits);

	blocks_x = num_buckets;
	blocks_y = 1;
	arrays_per_block = qroot_batch_size;

	if (blocks_x * blocks_y < target_blocks) {
		uint32 target_y = MAX(1, target_blocks / blocks_x);

		arrays_per_block = MAX(5, qroot_batch_size / target_y);
		arrays_per_block = MIN(SPECIALQ_BATCH_SIZE, 
					arrays_per_block);
		blocks_y = (qroot_batch_size + arrays_per_block - 1) / 
				arrays_per_block;

		/* avoid making the last y block too small */
		if (blocks_y > 1) {
			uint32 rem = qroot_batch_size % arrays_per_block;
			if (rem > 0 && rem < arrays_per_block / 2) {
				arrays_per_block += (arrays_per_block / 2) / 
						(blocks_y - 1);
				blocks_y = (qroot_batch_size + 
						arrays_per_block - 1) / 
						arrays_per_block;
			}
		}
	}

	CUDA_TRY(cuMemsetD32Async(collision_list, 0, 1, t->stream))

	/* format kernel args and launch */

	args[0] = &t->gpu_key_prefix;
	args[1] = &xpose_array;
	args[2] = &collision_list;
	args[3] = &t->collision_list_size;
	args[4] = &t->gpu_found_array;
	args[5] = &max_out_array_size;
	args[6] = &num_subarrays;
	args[7] = &bucket_bits;
	args[8] = &prefix_bits;
	args[9] = &qroot_batch_size;
	args[10] = &arrays_per_block;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		blocks_x, blocks_y, 1, threads_x, 1, 1, 
		0, t->stream, args, NULL))

#ifdef GPU_DEBUG
	printf("bucket_pass2: %u arrays of %u keys, blocks %u x %u qbatch %u\n", 
		qroot_batch_size, max_out_array_size,
		blocks_y, blocks_x, arrays_per_block);
#endif
}

/*------------------------------------------------------------------------*/
static void
handle_bucket_recover(
	uint32 qroot_batch_start,
	uint32 qroot_batch_size,
	uint32 max_out_array_size,
	uint32 num_subarrays,
	uint32 bucket_bits,
	uint32 prefix_bits,
	uint32 loc_shift,
	gpu_launch_t * gpu_kernel,
	uint32 target_blocks,
	device_thread_data_t *t)
{
	void *args[GPU_MAX_KERNEL_ARGS];
	uint32 threads_x = TRANSFORM_NUM_THREADS; 
	CUdeviceptr collision_list = get_collision_list(t,
					qroot_batch_size, num_subarrays,
					bucket_bits);

	/* the number of collisions is only known on the GPU, 
	   so launch enough blocks to fill the card and have 
	   each block loop over its share of collisions. Blocks
	   with nothing to do exit immediately */

	args[0] = &t->gpu_key;
	args[1] = &t->gpu_data;
	args[2] = &t->gpu_collision_scratch; /* pass 1 bucket offsets */
	args[3] = &collision_list;
	args[4] = &t->collision_list_size;
	args[5] = &max_out_array_size;
	args[6] = &num_subarrays;
	args[7] = &bucket_bits;
	args[8] = &prefix_bits;
	args[9] = &loc_shift;
	args[10] = &qroot_batch_start;
	args[11] = &t->gpu_found_array;

	CUDA_TRY(cuLaunchKernel(gpu_kernel->kernel_func,
		target_blocks, 1, 1, threads_x, 1, 1, 
		0, t->stream, args, NULL))

#ifdef GPU_DEBUG
	printf("bucket_recover: blocks %u\n", target_blocks);
#endif
}

/*------------------------------------------------------------------------*/
/* how the collision search handles key arrays of a given
   maximum size; computed in one place, so that sizing the
   batches and running them cannot disagree */

typedef struct {
	gpu_launch_t *search_kernel;   /* direct hash search, or NULL */
	gpu_launch_t *pass1_kernel;    /* bucket sort, or NULL */
	gpu_launch_t *recover_kernel;
	uint32 bucket_bits;
	uint32 num_subarrays;
	uint32 max_subarray_size;
	uint32 prefix_bits;
	uint32 loc_shift;
} collision_plan_t;

static void
plan_collision_search(uint32 max_out_array_size,
		uint32 key_bits,
		device_data_t *dd,
		device_thread_data_t *t,
		collision_plan_t *plan)
{
	uint32 num_buckets;
	uint32 subarray_size;
	uint32 num_subarrays;
	uint32 max_subarray_size;
	uint32 prefix_bits;
	uint32 loc_shift = 0;
	uint32 bucket_bits = 5;

	memset(plan, 0, sizeof(collision_plan_t));

	/* choose the collision search. Measurements on a 
	   Quadro P1000 (sm_61) found:

	   - for keys of up to 32 bits, the direct hash search
	     beats the bucket sort for arrays of at least 7000 
	     keys (no larger 32-bit arrays were available)

	   - pass 2 of the bucket sort loses collisions abruptly
	     once a bucket holds too many keys, because its fixed
	     size overflow list fills up. With 15-bit stage 1 
	     tables and a 1000-entry list there were no losses 
	     at 5300 keys per bucket and heavy losses at 8700 
	     (a simple model puts the limit near 6400). Fewer 
	     buckets are otherwise faster, so use the fewest 
	     buckets that stay below MAX_BUCKET_KEYS; pass 2 
	     reports any entries it drops */

	if (key_bits <= 32) {
		if (max_out_array_size < 8192) {
			plan->search_kernel = t->launch +
					GPU_COLLISION_UNSORT32_SMALL;
			return;
		}
		else if (dd->gpu_info->compute_version_major >= 7 &&
			max_out_array_size < 30000) {
			plan->search_kernel = t->launch +
					GPU_COLLISION_UNSORT32_LARGE;
			return;
		}
		plan->pass1_kernel = t->launch + GPU_BUCKET_PASS1_32;
		plan->recover_kernel = t->launch + GPU_BUCKET_RECOVER_32;
	}
	else {
		plan->pass1_kernel = t->launch + GPU_BUCKET_PASS1_64;
		plan->recover_kernel = t->launch + GPU_BUCKET_RECOVER_64;
	}

	while (bucket_bits < MAX_BUCKET_BITS &&
			(max_out_array_size >> bucket_bits) >
			MAX_BUCKET_KEYS) {
		bucket_bits++;
	}
	num_buckets = 1 << bucket_bits;

	/* pass 1 sorts each subarray in shared memory, so 
	   subarrays can be no larger than PASS1_CACHE_KEYS.
	   Pass 2 runs fastest when each bucket of a subarray 
	   averages about 32 keys, and runs much slower when 
	   subarrays are smaller than that */

	subarray_size = MIN(32 * num_buckets, PASS1_CACHE_KEYS);
	num_subarrays = (max_out_array_size + subarray_size - 1) / 
				subarray_size;
	num_subarrays = MIN(num_subarrays, MAX_SUBARRAYS);

	/* pass 1 stores a prefix of each key above the bucket
	   bits, and uses the rest of the word for the location
	   of the key in its subarray, shifted right by loc_shift.
	   Choose a single loc_shift for the whole batch, so that
	   the location of any key in the largest possible
	   subarray fits; pass 1 and the recovery of collisions
	   then cannot disagree about it */

	prefix_bits = MIN(28, key_bits - bucket_bits);
	max_subarray_size = (max_out_array_size + num_subarrays - 1) / 
				num_subarrays;
	while ((max_subarray_size - 1) >> loc_shift >=
			(uint32)1 << (32 - prefix_bits)) {
		loc_shift++;
	}

	plan->bucket_bits = bucket_bits;
	plan->num_subarrays = num_subarrays;
	plan->max_subarray_size = max_subarray_size;
	plan->prefix_bits = prefix_bits;
	plan->loc_shift = loc_shift;
}

/*------------------------------------------------------------------------*/
static uint32
get_collision_list_size(device_thread_data_t *t,
		collision_plan_t *plan,
		uint32 max_out_array_size,
		uint32 num_arrays)
{
	double expected;

	/* size the list of pass 2 collisions. For random keys,
	   the expected number of pairs of matching prefixes in a
	   key array of size n is n^2/2 divided by 2^(bucket_bits +
	   prefix_bits). Real key arrays have many more than that
	   (up to 70x more in experiments), so leave a lot of room;
	   if the list ever overflows, check_found_array enlarges
	   the minimum size used here */

	expected = ldexp((double)max_out_array_size * 
			max_out_array_size / 2, 
			-(int32)(plan->bucket_bits + plan->prefix_bits));
	expected = MIN(256 * expected * num_arrays,
			MAX_COLLISION_LIST_SIZE);
	return MAX(t->min_collision_list_size, (uint32)expected);
}

/*------------------------------------------------------------------------*/
/* the scratch space for the bucket sort holds the offsets
   of each bucket in each subarray, their transpose, and
   the list of pass 2 collisions */

static size_t
get_bucket_scratch_size(collision_plan_t *plan,
		uint32 num_arrays,
		uint32 collision_list_size)
{
	if (plan->pass1_kernel == NULL)
		return 0;

	return 2 * sizeof(uint32) * num_arrays *
		((size_t)plan->num_subarrays << plan->bucket_bits) +
		sizeof(collision_t) * collision_list_size;
}

/*------------------------------------------------------------------------*/
static void
handle_final(
	uint32 qroot_batch_start,
	uint32 qroot_batch_size,
	uint32 max_out_array_size,
	uint32 key_bits,
	uint32 target_blocks,
	device_data_t * dd,
	device_thread_data_t *t)
{
	float elapsed_ms;
	collision_plan_t plan;
	uint32 bucket_bits;
	uint32 num_subarrays;
	uint32 max_subarray_size;
	uint32 prefix_bits;
	uint32 loc_shift;

	plan_collision_search(max_out_array_size, key_bits, dd, t, &plan);
	bucket_bits = plan.bucket_bits;
	num_subarrays = plan.num_subarrays;
	max_subarray_size = plan.max_subarray_size;
	prefix_bits = plan.prefix_bits;
	loc_shift = plan.loc_shift;

	if (plan.pass1_kernel != NULL) {

		/* allocate scratch space if necessary */

		size_t scratch_size;

		t->collision_list_size = get_collision_list_size(t, &plan,
					max_out_array_size, qroot_batch_size);
		scratch_size = get_bucket_scratch_size(&plan, 
					qroot_batch_size, t->collision_list_size);

		if (t->collision_scratch_alloc < scratch_size) {
			t->collision_scratch_alloc = scratch_size * 11 / 10;
			CUDA_TRY(cuMemFree(t->gpu_collision_scratch))
			CUDA_TRY(cuMemAlloc(&t->gpu_collision_scratch,
					t->collision_scratch_alloc))
		}

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif

		handle_bucket_pass1(qroot_batch_size,
				max_out_array_size,
				num_subarrays,
				bucket_bits,
				prefix_bits, loc_shift,
				max_subarray_size,
				plan.pass1_kernel,
				target_blocks, t);

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
				t->debug_start_event, t->debug_end_event))
		printf("bucket1 %.3f ms\n", elapsed_ms);
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif

		handle_transpose(qroot_batch_size, 
				num_subarrays,
				bucket_bits, 
				t->launch + GPU_TRANSPOSE_32,
				target_blocks, t);

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
				t->debug_start_event, t->debug_end_event))
		printf("xpose %.3f ms\n", elapsed_ms);
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif

		handle_bucket_pass2(qroot_batch_size,
				max_out_array_size,
				num_subarrays,
				bucket_bits,
				prefix_bits,
				t->launch + GPU_BUCKET_PASS2,
				target_blocks, t);

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
				t->debug_start_event, t->debug_end_event))
		printf("bucket2 %.3f ms\n", elapsed_ms);
		check_bucket2(qroot_batch_size, num_subarrays,
				bucket_bits, t);
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif

		handle_bucket_recover(qroot_batch_start,
				qroot_batch_size,
				max_out_array_size,
				num_subarrays,
				bucket_bits,
				prefix_bits, loc_shift,
				plan.recover_kernel,
				target_blocks, t);

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms,
				t->debug_start_event, t->debug_end_event))
		printf("recover %.3f ms\n", elapsed_ms);
#endif
	}
	else {
#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif
		handle_collision_search(qroot_batch_start,
				qroot_batch_size, max_out_array_size,
				plan.search_kernel, target_blocks, t);

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
				t->debug_start_event, t->debug_end_event))
		printf("collision %.3f ms\n", elapsed_ms);
#endif
	}
}

/*------------------------------------------------------------------------*/
static uint32
handle_special_q_batch(task_data_t *task, uint32 threadid,
		q_soa_t * q_soa, uint32 qroot_batch_size, 
		uint32 q_search_array_size, uint32 sort_key_bits)
{
	float elapsed_ms;
	msieve_obj * obj = task->obj;
	stage1_sieve_data_t *d = task->d;
	device_data_t *dd = (device_data_t *)d->hw_data;
	stage1_sieve_thread_data_t *t0 = d->threads + threadid;
	device_thread_data_t *t = (device_thread_data_t *)t0->hw_thread_data;
	p_soa_array_t *p_array = t->p_array;
	uint32 target_blocks = 8 * dd->gpu_info->num_compute_units;
	uint32 qroot_batch_start = 0;

	CUDA_TRY(cuEventRecord(t->start_event, t->stream))

	q_soa_copy(q_soa, t->stream);

	/* compute modular inverses of all the q */

	if (p_array->soa16.num_p > 0) {
		handle_batch_invert(&p_array->soa16, q_soa,
				t->launch + ((q_soa->sizeof_q == 4) ?
					GPU_BATCH_INVERT_P16_Q32 :
					GPU_BATCH_INVERT_P16_Q64),
				target_blocks, t->stream);
	}
	if (p_array->soa32.num_p > 0) {
		handle_batch_invert(&p_array->soa32, q_soa,
				t->launch + ((q_soa->sizeof_q == 4) ?
					GPU_BATCH_INVERT_P32_Q32 :
					GPU_BATCH_INVERT_P32_Q64),
				target_blocks, t->stream);
	}

	/* transform the roots of each q in batches */

	while (qroot_batch_start < q_soa->num_roots) {
		uint32 curr_batch_size = MIN(qroot_batch_size,
				q_soa->num_roots - qroot_batch_start);

		/* if the final batch will be too small,
		   shrink the second-to-last batch */

		if (qroot_batch_start + curr_batch_size < 
				q_soa->num_roots &&
		    q_soa->num_roots - qroot_batch_start <
				qroot_batch_size * 3 / 2) {
			curr_batch_size = qroot_batch_size * 3 / 4;
		}

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_start_event, t->stream))
#endif
		/* zero out the sizes of the current batch of arrays */

		CUDA_TRY(cuMemsetD32Async(t->gpu_array_size, 0, 
					curr_batch_size, t->stream))

		/* transform current batch; if all the p are less than
		   2^16 then the search arrays can be half the size */

		if (p_array->soa16.num_p > 0) {
			uint32 which_kernel = (q_soa->sizeof_q == 4) ?
						GPU_TRANSFORM_P16_Q32_K32_D16 :
						GPU_TRANSFORM_P16_Q64_K32_D16;
			if (p_array->soa32.num_p > 0) {
				which_kernel = (q_soa->sizeof_q == 4) ?
						GPU_TRANSFORM_P16_Q32_K64_D32 :
						GPU_TRANSFORM_P16_Q64_K64_D32;
			}
			handle_transform(&p_array->soa16, q_soa,
					t->launch + which_kernel,
					qroot_batch_start, 
					curr_batch_size,
					q_search_array_size,
					p_array->sieve_size,
					target_blocks, 
					t);
		}
		if (p_array->soa32.num_p > 0) {
			handle_transform(&p_array->soa32, q_soa,
					t->launch + ((q_soa->sizeof_q == 4) ?
						GPU_TRANSFORM_P32_Q32_K64_D32 :
						GPU_TRANSFORM_P32_Q64_K64_D32),
					qroot_batch_start, 
					curr_batch_size,
					q_search_array_size,
					p_array->sieve_size,
					target_blocks, 
					t);
		}

#ifdef GPU_DEBUG
		CUDA_TRY(cuEventRecord(t->debug_end_event, t->stream))
		CUDA_TRY(cuEventSynchronize(t->debug_end_event))
		CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
				t->debug_start_event, t->debug_end_event))
		printf("transform %.3f ms\n", elapsed_ms);
#endif

		handle_final(qroot_batch_start, curr_batch_size, 
				q_search_array_size, sort_key_bits, 
				target_blocks, dd, t);

		qroot_batch_start += curr_batch_size;

		if ((obj->flags & MSIEVE_FLAG_STOP_SIEVING) ||
		    task->d->deadline_hit)
			break;
	}

	check_found_array(task, threadid, q_soa);

	CUDA_TRY(cuEventRecord(t->end_event, t->stream))
	wait_for_event(t->end_event);
	CUDA_TRY(cuEventElapsedTime(&elapsed_ms, 
			t->start_event, t->end_event))
	printf("full batch %.3f ms\n", elapsed_ms);

	/* the host thread sleeps while waiting for the GPU, so
	   its CPU time does not include the time the GPU spends
	   on this batch; add that time separately so it counts
	   against the search deadlines. Batches take up to a few
	   seconds even for the largest inputs, so if one appears
	   to take more than a minute then assume the system was
	   suspended and ignore it */

	if (elapsed_ms > 0 && elapsed_ms < 60000)
		t->gpu_elapsed += elapsed_ms / 1000;
	return (obj->flags & MSIEVE_FLAG_STOP_SIEVING) || 
		task->d->deadline_hit;
}

/*------------------------------------------------------------------------*/
void
gpu_thread_data_init(void *data, int threadid)
{
	uint32 i;
	uint32 num_kernels = NUM_GPU_FUNCTIONS;
	stage1_sieve_data_t *sd = (stage1_sieve_data_t *)data;
	device_data_t *d = (device_data_t *)(sd->hw_data);
	device_thread_data_t *t = (device_thread_data_t *)xcalloc(1,
					sizeof(device_thread_data_t));

	/* every thread needs its own context; making all
	   threads share the same context causes problems
	   with the sort engine, because apparently it
	   changes the GPU cache size on the fly */

	CUDA_TRY(cuCtxCreate(&t->gpu_context, 
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000 /* API change */
			NULL,
#endif
			CU_CTX_BLOCKING_SYNC,
			d->gpu_info->device_handle))

	/* load GPU kernels */

	if (d->gpu_info->compute_version_major == 5) {
		if (d->gpu_info->compute_version_minor < 2)
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm50.ptx"))
		else
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm52.ptx"))
	}
	else if (d->gpu_info->compute_version_major == 6) {
		if (d->gpu_info->compute_version_minor < 1)
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm60.ptx"))
		else
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm61.ptx"))
	}
	else if (d->gpu_info->compute_version_major == 7) {
		if (d->gpu_info->compute_version_minor < 5)
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm70.ptx"))
		else
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm75.ptx"))
	}
	else if (d->gpu_info->compute_version_major == 8) {
		if (d->gpu_info->compute_version_minor < 6)
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm80.ptx"))
		else if (d->gpu_info->compute_version_minor < 9)
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm86.ptx"))
		else
			CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm89.ptx"))
	}
	else if (d->gpu_info->compute_version_major > 8) {
		CUDA_TRY(cuModuleLoad(&t->gpu_module, "stage1_core_sm89.ptx"))
	}
	else {
		printf("sorry, Nvidia doesn't want to support your card\n");
		logprintf(sd->obj, "sorry, Nvidia doesn't want to support your card\n");
		exit(-1);
	}

	t->launch = (gpu_launch_t *)xmalloc(NUM_GPU_FUNCTIONS *
				sizeof(gpu_launch_t));

	/* medium size collision search uses CUDA instructions that are only
	   available on capability 7.0+ */

	if (d->gpu_info->compute_version_major < 7)
		num_kernels--; 

	for (i = 0; i < num_kernels; i++) {
		gpu_launch_init(t->gpu_module, gpu_kernel_names[i],
				t->launch + i);
		if (threadid == 0) {
			logprintf(sd->obj, "kernel %s: %u regs, %u smem\n",
					gpu_kernel_names[i],
					t->launch[i].num_regs,
					t->launch[i].static_shared_mem);
		}
	}

	/* threads each send a stream of kernel calls */

	CUDA_TRY(cuStreamCreate(&t->stream, 0))

	/* set up found array */

	CUDA_TRY(cuMemAlloc(&t->gpu_found_array, sizeof(found_t) *
			FOUND_ARRAY_SIZE))

	/* the found array must be in pinned memory; a copy from
	   the GPU to pageable memory does not return until the
	   whole stream has finished, and some drivers spin while
	   waiting for that */

	CUDA_TRY(cuMemAllocHost((void **)&t->found_array, 
			sizeof(found_t) * FOUND_ARRAY_SIZE))

	CUDA_TRY(cuMemsetD8(t->gpu_found_array, 0, sizeof(found_t)))
	t->min_collision_list_size = MIN_COLLISION_LIST_SIZE;

	/* set up root generation arrays */

	t->p_array = p_soa_array_init();
	t->q_array = specialq_array_init();

	CUDA_TRY(cuEventCreate(&t->start_event, CU_EVENT_BLOCKING_SYNC))
	CUDA_TRY(cuEventCreate(&t->end_event, CU_EVENT_BLOCKING_SYNC))
#ifdef GPU_DEBUG
	CUDA_TRY(cuEventCreate(&t->debug_start_event, CU_EVENT_BLOCKING_SYNC))
	CUDA_TRY(cuEventCreate(&t->debug_end_event, CU_EVENT_BLOCKING_SYNC))
#endif

	sd->threads[threadid].hw_thread_data = t;
}

/*------------------------------------------------------------------------*/
void
gpu_thread_data_free(void *data, int threadid)
{
	stage1_sieve_data_t *sd = (stage1_sieve_data_t *)data;
	device_data_t *d = (device_data_t *)(sd->hw_data);
	device_thread_data_t *t = sd->threads[threadid].hw_thread_data;

	CUDA_TRY(cuEventDestroy(t->start_event))
	CUDA_TRY(cuEventDestroy(t->end_event))
#ifdef GPU_DEBUG
	CUDA_TRY(cuEventDestroy(t->debug_start_event))
	CUDA_TRY(cuEventDestroy(t->debug_end_event))
#endif

	CUDA_TRY(cuMemFree(t->gpu_array_size))
	CUDA_TRY(cuMemFree(t->gpu_all_indata))
	CUDA_TRY(cuMemFree(t->gpu_collision_scratch))
	CUDA_TRY(cuStreamDestroy(t->stream))

	CUDA_TRY(cuMemFreeHost(t->found_array))
	CUDA_TRY(cuMemFree(t->gpu_found_array))

	free(t->launch);

	p_soa_array_free(t->p_array);
	specialq_array_free(t->q_array);

	CUDA_TRY(cuCtxDestroy(t->gpu_context)) 
	free(t);
}

/*------------------------------------------------------------------------*/
void *
gpu_sieve_data_init(msieve_obj *obj, uint32 num_threads)
{
	device_data_t *d;
	gpu_config_t gpu_config;
	gpu_info_t *gpu_info;
	size_t gpu_mem;

	gpu_init(&gpu_config);
	if (gpu_config.num_gpu == 0) {
		printf("error: no CUDA-enabled GPUs found\n");
		exit(-1);
	}
	if (obj->which_gpu >= (uint32)gpu_config.num_gpu) {
		printf("error: GPU %u does not exist "
			"or is not CUDA-enabled\n", obj->which_gpu);
		exit(-1);
	}

	d = (device_data_t *)xcalloc(1, sizeof(device_data_t));

	d->gpu_info = gpu_info = (gpu_info_t *)xmalloc(sizeof(gpu_info_t));
	memcpy(gpu_info, gpu_config.info + obj->which_gpu,
			sizeof(gpu_info_t)); 

	logprintf(obj, "using GPU %u (%s)\n", obj->which_gpu, gpu_info->name);
	logprintf(obj, "selected card has CUDA arch %d.%d\n",
			gpu_info->compute_version_major,
			gpu_info->compute_version_minor);

	gpu_mem = 0.3 * d->gpu_info->global_mem_size;
	if (obj->nfs_args != NULL) {

		char *tmp = strstr(obj->nfs_args, "gpu_mem_mb=");
		if (tmp != NULL) {
			size_t m = strtoul(tmp + 11, NULL, 10);

			gpu_mem = MIN(d->gpu_info->global_mem_size,
					m * 1048576);
			gpu_mem = MAX(10 * 1048576, gpu_mem);
			logprintf(obj, "setting max GPU mem use to %.1lf MB\n",
					(double)gpu_mem / 1048576);
		}
	}

	/* Each GPU thread gets an equal share of the total memory
	   used on the card */

	d->max_collision_workspace = gpu_mem / num_threads;
	return d;
}

/*------------------------------------------------------------------------*/
void gpu_sieve_data_free(void *gpu_data)
{
	device_data_t *d = (device_data_t *)gpu_data;

	free(d->gpu_info);
	free(d);
}

/*------------------------------------------------------------------------*/
void
stage1_specialq_gpu(task_data_t *task, uint32 threadid,
		uint64 special_q_min, uint64 special_q_max, 
		uint64 special_q_start,
		uint32 p_min, uint32 p_max,
		stage1_trial_t *trial)
{
	uint32 quit = 0;
	uint32 all_q_done = 0;
	uint32 wrapped = 0;
	uint32 trial_batches = 0;
	double trial_cpu = 0;
	double trial_gpu = 0;
	uint32 num_p, num_p_roots;
	uint32 q_batch_size;
	uint32 q_search_array_size;
	uint32 sort_key_bits;
	size_t collision_bytes;
	collision_plan_t plan;
	uint64 sieve_size;

	stage1_sieve_data_t *d = task->d;
	device_data_t *dd = (device_data_t *)d->hw_data;
	poly_coeff_t *c = task->c;
	stage1_sieve_thread_data_t *t0 = d->threads + threadid;
	device_thread_data_t *t = (device_thread_data_t *)t0->hw_thread_data;

	void *p_fb = t0->sieve_p_fb;
	void *q_fb = t0->sieve_q_fb;
	p_soa_array_t *p_array = t->p_array;
	specialq_array_t *sq = t->q_array;
	double cpu_start_time = get_thread_cpu_time();
	double last_cpu = cpu_start_time;
	double last_gpu = 0;
	double curr_cpu;
	double elapsed = 0;

	t->gpu_elapsed = 0;

	/* we will be looking for collisions by sorting the
	   offsets of the progressions that land in a sieve
	   starting at -sieve_size / 2 */

	sieve_size = stage1_sieve_size(c, p_min, p_max);

	/* build all the arithmetic progressions */

	p_soa_array_reset(p_array, sieve_size);
	sieve_fb_reset(p_fb, p_min, p_max, 1, MAX_ROOTS);
	while (sieve_fb_next(p_fb, c, store_p_soa,
			p_array) != P_SEARCH_DONE) {
		;
	}

	num_p = p_array->soa16.num_p + p_array->soa32.num_p;
	num_p_roots = p_array->soa16.num_roots + 
			p_array->soa32.num_roots;
	if (num_p_roots == 0) {
		stage1_add_elapsed(d, get_thread_cpu_time() - cpu_start_time);
		return;
	}

	/* copy to GPU once */

	p_soa_array_start(p_array, t->stream);
#if 1
	printf("pprogs: %u+%u=%u entries, %u+%u=%u roots\n", 
		p_array->soa16.num_p, p_array->soa32.num_p, 
		num_p,
		p_array->soa16.num_roots, p_array->soa32.num_roots, 
		num_p_roots);
#endif
	/* we need to be sorting many sieve arrays in order
	   to get maximum throughput

	   First find the maximum number of bits in sort keys */

	sort_key_bits = 64;
	while (!(sieve_size & ((uint64)1 << (sort_key_bits - 1))))
		sort_key_bits--;

	/* p of 32 bits always produce 64-bit keys, even if the
	   sieve is small enough for 32-bit keys */

	if (p_array->soa32.num_p > 0)
		sort_key_bits = MAX(sort_key_bits, 33);

	/* another limit on the number of special-q is the
	   size of the array we want to sort. When p_min
	   is about half of p_max, each root in the p batch
	   will yield anywhere between 1 to 4 offsets less
	   than sieve_size for each special-q; on average a root
	   of p has sieve_size / p^2 offsets in the sieve, which
	   is about 2.5 - 3 for a sieve of size p_max^2 but can
	   be much smaller for a sieve that only covers useful
	   corrections (see stage1_sieve_size). Earlier 
	   versions of this code assumed just one offset per root, 
	   which allows simple GPU code but requires several
	   times as many special-q values for a given number 
	   of collisions. Especially as inputs get larger the 
	   collision rate drops very rapidly, and increasing the
	   number of offsets by 2.5x inceases the probability of
	   a collision 6.25x due to the birthday paradox. So 
	   throughput will probably be higher if we do the 
	   work to find all the offsets we are entitled to */

	/* entries that do not fit in an array are dropped, so
	   leave some room above the average */

	q_search_array_size = 1.1 * (expected_offsets(&p_array->soa16, 
					sieve_size) +
				expected_offsets(&p_array->soa32, 
					sieve_size)) + 1000;

	/* we have enough information to decide on the size
	   of a single batch. The initial problem setup needs
	   either a 32-bit key/16-bit p or 64-bit key / 32-bit p,
	   and the collision search works on a 32-bit prefix of 
	   each key. The bucket sort also needs scratch space that
	   grows with the number of key arrays, plus a list of
	   collisions; use the largest batch that fits */

	collision_bytes = (sort_key_bits <= 32) ? 
			(sizeof(uint32) + sizeof(uint16) +
			 sizeof(uint32)) :
			(sizeof(uint64) + sizeof(uint32) +
			 sizeof(uint32));

	plan_collision_search(q_search_array_size, sort_key_bits, 
				dd, t, &plan);
	q_batch_size = dd->max_collision_workspace / 
			(collision_bytes * q_search_array_size);
	while (q_batch_size > 1 &&
		(size_t)q_batch_size * q_search_array_size * 
			collision_bytes +
		get_bucket_scratch_size(&plan, q_batch_size,
			get_collision_list_size(t, &plan, 
				q_search_array_size, q_batch_size)) >
		dd->max_collision_workspace) {
		q_batch_size -= MAX(1, q_batch_size / 256);
	}
	
	/* set up the collision arrays */

	if (t->indata_alloc < q_batch_size * 
			q_search_array_size * collision_bytes) {
		t->indata_alloc = q_batch_size * 
				q_search_array_size * collision_bytes *
				11 / 10;
		CUDA_TRY(cuMemFree(t->gpu_all_indata))
		CUDA_TRY(cuMemAlloc(&t->gpu_all_indata, 
				t->indata_alloc))
	}
	t->gpu_key = t->gpu_all_indata;
	t->gpu_key_prefix = t->gpu_key + q_batch_size * 
			q_search_array_size * ((sort_key_bits <= 32) ? 
			sizeof(uint32) : sizeof(uint64));
	t->gpu_data = t->gpu_key_prefix + q_batch_size * 
			q_search_array_size * sizeof(uint32);

	if (t->num_gpu_arrays_alloc < q_batch_size) {
		t->num_gpu_arrays_alloc = 3 * q_batch_size / 2;
		CUDA_TRY(cuMemFree(t->gpu_array_size))
		CUDA_TRY(cuMemAlloc(&t->gpu_array_size, 
				t->num_gpu_arrays_alloc * sizeof(uint32)))
	}

#if 1
	printf("max q batch %u q array size %u\n", 
			q_batch_size, q_search_array_size);
#endif
	/* initialize special-q factory, starting from
	   special_q_start; when that reaches special_q_max, 
	   the factory restarts from special_q_min */

	sieve_fb_reset(q_fb, special_q_start, 
			special_q_max, d->q_min_roots, MAX_ROOTS);

	/* for a trial search, compute the expected yield and 
	   time the search from here on; arrays that are too 
	   small are not worth a trial */

	if (trial != NULL) {
		stage1_yield_t y;

		stage1_yield_init(&y, p_min, p_max);
		add_yield(&y, &p_array->soa16);
		add_yield(&y, &p_array->soa32);
		stage1_yield_finish(&y, c, sieve_size, 
				&trial->entries, &trial->collisions);

		if (trial->entries < MIN_TRIAL_ENTRIES)
			all_q_done = 1;

		trial_cpu = get_thread_cpu_time();
		trial_gpu = t->gpu_elapsed;
	}

	while (!quit && !all_q_done && !d->deadline_hit) {

		uint32 batch_roots;

		specialq_array_reset(sq);

		while (sq->soa32.num_q + 
				sq->soa64.num_q < SPECIALQ_BATCH_SIZE ||
			sq->soa32.num_roots +
				sq->soa64.num_roots < q_batch_size) {
			if (sieve_fb_next(q_fb, c,
				store_specialq, sq) == P_SEARCH_DONE) {

				if (!wrapped && 
				    special_q_start > special_q_min) {
					sieve_fb_reset(q_fb, special_q_min, 
							special_q_start - 1, 
							d->q_min_roots, 
							MAX_ROOTS);
					wrapped = 1;
					continue;
				}
				all_q_done = 1;
				break;
			}
		}
		batch_roots = sq->soa32.num_roots + sq->soa64.num_roots;
		if (batch_roots == 0)
			break;
#if 1
		printf("q batch %u+%u=%u, q roots %u+%u=%u x %u-bit\n",
			sq->soa32.num_q, sq->soa64.num_q,
			sq->soa32.num_q + sq->soa64.num_q,
			sq->soa32.num_roots, sq->soa64.num_roots,
			sq->soa32.num_roots + sq->soa64.num_roots,
			sort_key_bits);
#endif
		if (sq->soa32.num_q > 0) {
			quit |= handle_special_q_batch(task, threadid, 
						&sq->soa32, q_batch_size, 
						q_search_array_size, 
						sort_key_bits);
		}
		if (!quit && sq->soa64.num_q > 0) {
			quit |= handle_special_q_batch(task, threadid, 
						&sq->soa64, q_batch_size, 
						q_search_array_size, 
						sort_key_bits);
		}

		/* add this batch's CPU and GPU time to the shared 
		   total, which stops all threads once it passes 
		   the search deadline */

		curr_cpu = get_thread_cpu_time();
		elapsed = curr_cpu - cpu_start_time + t->gpu_elapsed;
		quit |= stage1_add_elapsed(d, curr_cpu - last_cpu + 
					t->gpu_elapsed - last_gpu);
		last_cpu = curr_cpu;
		last_gpu = t->gpu_elapsed;

		if (task->coeff_deadline > 0 && 
		    task->coeff_used + elapsed > task->coeff_deadline)
			quit = 1;

		/* a search at the default size of special-q ends 
		   once the automatic choice is available */

		if (STOP_FOR_TUNING(task)) {
			task->stopped_for_tuning = 1;
			quit = 1;
		}

		if (trial != NULL) {
			trial->num_qroots += batch_roots;
			trial->elapsed = curr_cpu - trial_cpu + 
					t->gpu_elapsed - trial_gpu;
			if (++trial_batches >= 2 && 
			    trial->elapsed >= trial->time_limit)
				quit = 1;
		}
	}

	/* account for time since the last batch, if the loop
	   ended early */

	curr_cpu = get_thread_cpu_time();
	stage1_add_elapsed(d, curr_cpu - last_cpu + t->gpu_elapsed - last_gpu);

	elapsed = curr_cpu - cpu_start_time + t->gpu_elapsed;
	task->coeff_used += elapsed;
	t0->cumulative_elapsed += elapsed;

	if (t->pass2_dropped > 0) {
		logprintf(task->obj, "warning: bucket sort pass 2 dropped "
				"%" PRIu64 " entries; some collisions were missed\n",
				t->pass2_dropped);
		t->pass2_dropped = 0;
	}
}

