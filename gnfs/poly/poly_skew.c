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

#include "poly_skew.h"

/*------------------------------------------------------------------*/
/* the stage 1 and stage 2 callbacks run in worker threads, 
   several at a time, so shared output is guarded by a mutex */

typedef struct {
	FILE *fp;
	mutex_t mutex;
} locked_file_t;

static void
locked_file_open(locked_file_t *f, char *name, char *mode)
{
	f->fp = fopen(name, mode);
	mutex_init(&f->mutex);
}

static void
locked_file_close(locked_file_t *f)
{
	fclose(f->fp);
	mutex_free(&f->mutex);
}

/*------------------------------------------------------------------*/
/* callback for root optimization */

typedef struct {
	FILE *all_poly_file;
	FILE *lattice_file;
	poly_config_t *config;
	mutex_t mutex;  /* guards the files and config */
} rootopt_callback_data_t;

#ifdef ROOT_LATTICE_DEBUG
static void
lattice_callback(void *extra, const char *record)
{
	rootopt_callback_data_t *data = (rootopt_callback_data_t *)extra;

	mutex_lock(&data->mutex);
	fprintf(data->lattice_file, "%s\n", record);
	fflush(data->lattice_file);
	mutex_unlock(&data->mutex);
}
#endif

static void
rootopt_callback(void *extra, uint32 degree, 
		mpz_t * coeff1, mpz_t * coeff2,
		double skewness, double size_score,
		double root_score, double combined_score,
		uint32 num_real_roots)
{
	uint32 i;
	poly_select_t poly;
	mpz_poly_t *rpoly;
	mpz_poly_t *apoly;
	rootopt_callback_data_t *data = (rootopt_callback_data_t *)extra;
	poly_config_t *config = data->config;

	memset(&poly, 0, sizeof(poly_select_t));
	rpoly = &poly.rpoly;
	apoly = &poly.apoly;
	mpz_poly_init(rpoly);
	mpz_poly_init(apoly);

	rpoly->degree = 1;
	for (i = 0; i <= 1; i++)
		mpz_set(rpoly->coeff[i], coeff2[i]);

	apoly->degree = degree;
	for (i = 0; i <= degree; i++)
		mpz_set(apoly->coeff[i], coeff1[i]);

	poly.root_score = root_score;
	poly.size_score = size_score;
	poly.combined_score = combined_score;
	poly.skewness = skewness;

	/* the scores above come from the root sieve's ranking
	   integrator (MURPHY_EPS); redo them to reporting accuracy */

	analyze_poly(config, &poly);
	size_score = poly.size_score;
	root_score = poly.root_score;
	combined_score = poly.combined_score;
	num_real_roots = poly.num_real_roots;

	mutex_lock(&data->mutex);

	printf("save %le %.4lf %.2lf %le rroots %u\n", size_score,
			root_score, skewness, combined_score,
			num_real_roots);

	fprintf(data->all_poly_file, 
		"# norm %le alpha %lf e %.3le rroots %u\nskew: %.2lf\n", 
		size_score, root_score, combined_score, 
		num_real_roots, skewness);
	for (i = 0; i <= degree; i++)
		gmp_fprintf(data->all_poly_file, "c%u: %Zd\n", i, coeff1[i]);
	for (i = 0; i <= 1; i++)
		gmp_fprintf(data->all_poly_file, "Y%u: %Zd\n", i, coeff2[i]);
	fflush(data->all_poly_file);

	save_poly(config, &poly);

	mutex_unlock(&data->mutex);

	mpz_poly_free(rpoly);
	mpz_poly_free(apoly);
}

/*------------------------------------------------------------------*/
/* callback for size optimization alone; when root optimization
   also runs, stage 2 passes polynomials on to it internally */

static void sizeopt_callback_log(uint32 deg, 
				mpz_t *alg_coeffs, mpz_t *rat_coeffs, 
				double sizeopt_norm, double projective_alpha, 
				double eff_norm, void *extra)
{
	uint32 i;
	locked_file_t *mfile = (locked_file_t *)extra;

	/* the score written out is the effective norm the size
	   bound applies to, not the plain norm */

	(void)sizeopt_norm;
	mutex_lock(&mfile->mutex);

	for (i = deg; (int32)i >= 0; i--)
		gmp_fprintf(mfile->fp, "%Zd ", alg_coeffs[i]);

	gmp_fprintf(mfile->fp, "%Zd %Zd %.2lf %le\n", rat_coeffs[1], 
				rat_coeffs[0], projective_alpha, eff_norm);
	fflush(mfile->fp);

	mutex_unlock(&mfile->mutex);
}

/*------------------------------------------------------------------*/
/* callbacks for stage 1 */

static void stage1_callback(mpz_t ad, mpz_t p, mpz_t m, void *extra) {
	
	/* queue the hit for the stage 2 threads */

	poly_stage2_t *stage2 = (poly_stage2_t *)extra;

	poly_stage2_submit_sizeopt(stage2, ad, p, m);
}

static void stage1_callback_log(mpz_t ad, mpz_t p, mpz_t m, void *extra) {
	
	locked_file_t *mfile = (locked_file_t *)extra;

	mutex_lock(&mfile->mutex);
	gmp_printf("%Zd %Zd %Zd\n", ad, p, m);
	gmp_fprintf(mfile->fp, "%Zd %Zd %Zd\n", ad, p, m);
	fflush(mfile->fp);
	mutex_unlock(&mfile->mutex);
}

/*------------------------------------------------------------------*/
void find_poly_core(msieve_obj *obj, mpz_t n,
			poly_param_t *params,
			poly_config_t *config,
			uint32 degree) {

	poly_stage1_t stage1_data;
	poly_sizeopt_t sizeopt_data;
	poly_rootopt_t rootopt_data;
	poly_stage2_t stage2_data;
	rootopt_callback_data_t rootopt_callback_data;
	char buf[2048];
	FILE *infile = NULL;
	locked_file_t stage1_outfile;
	locked_file_t sizeopt_outfile;
	const char *lower_limit = NULL;
	const char *upper_limit = NULL;
	uint32 stage1_threads = 0;
	uint32 stage2_threads = 0;

	/* make sure the configured stages have the bounds that
	   they need. We only have to check maximum bounds, since
	   if not provided then no polynomials will be found */

	if ((obj->flags & MSIEVE_FLAG_NFS_POLY1) &&
	    params->stage1_norm == 0) {
		printf("error: stage 1 bound not provided\n");
		exit(-1);
	}
	if (((obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) ||
	     (obj->flags & MSIEVE_FLAG_NFS_POLYROOT)) &&
	    params->stage2_norm == 0) {
		printf("error: stage 2 size bound not provided\n");
		exit(-1);
	}
	if ((obj->flags & MSIEVE_FLAG_NFS_POLY1) &&
	    (obj->flags & MSIEVE_FLAG_NFS_POLYROOT) &&
	    !(obj->flags & MSIEVE_FLAG_NFS_POLYSIZE)) {
		printf("error: middle polyselect stage missing\n");
		exit(-1);
	}

	/* parse arguments */

	if (obj->nfs_args != NULL) {
		const char *tmp;

		tmp = strstr(obj->nfs_args, "min_coeff=");
		if (tmp != NULL)
			lower_limit = tmp + 10;

		tmp = strstr(obj->nfs_args, "max_coeff=");
		if (tmp != NULL)
			upper_limit = tmp + 10;

		tmp = strstr(obj->nfs_args, "stage1_threads=");
		if (tmp != NULL)
			stage1_threads = strtoul(tmp + 15, NULL, 10);

		tmp = strstr(obj->nfs_args, "stage2_threads=");
		if (tmp != NULL)
			stage2_threads = strtoul(tmp + 15, NULL, 10);

		/* old-style 'X,Y' format */
		tmp = strchr(obj->nfs_args, ',');
		if (tmp != NULL) {
			lower_limit = tmp - 1;
			while (lower_limit > obj->nfs_args &&
				isdigit(lower_limit[-1])) {
				lower_limit--;
			}
			upper_limit = tmp + 1;
		}

	}

	/* divide up the threads. Unless told otherwise, each 
	   stage uses as many threads as requested overall, but a 
	   GPU build supports only a few stage 1 threads. When 
	   stage 1 and stage 2 both run, their thread pools run 
	   at the same time */

	if (stage1_threads == 0)
		stage1_threads = MAX(1, obj->num_threads);
#ifdef HAVE_CUDA
	stage1_threads = MIN(stage1_threads, POLY_STAGE1_MAX_GPU_THREADS);
#endif
	if (stage2_threads == 0)
		stage2_threads = MAX(1, obj->num_threads);

	/* set up stage 1 */

	if (obj->flags & MSIEVE_FLAG_NFS_POLY1) {

		double coeff_scale = 3.0;

		/* if we're doing both stage 1 and size optimization, 
		   every hit in stage 1 is immediately forwarded. For 
		   stage 1 alone, all the stage 1 hits are buffered
		   to file first */

		if (obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) {
			poly_stage1_init(&stage1_data, 
					stage1_callback, &stage2_data);
		}
		else {
			sprintf(buf, "%s.m", obj->savefile.name);
			locked_file_open(&stage1_outfile, buf, "a");
			if (stage1_outfile.fp == NULL) {
				printf("error: cannot open poly1 file\n");
				exit(-1);
			}
			poly_stage1_init(&stage1_data, stage1_callback_log, 
					&stage1_outfile);
		}

		/* fill stage 1 data */

		mpz_set(stage1_data.gmp_N, n);
		stage1_data.degree = degree;
		stage1_data.norm_max = params->stage1_norm;
		stage1_data.deadline = params->deadline;
		stage1_data.num_threads = stage1_threads;

		if (lower_limit != NULL)
			gmp_sscanf(lower_limit, "%Zd",
					stage1_data.gmp_high_coeff_begin);
		else
			mpz_set_ui(stage1_data.gmp_high_coeff_begin, 
					(unsigned long)1);

		if (upper_limit != NULL)
			gmp_sscanf(upper_limit, "%Zd",
					stage1_data.gmp_high_coeff_end);
		else
			mpz_set_d(stage1_data.gmp_high_coeff_end,
				pow(mpz_get_d(stage1_data.gmp_N), 1.0 / 
					(double)(degree * (degree - 1))) / 
				coeff_scale );

		if (stage1_data.deadline != 0)
			logprintf(obj, "time limit set to %.2f CPU-hours\n",
				stage1_data.deadline / 3600.0);

		logprintf(obj, "searching leading coefficients from "
				"%.0lf to %.0lf\n",
				mpz_get_d(stage1_data.gmp_high_coeff_begin),
				mpz_get_d(stage1_data.gmp_high_coeff_end));
	}

	/* set up size optimization */

	if (obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) {

		/* if we're doing both size and root optimization, 
		   stage 2 forwards every size opt hit internally. For 
		   size optimization alone, all the hits are buffered
		   to file first */

		if (obj->flags & MSIEVE_FLAG_NFS_POLYROOT) {
			poly_sizeopt_init(&sizeopt_data, degree, NULL, NULL);
		}
		else {
			sprintf(buf, "%s.ms", obj->savefile.name);
			locked_file_open(&sizeopt_outfile, buf, "a");
			if (sizeopt_outfile.fp == NULL) {
				printf("error: cannot open sizeopt file\n");
				exit(-1);
			}
			poly_sizeopt_init(&sizeopt_data, degree,
					sizeopt_callback_log, &sizeopt_outfile);
		}

		/* fill size optimization data */

		mpz_set(sizeopt_data.gmp_N, n);
		sizeopt_data.max_stage1_norm = params->stage1_norm;
		sizeopt_data.max_sizeopt_norm = params->stage2_norm;
	}

	/* set up root optimization */

	if (obj->flags & MSIEVE_FLAG_NFS_POLYROOT) {

		poly_rootopt_init(&rootopt_data, obj,
				rootopt_callback, &rootopt_callback_data);

		/* fill root optimization data */

		mpz_set(rootopt_data.gmp_N, n);
		rootopt_data.degree = degree;

		/* at degree 6, Murphy E after optimize_final weights
		   log(size) about 0.7 as much as alpha (fitted on the
		   final polynomials of RSA-768 and rsa240 inputs) */

		rootopt_data.rank_size_weight = (degree == 6) ? 0.7 : 1.0;
		if (obj->nfs_args != NULL) {
			const char *tmp = strstr(obj->nfs_args,
						"rank_size_weight=");
			if (tmp != NULL)
				rootopt_data.rank_size_weight =
						strtod(tmp + 17, NULL);
		}
		if (rootopt_data.rank_size_weight != 1.0) {
			logprintf(obj, "root sieve ranks by %g * log(size) "
				"+ alpha\n", rootopt_data.rank_size_weight);
		}

		/* the degree 6 isolated rotation search: caps separated
		   by colons, as for lattice_caps */

		rootopt_data.isolated_planes = 8;
		if (degree == 6 && obj->nfs_args != NULL) {
			const char *tmp = strstr(obj->nfs_args,
						"isolated_caps=");

			if (tmp != NULL) {
				char *end;

				tmp += 14;
				while (rootopt_data.num_isolated_caps <
						MAX_LATTICE_CAPS) {
					double cap = strtod(tmp, &end);

					if (end == tmp || cap <= 1)
						break;
					rootopt_data.isolated_caps[
					    rootopt_data.num_isolated_caps++] =
							cap;
					if (*end != ':')
						break;
					tmp = end + 1;
				}
			}
			tmp = strstr(obj->nfs_args, "isolated_planes=");
			if (tmp != NULL)
				rootopt_data.isolated_planes =
						strtoul(tmp + 16, NULL, 10);
			if (rootopt_data.num_isolated_caps > 0) {
				uint32 i;
				char *p = buf;

				for (i = 0; i < rootopt_data.num_isolated_caps;
						i++) {
					p += sprintf(p, " %g",
						rootopt_data.isolated_caps[i]);
				}
				logprintf(obj, "isolated rotation search: "
					"caps%s, %u planes per cap\n", buf,
					rootopt_data.isolated_planes);
			}
		}
		rootopt_data.max_sizeopt_norm = params->stage2_norm;
		rootopt_data.min_e = params->final_norm;
		rootopt_data.min_e_bernstein = 0;

		/* smaller problems (especially degree 5) run much faster 
		   when Bernstein's scoring function is used to weed out 
		   polynomials that probably cannot get their Murphy score 
		   optimized enough to exceed the E-value bound */

		if (degree == 4) {
			rootopt_data.min_e_bernstein = params->final_norm / 
					(30000 * pow(2.5, (params->digits - 90) / 5));
		}
		else if (degree == 5) {
			rootopt_data.min_e_bernstein = params->final_norm / 
					(2.2 * pow(3.0, (params->digits - 100) / 10));
		}

		sprintf(buf, "%s.p", obj->savefile.name);
		rootopt_callback_data.config = config;
		rootopt_callback_data.all_poly_file = fopen(buf, "a");
		if (rootopt_callback_data.all_poly_file == NULL) {
			printf("error: cannot open root opt file\n");
			exit(-1);
		}
		mutex_init(&rootopt_callback_data.mutex);

		/* lattice corpus and lattice sieve modes; lists are
		   separated by colons, since a comma selects the
		   old-style coefficient range */

		rootopt_callback_data.lattice_file = NULL;
		if (obj->nfs_args != NULL &&
				(strstr(obj->nfs_args, "lattice_corpus") != NULL ||
				strstr(obj->nfs_args, "lattice_sieve") != NULL)) {
			const char *tmp;
			uint32 i, num_mix = 0;
			uint32 corpus = (strstr(obj->nfs_args, 
					"lattice_corpus") != NULL);

#ifndef ROOT_LATTICE_DEBUG
			/* the corpus (JSON) output is only built
			   with ROOT_LATTICE_DEBUG */

			if (corpus) {
				printf("error: lattice_corpus needs a build "
					"with ROOT_LATTICE_DEBUG defined\n");
				exit(-1);
			}
#endif

			/* the lattice sieve is by default a hybrid: the
			   lattice sieve over caps 3, 10 and 30 and the
			   line sieve beyond 3 times the input's size
			   (lattice_ring); with lattice_ring=0 the lattice
			   sieve alone, over caps 10, 30 and 100. Degree 6
			   uses caps 3 and 10 with 12 and 36 cosets over
			   the best 12 planes, and the whole line sieve
			   (lattice_ring 1) */

			rootopt_data.lattice_ring = corpus ? 0 :
					(degree == 6) ? 1 : 3;
			rootopt_data.lattice_line_frac = 0.5;
			tmp = strstr(obj->nfs_args, "lattice_line_frac=");
			if (tmp != NULL)
				rootopt_data.lattice_line_frac = 
						strtod(tmp + 18, NULL);
			tmp = strstr(obj->nfs_args, "lattice_ring=");
			if (tmp != NULL)
				rootopt_data.lattice_ring = strtod(tmp + 13, NULL);

			rootopt_data.lattice_log2_points = 29;
			rootopt_data.lattice_cosets = 20;
			rootopt_data.num_lattice_caps = 3;
			rootopt_data.lattice_caps[0] = 10;
			rootopt_data.lattice_caps[1] = 30;
			rootopt_data.lattice_caps[2] = 100;
			if (rootopt_data.lattice_ring > 0) {
				rootopt_data.lattice_caps[0] = 3;
				rootopt_data.lattice_caps[1] = 10;
				rootopt_data.lattice_caps[2] = 30;
			}
			if (degree == 6) {
				rootopt_data.num_lattice_caps = 2;
				rootopt_data.lattice_caps[0] = 3;
				rootopt_data.lattice_caps[1] = 10;
			}

			tmp = strstr(obj->nfs_args, "lattice_caps=");
			if (tmp != NULL) {
				char *end;

				tmp += 13;
				rootopt_data.num_lattice_caps = 0;
				while (rootopt_data.num_lattice_caps < 
						MAX_LATTICE_CAPS) {
					double cap = strtod(tmp, &end);

					if (end == tmp || cap <= 1)
						break;
					rootopt_data.lattice_caps[
						rootopt_data.num_lattice_caps++] = cap;
					if (*end != ':')
						break;
					tmp = end + 1;
				}
			}
			tmp = strstr(obj->nfs_args, "lattice_points=");
			if (tmp != NULL)
				rootopt_data.lattice_log2_points = 
						strtod(tmp + 15, NULL);
			tmp = strstr(obj->nfs_args, "lattice_cosets=");
			if (tmp != NULL)
				rootopt_data.lattice_cosets = 
						strtoul(tmp + 15, NULL, 10);
			rootopt_data.lattice_planes = (degree == 6) ? 12 : 4;
			tmp = strstr(obj->nfs_args, "lattice_planes=");
			if (tmp != NULL)
				rootopt_data.lattice_planes = 
						strtoul(tmp + 15, NULL, 10);

			/* cosets sieved per cap; by default 7:7:6 for
			   three caps, else 7 each; degree 6 12 for its
			   first cap and 36 for the others */

			tmp = strstr(obj->nfs_args, "lattice_mix=");
			if (tmp != NULL) {
				char *end;

				tmp += 12;
				while (num_mix < MAX_LATTICE_CAPS) {
					unsigned long k = strtoul(tmp, &end, 10);

					if (end == tmp)
						break;
					rootopt_data.lattice_mix[num_mix++] = k;
					if (*end != ':')
						break;
					tmp = end + 1;
				}
			}
			for (i = num_mix; i < rootopt_data.num_lattice_caps; i++) {
				if (degree == 6)
					rootopt_data.lattice_mix[i] = (i == 0) ?
							12 : 36;
				else if (i == 2 && num_mix == 0 &&
						rootopt_data.num_lattice_caps == 3)
					rootopt_data.lattice_mix[i] = 6;
				else
					rootopt_data.lattice_mix[i] = 7;
			}

#ifdef ROOT_LATTICE_DEBUG
			if (corpus) {
				sprintf(buf, "%s.lat", obj->savefile.name);
				rootopt_callback_data.lattice_file = 
							fopen(buf, "a");
				if (rootopt_callback_data.lattice_file == NULL) {
					printf("error: cannot open lattice "
						"corpus file\n");
					exit(-1);
				}
				rootopt_data.lattice_callback = 
							lattice_callback;
				logprintf(obj, "lattice corpus to %s: %u caps, "
					"2^%.1f points per coset, %u cosets\n",
					buf, rootopt_data.num_lattice_caps,
					rootopt_data.lattice_log2_points,
					rootopt_data.lattice_cosets);
			}
			else
#endif
			{
				char *p = buf;

				rootopt_data.lattice_sieve = 1;
				for (i = 0; i < rootopt_data.num_lattice_caps; 
						i++) {
					p += sprintf(p, " %g (%u cosets)",
						rootopt_data.lattice_caps[i],
						rootopt_data.lattice_mix[i]);
				}
				if (rootopt_data.lattice_ring > 0) {
					sprintf(p, ", line sieve beyond %gx",
						rootopt_data.lattice_ring);
				}
				logprintf(obj, "lattice sieve: caps%s, "
					"2^%.1f points per coset (degree 6: "
					"over %u planes per cap)\n", buf,
					rootopt_data.lattice_log2_points,
					rootopt_data.lattice_planes);
			}
		}
	}

	if (obj->flags & MSIEVE_FLAG_NFS_POLY1) {
		logprintf(obj, "polynomial stage 1 uses %u threads\n",
				stage1_threads);
	}
	/* one thread pool runs all of stage 2 */

	if (obj->flags & (MSIEVE_FLAG_NFS_POLYSIZE | 
			  MSIEVE_FLAG_NFS_POLYROOT)) {
		logprintf(obj, "polynomial stage 2 uses %u threads\n",
				stage2_threads);

		poly_stage2_init(&stage2_data, stage2_threads,
			(obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) ? 
					&sizeopt_data : NULL,
			(obj->flags & MSIEVE_FLAG_NFS_POLYROOT) ? 
					&rootopt_data : NULL);
	}


	/* run the stages. Stage 2 work is queued for its thread 
	   pool; afterwards, wait for queued work to finish unless 
	   told to stop, then shut down the pool and only then 
	   close the files it writes to */

	if (obj->flags & MSIEVE_FLAG_NFS_POLY1) {

		poly_stage1_run(obj, &stage1_data);
		poly_stage1_free(&stage1_data);

		if (!(obj->flags & MSIEVE_FLAG_NFS_POLYSIZE))
			locked_file_close(&stage1_outfile);
	}
	else if (obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) {
		mpz_t ad, p, m;

		mpz_init(ad);
		mpz_init(p);
		mpz_init(m);

		sprintf(buf, "%s.m", obj->savefile.name);
		infile = fopen(buf, "r");
		if (infile == NULL) {
			printf("error: cannot open sizeopt input file\n");
			exit(-1);
		}

		while (1) {
			if (fgets(buf, sizeof(buf), infile) == NULL)
				break;

			if (gmp_sscanf(buf, "%Zd %Zd %Zd", ad, p, m) != 3)
				continue;

			poly_stage2_submit_sizeopt(&stage2_data, ad, p, m);
			if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
				break;
		}

		mpz_clear(ad);
		mpz_clear(p);
		mpz_clear(m);
		fclose(infile);
	}
	else if (obj->flags & MSIEVE_FLAG_NFS_POLYROOT) {
		uint32 i;
		mpz_t alg_coeffs[MAX_POLY_DEGREE + 1];
		mpz_t rat_coeffs[2];

		for (i = 0; i <= MAX_POLY_DEGREE; i++)
			mpz_init(alg_coeffs[i]);
		for (i = 0; i <= 1; i++)
			mpz_init(rat_coeffs[i]);

		sprintf(buf, "%s.ms", obj->savefile.name);
		infile = fopen(buf, "r");
		if (infile == NULL) {
			printf("error: cannot open rootopt input file\n");
			exit(-1);
		}

		while (1) {
			int c;
			char *tmp = buf;

			/* this reading scheme is unintuitive but more
			   resistant to corrupted input lines */

			if (fgets(tmp, sizeof(buf), infile) == NULL)
				break;

			for (i = 0; i <= degree; i++) {
				if (gmp_sscanf(tmp, "%Zd%n", 
					    alg_coeffs[degree - i], &c) != 1)
						break;
				tmp += c;
			}

			fputs(tmp, stdout);

			if (gmp_sscanf(tmp, "%Zd %Zd", 
					rat_coeffs[1], rat_coeffs[0]) != 2)
				continue;

			/* make later code figure out the initial poly score */

			poly_stage2_submit_rootopt(&stage2_data, alg_coeffs, 
						rat_coeffs, 0, 0);
			if (obj->flags & MSIEVE_FLAG_STOP_SIEVING)
				break;
		}

		for (i = 0; i <= MAX_POLY_DEGREE; i++)
			mpz_clear(alg_coeffs[i]);
		for (i = 0; i <= 1; i++)
			mpz_clear(rat_coeffs[i]);
		fclose(infile);
	}

	if (obj->flags & (MSIEVE_FLAG_NFS_POLYSIZE | 
			  MSIEVE_FLAG_NFS_POLYROOT)) {
		if (!(obj->flags & MSIEVE_FLAG_STOP_SIEVING))
			poly_stage2_drain(&stage2_data);
		poly_stage2_free(&stage2_data);
	}

	if (obj->flags & MSIEVE_FLAG_NFS_POLYSIZE) {
		poly_sizeopt_free(&sizeopt_data);

		if (!(obj->flags & MSIEVE_FLAG_NFS_POLYROOT))
			locked_file_close(&sizeopt_outfile);
	}

	if (obj->flags & MSIEVE_FLAG_NFS_POLYROOT) {
		poly_rootopt_free(&rootopt_data);

		fclose(rootopt_callback_data.all_poly_file);
		if (rootopt_callback_data.lattice_file != NULL)
			fclose(rootopt_callback_data.lattice_file);
		mutex_free(&rootopt_callback_data.mutex);
	}
}
