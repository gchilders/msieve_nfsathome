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

/* Each entry is digits, stage 1 norm bound, stage 2 bound, E-value
   cutoff and deadline. The stage 2 bound applies to the effective 
   norm of a size-optimized polynomial: the square root of its radial
   norm times exp(alpha_proj), reduced for the room the root sieve 
   will have (see optimize_initial). The bounds were rescaled from 
   the trunk ones, which applied to the rectangular norm times 
   exp(alpha_proj), so that at each size the same fraction of stage 1
   hits passes; the factor was measured on stage 1 hits at 90 to 260
   digits and fitted as exp(0.647) for degree 4 and as linear in 
   the digits in log for degrees 5 and 6. Entries outside 90-260
   digits are extrapolated */

static const poly_param_t prebuilt_params_deg4[] = {

	{ 80, 3.00E+013, 3.82E+013, 1.00E-007,  1 * 60},
	{ 85, 3.00E+014, 7.64E+013, 6.50E-008,  1 * 60},
	{ 90, 2.50E+015, 9.55E+014, 3.80E-008,  3 * 60},
	{ 92, 9.96E+015, 9.31E+013, 2.80E-008,  4 * 60},
	{ 95, 2.92E+016, 3.34E+014, 1.85E-008,  6 * 60},
	{100, 1.52E+017, 2.16E+015, 8.75E-009, 12 * 60},
	{105, 8.97E+017, 1.42E+016, 4.40E-009, 23 * 60},
	{110, 6.60E+018, 5.73E+016, 1.40E-009, 45 * 60},
	{115, 1.00E+019, 1.91E+017, 4.09E-010, 90 * 60},
	{120, 3.00E+020, 9.55E+017, 2.14E-010, 180 * 60},
	{125, 1.00E+022, 1.00E+099, 1.12E-010, 8 * 3600},
};

static const poly_param_t prebuilt_params_deg5[] = {

	{100, 9.89E+015, 3.91E+012, 2.95E-009,   12 * 60},
	{105, 4.60E+016, 1.36E+013, 1.60E-009,   23 * 60},
	{110, 2.63E+017, 7.56E+013, 8.76E-010,   45 * 60},
	{115, 1.50E+018, 3.68E+014, 4.87E-010,   90 * 60},
	{120, 8.75E+018, 1.80E+015, 2.61E-010,  180 * 60},
	{125, 4.99E+019, 8.50E+015, 1.32E-010,  360 * 60},
	{130, 2.62E+020, 3.96E+016, 6.57E-011,  720 * 60},
	{135, 1.04E+021, 1.67E+017, 3.59E-011, 1320 * 60},
	{140, 4.43E+021, 7.67E+017, 1.75E-011, 2520 * 60},
	{145, 1.77E+022, 3.47E+018, 8.70E-012, 4900 * 60},
	{150, 7.09E+022, 1.57E+019, 4.35E-012, 9000 * 60},
	{159, 2.00E+024, 4.84E+021, 1.00E-012, 300 * 3600},
	{165, 8.00E+024, 4.20E+022, 5.00E-013, 300 * 3600},
	{170, 5.00E+025, 2.95E+023, 1.50E-013, 300 * 3600},
	{175, 3.00E+026, 1.66E+024, 1.00E-013, 300 * 3600},
	{180, 1.80E+027, 7.89E+024, 7.00E-014, 300 * 3600},
	{185, 1.00E+028, 4.08E+025, 2.00E-014, 300 * 3600},
	{190, 6.00E+028, 2.12E+026, 4.00E-015, 300 * 3600},
	{197, 1.00E+030, 9.85E+027, 2.00E-015, 300 * 3600},
	{200, 3.10E+030, 1.01E+028, 1.50E-015, 300 * 3600},
	{205, 2.00E+031, 4.65E+028, 5.50E-016, 300 * 3600},
	{210, 1.00E+032, 2.17E+029, 1.90E-016, 300 * 3600},
	{215, 6.00E+032, 9.65E+029, 7.00E-017, 300 * 3600},
	{220, 2.40E+033, 4.40E+030, 3.00E-017, 300 * 3600},
};

static const poly_param_t prebuilt_params_deg6[] = {

 	{200, 1.00E+026, 9.42E+023, 8.0e-018, 300 * 3600},
 	{205, 1.00E+027, 7.60E+024, 6.0e-019, 300 * 3600},
 	{230, 3.00E+029, 7.75E+027, 6.0e-019, 300 * 3600},
 	{235, 1.50E+030, 1.67E+028, 6.0e-019, 300 * 3600},

	/* better than nothing (marginally) */

 	{305, 1.00E+040, 1.02E+038, 0, 300 * 3600},
 	{310, 1.00E+042, 8.20E+039, 0, 300 * 3600},
};

/*--------------------------------------------------------------------*/
static void get_default_params(double digits, uint32 degree,
				poly_param_t *params,
				const poly_param_t *defaults, 
				uint32 num_default_entries) {

	uint32 i;
	const poly_param_t *low, *high;
	double j, k, dist;
	double max_digits;
	double e_max;

	/* if the input is too small (large), give up */

	if (digits < defaults[0].digits)
		return;

	max_digits = defaults[num_default_entries - 1].digits;
	if (digits >= max_digits)
		return;

	/* Otherwise the parameters to use are a weighted average 
	   of the two table entries the input falls between */

	for (i = 0; i < num_default_entries - 1; i++) {
		if (digits < defaults[i+1].digits)
			break;
	}

	low = &defaults[i];
	high = &defaults[i+1];
	dist = high->digits - low->digits;
	j = digits - low->digits;
	k = high->digits - digits;

	/* use exponential interpolation */

	params->digits = digits;
	params->stage1_norm = exp((log(low->stage1_norm) * k +
			           log(high->stage1_norm) * j) / dist);
	params->stage2_norm = exp((log(low->stage2_norm) * k +
			           log(high->stage2_norm) * j) / dist);
	params->deadline = exp((log(low->deadline) * k +
			           log(high->deadline) * j) / dist);

	/* we express the default E-value cutoff as 50% of the best
	   record E-value encountered so far from polynomial selection
	   runs by mersenneforum.org participants */

	switch (degree) {
		case 4: e_max = 0.0625 * digits + 1.69; break;
		case 5: e_max = 0.0638 * digits + 1.4959; break;
		case 6: e_max = 0.0579 * digits + 2.6509; break;
	}
	e_max = exp(-log(10.0) * e_max); 
	params->final_norm = (degree == 4) ? e_max : 0.5 * e_max;
}

/*------------------------------------------------------------------*/
void get_poly_params(msieve_obj *obj, mpz_t n,
			uint32 *degree_out, 
			poly_param_t *params_out) {

	poly_param_t params;
	double digits = log(mpz_get_d(n)) / log(10.0);
	uint32 degree = 0;

	memset(&params, 0, sizeof(params));

	/* see if the degree is specifiedl if not, choose it automatically */

	if (obj->nfs_args != NULL) {
		const char *tmp = strstr(obj->nfs_args, "polydegree=");

		if (tmp != NULL) {
			degree = strtoul(tmp + 11, NULL, 10);
			logprintf(obj, "setting degree to %u\n", degree);
		}
	}
	if (degree == 0) {
		if (digits < 108.0)
			degree = 4;
		else if (digits < 220.0)
			degree = 5;
		else
			degree = 6;
	}

	/* get default parameters, if any */

	switch (degree) {
	case 4:
		get_default_params(digits, degree, &params, 
				prebuilt_params_deg4,
				sizeof(prebuilt_params_deg4) / 
					sizeof(poly_param_t));
		break;

	case 5:
		get_default_params(digits, degree, &params, 
				prebuilt_params_deg5,
				sizeof(prebuilt_params_deg5) / 
					sizeof(poly_param_t));
		break;

	case 6:
		get_default_params(digits, degree, &params, 
				prebuilt_params_deg6,
				sizeof(prebuilt_params_deg6) / 
					sizeof(poly_param_t));
		break;

	default:
		printf("error: invalid degree %u\n", degree);
		exit(-1);
	}

	logprintf(obj, "expecting poly E from %.2le to > %.2le\n",
			params.final_norm, 2.0 * params.final_norm);

	/* override with user-suplied params */

	if (obj->nfs_args != NULL) {
		const char *tmp;

		tmp = strstr(obj->nfs_args, "stage1_norm=");
		if (tmp != NULL)
			params.stage1_norm = strtod(tmp + 12, NULL);

		tmp = strstr(obj->nfs_args, "stage2_norm=");
		if (tmp != NULL)
			params.stage2_norm = strtod(tmp + 12, NULL);

		tmp = strstr(obj->nfs_args, "min_evalue=");
		if (tmp != NULL)
			params.final_norm = strtod(tmp + 11, NULL);

		tmp = strstr(obj->nfs_args, "poly_deadline=");
		if (tmp != NULL)
			params.deadline = strtoul(tmp + 14, NULL, 10);
	}

	logprintf(obj, "polynomial degree: %u\n", degree);
	logprintf(obj, "max stage 1 norm: %.2e\n", params.stage1_norm);
	logprintf(obj, "max stage 2 norm: %.2e\n", params.stage2_norm);
	logprintf(obj, "min E-value: %.2e\n", params.final_norm);
	logprintf(obj, "poly select deadline: %u\n", params.deadline);
	*degree_out = degree;
	*params_out = params;
}
