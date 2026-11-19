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

#include <float.h>
#include "common.h"

/*-------------------------------------------------------------------------*/
#define SWAP(type, a, b) {type tmp = (a); (a) = (b); (b) = tmp; }

void 
solve_dmatrix(double (*matrix)[MAX_VARS], 
		double *x,
		double *b,
		uint32 n) {

	uint32 i, j, k;
	uint32 permute[MAX_VARS];
	double pivot;

	for (i = 0; i < n; i++)
		permute[i] = i;

	for (i = 0; i < n - 1; i++) {

		uint32 pivot_idx = i;
		double *pivot_row;

		pivot = fabs(matrix[permute[i]][i]);

		for (j = i + 1; j < n; j++) {
			uint32 new_idx = j;
			double new_pivot = fabs(matrix[permute[j]][i]);

			if (new_pivot > pivot) {
				pivot_idx = new_idx;
				pivot = new_pivot;
			}
		}
		SWAP(int, permute[i], permute[pivot_idx]);
		pivot_row = matrix[permute[i]];
		pivot = 1.0 / pivot_row[i];

		for (j = i + 1; j < n; j++) {
			double *curr_row = matrix[permute[j]];
			double mult = curr_row[i] * pivot;

			for (k = i + 1; k < n; k++) {
				curr_row[k] -= mult * pivot_row[k];
			}
			b[permute[j]] -= mult * b[permute[i]];
		}
	}

	for (i = n; i > 0; i--) {

		double *curr_row = matrix[permute[i - 1]];
		double sum = b[permute[i - 1]];

		for (j = i; j < n; j++) {
			sum -= x[j] * curr_row[j];
		}

		x[i - 1] = sum / curr_row[i - 1];
	}
}

double
determinant(double (*matrix)[MAX_VARS], uint32 n) {

	uint32 i, j, k;
	uint32 permute[MAX_VARS];
	double pivot;
	double det = +1.0;

	for (i = 0; i < n; i++)
		permute[i] = i;

	for (i = 0; i < n - 1; i++) {

		uint32 pivot_idx = i;
		double *pivot_row;

		pivot = fabs(matrix[permute[i]][i]);

		for (j = i + 1; j < n; j++) {
			uint32 new_idx = j;
			double new_pivot = fabs(matrix[permute[j]][i]);

			if (new_pivot > pivot) {
				pivot_idx = new_idx;
				pivot = new_pivot;
			}
		}
		if (i != pivot_idx)
			det = -det;
		SWAP(int, permute[i], permute[pivot_idx]);
		pivot_row = matrix[permute[i]];
		pivot = 1.0 / pivot_row[i];

		for (j = i + 1; j < n; j++) {
			double *curr_row = matrix[permute[j]];
			double mult = curr_row[i] * pivot;

			for (k = i + 1; k < n; k++) {
				curr_row[k] -= mult * pivot_row[k];
			}
		}
	}

	for (i = 0; i < n; i++) {
		double *curr_row = matrix[permute[i]];
		det *= curr_row[i];
	}
	return det;
}

/*-------------------------------------------------------------------------*/

/* a column whose norm drops below rank_eps times the largest
   column norm is treated as being in the nullspace */

static const double rank_eps = 1e-14;

static double
col_norm(double (*matrix)[MAX_VARS], uint32 col, 
		uint32 start, uint32 rows)
{
	/* compute a column norm, scaling to avoid overflow */

	uint32 i;
	double maxval = 0.0;
	double sum = 0.0;
	double recip;

	for (i = start; i < rows; i++)
		maxval = MAX(maxval, fabs(matrix[i][col]));

	if (maxval == 0.0)
		return 0.0;

	for (i = start, recip = 1.0 / maxval; i < rows; i++) {
		double q = matrix[i][col] * recip;
		sum += q * q;
	}
	return maxval * sqrt(sum);
}

/*-------------------------------------------------------------------------*/
uint32
rrqr_decomp_d(double (*matrix)[MAX_VARS],
		double rdiag[MAX_VARS],
		uint32 permute[MAX_VARS],
		double cond[MAX_VARS],
		uint32 rows, uint32 cols)
{
	/* compute a rank-revealing QR decomposition in place; 
	   permute[] is a column permutation and the rank of
	   matrix[][] is returned. Below the rank, rdiag[] has 
	   the diagonal of R, the upper triangle of matrix[][] 
	   has the rest of R and the lower triangle has the 
	   Householder vectors. cond[i] estimates how close 
	   column i of R is to depending on columns 0..i-1 */

	uint32 i, j, k;
	uint32 rank = MIN(rows, cols);
	double norm[MAX_VARS];
	double norm_max = 0.0;
	double recip;

	for (i = 0; i < cols; i++) {
		rdiag[i] = norm[i] = col_norm(matrix, i, 0, rows);
		norm_max = MAX(norm_max, rdiag[i]);
		permute[i] = i;
		cond[i] = 0.0;
	}

	for (i = 0; i < MIN(rows, cols); i++) {

		/* bring the column of largest norm into 
		   the pivot position */

		double sum;
		uint32 ibiggest = i;

		for (j = i + 1; j < cols; j++) {
			if (rdiag[j] > rdiag[ibiggest])
				ibiggest = j;
		}
		if (rdiag[ibiggest] <= rank_eps * norm_max) {
			/* only the nullspace of matrix[][] is left,
			   no need to continue computing r */
			rank = i;
			break;
		}
		if (ibiggest != i) {
			rdiag[ibiggest] = rdiag[i];
			norm[ibiggest] = norm[i];

			for (j = 0; j < rows; j++) {
				SWAP(double, matrix[j][i], 
					matrix[j][ibiggest]);
			}
			SWAP(uint32, permute[i], permute[ibiggest]);
		}

		/* compute the householder transformation to reduce the 
		   i-th column of matrix[][] to a multiple of the i-th 
		   unit vector */

		sum = col_norm(matrix, i, i, rows);

		/* normalize column i and compute the next diagonal of r */

		if (matrix[i][i] < 0)
			sum = -sum;

		for (j = i, recip = 1.0 / sum; j < rows; j++)
			matrix[j][i] *= recip;
		matrix[i][i] += 1.0;
		rdiag[i] = -sum;

		/* apply the transformation to the remaining columns 
		   and update the norms. Downdating a norm loses
		   accuracy when most of the column has been
		   eliminated, so recompute it in that case */

		for (j = i + 1; j < cols; j++) {
			double tau;

			for (k = i, sum = 0.0; k < rows; k++)
				sum += matrix[k][i] * matrix[k][j];

			tau = sum / matrix[i][i];
			for (k = i; k < rows; k++)
				matrix[k][j] -= tau * matrix[k][i];

			if (rdiag[j] > 0.0) {
				double tmp = matrix[i][j] / rdiag[j];
				tmp = MAX(1.0 - tmp * tmp, 0.0);
				rdiag[j] *= sqrt(tmp);

				tmp = rdiag[j] / norm[j];
				if (0.05 * tmp * tmp <= DBL_EPSILON) {
					rdiag[j] = col_norm(matrix, j, 
								i + 1, rows);
					norm[j] = rdiag[j];
				}
			}
		}
	}

	/* estimate the condition number of each triangular 
	   submatrix of r */

	if (rank > 0)
		cond[0] = 1.0;
	for (i = 1; i < rank; i++) {
		double maxval = 0.0;
		for (j = 0; j < i; j++)
			maxval = MAX(maxval, fabs(matrix[j][i] / rdiag[i]));
		cond[i] = maxval;
	}

	return rank;
}

/*-------------------------------------------------------------------------*/
void
rrqr_apply_qt_d(double (*matrix)[MAX_VARS], double *b,
		uint32 rows, uint32 rank)
{
	/* given the output of rrqr_decomp_d, overwrite b[] 
	   with q' * b, using the first 'rank' Householder 
	   transformations */

	uint32 i, j;

	for (i = 0; i < rank; i++) {
		double sum;
		for (j = i, sum = 0.0; j < rows; j++)
			sum += matrix[j][i] * b[j];
		for (j = i, sum /= matrix[i][i]; j < rows; j++)
			b[j] -= matrix[j][i] * sum;
	}
}

/*-------------------------------------------------------------------------*/
uint32
rrqr_solve_d(double (*matrix)[MAX_VARS],
		double rdiag[MAX_VARS],
		uint32 permute[MAX_VARS],
		double *x, double *b,
		uint32 rows, uint32 cols, 
		uint32 rank)
{
	/* given the output of rrqr_decomp_d, solve matrix * x = b
	   using only the first 'rank' columns of R. The entries 
	   of x outside those columns are set to zero, i.e. this is
	   a basic solution and not the minimum-norm solution. b[] 
	   is overwritten, and must have at least cols entries */

	uint32 i, j;

	/* compute b = q' * b */

	rrqr_apply_qt_d(matrix, b, rows, rank);

	/* solve r * x = b */

	for (i = rank; i > 0; i--) {

		double *curr_row = matrix[i - 1];
		double sum = b[i - 1];

		for (j = i; j < rank; j++) 
			sum -= curr_row[j] * b[j];
		b[i - 1] = sum / rdiag[i - 1];
	}

	/* set nullspace entries */

	for (i = rank; i < cols; i++)
		b[i] = 0.0;

	/* undo the initial permutation */

	for (i = 0; i < cols; i++)
		x[permute[i]] = b[i];

	return rank;
}

/*-------------------------------------------------------------------------*/
uint32 solve_pinv(
	double (*matrix)[MAX_VARS],
	double *x,
	double *b,
	uint32 rows, uint32 cols)
{
	uint32 rank;
	uint32 permute[MAX_VARS];
	double rdiag[MAX_VARS];
	double cond[MAX_VARS];

	rank = rrqr_decomp_d(matrix, rdiag, permute, cond, rows, cols);
	return rrqr_solve_d(matrix, rdiag, permute, x, b, 
				rows, cols, rank);
}
