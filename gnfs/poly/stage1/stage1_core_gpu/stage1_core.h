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

#ifndef _STAGE1_CORE_H_
#define _STAGE1_CORE_H_

#ifdef __cplusplus
extern "C" {
#endif

#define FOUND_ARRAY_SIZE 1000
#define TRANSFORM_NUM_THREADS 256
#define OVERFLOW_LIST_SIZE 500

typedef struct {
	uint64 offset;
	uint32 p1;
	uint32 p2;
	uint32 which_qroot;
	uint32 pad;
} found_t;

#ifdef __cplusplus
}
#endif

#endif /* !_STAGE1_CORE_H_ */
