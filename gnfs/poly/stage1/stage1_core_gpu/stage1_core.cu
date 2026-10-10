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

#include <cub/cub.cuh>
#include "cuda_intrinsics.h"
#include "stage1_core.h"
#include "problem_setup.h"
#include "transpose.h"

/*------------------------------------------------------------------------*/
// determine if a 32-bit prefix of a key holds the
// entire key
template<typename T>
struct KeyTraits
{
	static const bool EntireKey = true;
};
template<> struct KeyTraits<uint64> { static const bool EntireKey = false; };

template<typename KeyType, typename DataType, 
	uint32 THREADS_PER_BLOCK>
__device__ void BucketSortPass1_OneBlock(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	uint32 * __restrict__ key_prefix,
	uint16 * __restrict__ pass1_scratch,
	uint32 * __restrict__ sorted_offsets,
	uint32 array_size,
	uint32 subarray_size,
	uint32 bucket_hash_bits)
{
	uint32 key_start = blockIdx.x * subarray_size;
	uint32 key_end = min(array_size, key_start + subarray_size);
	const uint32 num_bins = 1 << bucket_hash_bits;
	const uint32 bin_mask = num_bins - 1;
	const bool entire_key = KeyTraits<KeyType>::EntireKey;

	typedef cub::BlockScan<uint32, THREADS_PER_BLOCK, 
				cub::BLOCK_SCAN_RAKING> PrefixSum;

	extern __shared__ uint32 buckets[]; // num_bins entries

	__shared__ struct {
		typename PrefixSum::TempStorage prefix_tmp;
	} shared_data;

	// clear the bucket sizes

	for (uint32 i = threadIdx.x; i < num_bins; 
				i += THREADS_PER_BLOCK) {
		buckets[i] = 0;
	}
	__syncthreads();

	// count the keys in each bin

	for (uint32 i = key_start + threadIdx.x; i < key_end; 
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bin = static_cast<uint32>(key) & bin_mask;
		atomicAdd(buckets + bin, 1);
	}

	// proceed through the bins THREADS_PER_BLOCK at a time
	// (the prefix sum needs all threads contributing)

	uint32 key_count = 0;

	for (uint32 batch_start = 0; batch_start < num_bins;
			batch_start += THREADS_PER_BLOCK) {

		// fence off shared memory from previous loop

		__syncthreads();

		uint32 my_bin = batch_start + threadIdx.x;
		uint32 my_size = 0;

		if (my_bin < num_bins)
			my_size = buckets[my_bin];

		// prefix sum the bin sizes

		uint32 my_off;
		uint32 curr_count;
		PrefixSum(shared_data.prefix_tmp).ExclusiveSum(
				my_size, my_off, curr_count);

		if (my_bin < num_bins) {
			// save the bin offset

			buckets[my_bin] = key_count + my_off;

			// save the global array offset and
			// the count in the current bin; we pack
			// into a single word to avoid needing
			// the next word to determine the size,
			// making all these entries independent
			// (but limiting the array size to 2^24)

			sorted_offsets[blockIdx.x * num_bins + my_bin] = 
					(my_size << 24) |
					(key_start + key_count + my_off);
		}
		key_count += curr_count;
	}

	__syncthreads();

	// place the 32 key bits above bucket_hash_bits in 
	// their respective bin; reuse the top half of each 
	// bucket entry for the current offset of the chosen bin,
	// to avoid needing a separate shared memory array

	for (uint32 i = key_start + threadIdx.x; i < key_end; 
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bin = (uint32)key & bin_mask;
		uint32 bin_val = atomicAdd(buckets + bin, 1 << 16);
		uint32 bin_start = bin_val & 0xffff;
		uint32 offset = key_start + bin_start + (bin_val >> 16);

		key_prefix[offset] = static_cast<uint32>(
					key >> bucket_hash_bits);
		if (entire_key) {
			pass1_scratch[offset] = data[i];
		}
		else {
			// remember the original location of key/data
			pass1_scratch[offset] = i - key_start;
		}
	}

	// prevent shared memory from being corrupted if this function
	// is called in a loop

	__syncthreads();
}

template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK>
__device__ void BucketSortPass1(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	uint32 * __restrict__ key_prefix,
	uint16 * __restrict__ pass1_scratch,
	uint32 * __restrict__ sorted_offsets,
	const uint32 * __restrict__ array_sizes,
	uint32 max_array_size,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch)
{
	uint32 array_min = key_array_batch * blockIdx.y;
	uint32 array_max = min(num_key_arrays, array_min + key_array_batch);

	for (uint32 i = array_min; i < array_max; i++) {

		// clip the size of array i, divide it into
		// a fixed number of pieces and process each
		// independently

		uint32 array_size = min(array_sizes[i], max_array_size);
		uint32 subarray_size = (array_size + gridDim.x - 1) / gridDim.x;

		BucketSortPass1_OneBlock<KeyType, DataType, THREADS_PER_BLOCK>(
				keys + i * max_array_size,
				data + i * max_array_size,
				key_prefix + i * max_array_size,
				pass1_scratch + i * max_array_size,
				sorted_offsets + i * 
					(gridDim.x << bucket_hash_bits),
				array_size, subarray_size, 
				bucket_hash_bits);
	}
}

extern "C"
{

__global__ void
bucket_sort_pass1_32(
	const uint32 * __restrict__ keys,
	const uint16 * __restrict__ data,
	uint32 * __restrict__ key_prefix,
	uint16 * __restrict__ pass1_scratch,
	uint32 * __restrict__ sorted_offsets,
	const uint32 * __restrict__ array_sizes,
	uint32 max_array_size,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch)
{
	BucketSortPass1<uint32, uint16, TRANSFORM_NUM_THREADS>(
			keys, data, key_prefix, pass1_scratch, 
			sorted_offsets, array_sizes, 
			max_array_size, bucket_hash_bits, 
			num_key_arrays, key_array_batch);
}

__global__ void
bucket_sort_pass1_64(
	const uint64 * __restrict__ keys,
	const uint32 * __restrict__ data,
	uint32 * __restrict__ key_prefix,
	uint16 * __restrict__ pass1_scratch,
	uint32 * __restrict__ sorted_offsets,
	const uint32 * __restrict__ array_sizes,
	uint32 max_array_size,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch)
{
	BucketSortPass1<uint64, uint32, TRANSFORM_NUM_THREADS>(
			keys, data, key_prefix, pass1_scratch, 
			sorted_offsets, array_sizes, 
			max_array_size, bucket_hash_bits, 
			num_key_arrays, key_array_batch);
}

} // extern "C"

/*------------------------------------------------------------------------*/
union bucket_entry {
	uint32 word;
	struct {
		uint16 next;
		uint8 subarray;
		uint8 subarray_off;
	} llist;
};

template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void BucketSortPass2_OneBin(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	const uint32 * __restrict__ key_prefix,
	const uint16 * __restrict__ pass1_scratch,
	const uint32 * __restrict__ sorted_offsets,
	const uint32 * __restrict__ subarray_starts,
	bucket_entry * __restrict__ overflow,
	uint32 num_subarrays,
	uint32 bucket_hash_bits,
	uint32 which_qroot,
	found_t * __restrict__ found)
{
	const bool entire_key = KeyTraits<KeyType>::EntireKey;
	typedef cub::BlockScan<uint16, THREADS_PER_BLOCK, 
				cub::BLOCK_SCAN_RAKING> PrefixSum;

	__shared__ struct {
		uint32 num_overflow;
		union {
			uint32 stage1_bits0[1 << (HASH1_BITS-5)];
			bucket_entry hashtable[1 << HASH2_BITS];
		} d0;
		union {
			uint32 stage1_bits1[1 << (HASH1_BITS-5)];
			typename PrefixSum::TempStorage prefix_tmp;
		} d1;
	} shared_data;

	// stage1: set a bit in the first stage 1 table based
	// on the HASH1_BITS low-order bits of each key prefix;
	// set the corresponding bit in the second
	// table if a bit in the first table is set 2+ times

	// clear shared mem
	{
		uint32 * s = (uint32 *)&shared_data;
		uint32 shared_words = sizeof(shared_data) / sizeof(uint32);
		for (uint32 i = threadIdx.x; i < shared_words; 
				i += THREADS_PER_BLOCK) {
			s[i] = 0;
		}
		__syncthreads();
	}

	// fill the stage 1 bit arrays; give each warp a batch
	// of (unit stride) key prefixes to handle

	const uint32 stage1_mask = (1 << HASH1_BITS) - 1;
	const uint32 warp_size = 32;
	const uint32 my_warp = threadIdx.x / warp_size;
	const uint32 my_warp_lane = threadIdx.x % warp_size;

	for (uint32 i = my_warp; i < num_subarrays;
				i += THREADS_PER_BLOCK / warp_size) {
		uint32 batch = sorted_offsets[i];
		uint32 batch_off = batch & 0xffffff;
		uint32 batch_size = batch >> 24;
		for (uint32 j = my_warp_lane; j < batch_size; j += warp_size) {
			uint32 prefix = key_prefix[batch_off + j];
			uint32 bit = prefix & stage1_mask;
			uint32 update_loc = bit / 32;
			uint32 update_mask = 1 << (bit % 32);
			uint32 last_mask = atomicOr(shared_data.d0.stage1_bits0 + 
							update_loc, update_mask);
			if (last_mask & update_mask) {
				atomicOr(shared_data.d1.stage1_bits1 + 
						update_loc, update_mask);
			}
		}
	}
	__syncthreads(); // necessary for reading final bitfields

	// stage 2 is limited to keys whose stage1 mask occurs in
	// the second table; these are hashed and keys with the 
	// same hashes are linked into lists in parallel
	//
	// The hashtable is a concatenation of 1<<HASH2_BITS heads
	// of linked lists

	// clear the linked list heads

	bucket_entry * b = shared_data.d0.hashtable;
	const uint32 num_bins = 1 << HASH2_BITS;
	for (uint32 i = threadIdx.x; i < num_bins; i += THREADS_PER_BLOCK)
		b[i].word = 0;
	__syncthreads();

	// repeat the batch scan

	uint32 stage2_mask = (1 << HASH2_BITS) - 1;

	for (uint32 i = my_warp; i < num_subarrays;
				i += THREADS_PER_BLOCK / warp_size) {
		uint32 batch = sorted_offsets[i];
		uint32 batch_off = batch & 0xffffff;
		uint32 batch_size = batch >> 24;
		for (uint32 j = my_warp_lane; j < batch_size; j += warp_size) {
			uint32 prefix = key_prefix[batch_off + j];
			uint32 bit = prefix & stage1_mask;
			uint32 update_loc = bit / 32;
			uint32 update_mask = 1 << (bit % 32);

			if (shared_data.d1.stage1_bits1[update_loc] & update_mask) {

				// add prefix to the hashtable. We want the
				// hashtable bins to also store something, as that
				// increases the capacity of the table greatly

				// calculate the stage 2 bin to use

				uint32 bin = (prefix >> HASH1_BITS) & stage2_mask;

				// form the entry to add. We start by assuming 
				// bin is empty, and form a linked list entry
				// with one link (next = 0). The offsets to store
				// are 1-based, to distinguish them from an
				// empty entry that has offset 0

				bucket_entry new_entry;
				new_entry.llist.next = 0;
				new_entry.llist.subarray = i + 1;
				new_entry.llist.subarray_off = j;

				// attempt to add new_entry. If the linked list
				// head for the hashtable bin is empty (value 0), 
				// this will succeed and we are done

				bucket_entry curr_entry;
				curr_entry.word = atomicCAS(&b[bin].word, 0, 
							new_entry.word);
				if (curr_entry.llist.subarray != 0) {

					// linked list was not empty; reserve an
					// entry in the overflow array

					uint32 new_loc = atomicAdd(
							&shared_data.num_overflow, 1);

					if (new_loc < OVERFLOW_LIST_SIZE) {
						// point to it, make new_entry the
						// new head of list and push the 
						// previous head to overflow.
						// Note that curr_entry may have
						// changed in the meantime, but that's 
						// okay since we will always have 
						// to store something. The overflow
						// offset is 1-based

						new_entry.llist.next = new_loc + 1;
						curr_entry.word = atomicExch(&b[bin].word, 
									new_entry.word);
						overflow[new_loc] = curr_entry;
					}
				}
			}
		}
	}

	__syncthreads();

	// we need overflow entries to have a chance of collisions

	uint32 num_overflow = shared_data.num_overflow;
	if (num_overflow == 0)
		return;

	// proceed through the bins THREADS_PER_BLOCK at a time
	// (the prefix sum needs all threads contributing)

	for (uint32 batch_start = 0; batch_start < num_bins;
			batch_start += THREADS_PER_BLOCK) {

		// squeeze out bins with <= 1 entry 
		// (nothing to collide with)

		uint32 curr_bin = batch_start + threadIdx.x;
		uint16 save_bin = 0;

		if (curr_bin < num_bins && b[curr_bin].llist.next > 0)
			save_bin = 1;

		// prefix sum the nonempty bin numbers

		uint16 my_off;
		uint16 total_nonempty;
		PrefixSum(shared_data.d1.prefix_tmp).ExclusiveSum(
				save_bin, my_off, total_nonempty);

		// augment the overflow array with the surviving
		// hashtable bins

		if (save_bin && num_overflow + 
				my_off < OVERFLOW_LIST_SIZE) {
			overflow[num_overflow + my_off] = b[curr_bin];
		}

		// account for larger array size, prepare shared
		// memory for the next iteration

		num_overflow += total_nonempty;
		__syncthreads();
	}

	// start at each saved key and compare to all the others
	// downstream in its hashtable chain. We expect hashtable
	// chains to be rare and very short, and so use all the 
	// threads in the block to balance the load of potentially 
	// a quadratic number of comparisons

	num_overflow = min(num_overflow, OVERFLOW_LIST_SIZE);

	for (uint32 i = threadIdx.x; i < num_overflow; 
				i += THREADS_PER_BLOCK) {

		bucket_entry b0 = overflow[i];
		uint32 subarray0 = b0.llist.subarray - 1;
		uint32 batch0 = sorted_offsets[subarray0];
		uint32 offset0 = (batch0 & 0xffffff) + 
					b0.llist.subarray_off;
		uint32 key0 = key_prefix[offset0];

		uint16 next = b0.llist.next;

		while (next != 0) {
			bucket_entry b1 = overflow[next - 1];
			uint32 subarray1 = b1.llist.subarray - 1;
			uint32 batch1 = sorted_offsets[subarray1];
			uint32 offset1 = (batch1 & 0xffffff) + 
						b1.llist.subarray_off;
			uint32 key1 = key_prefix[offset1];

			if (key0 == key1) {
				if (entire_key) {
					// key prefix is the size of the key,
					// go straight to checking the data
					uint32 p0 = static_cast<uint32>(data[offset0]);
					uint32 p1 = static_cast<uint32>(data[offset1]);
					if (gcd(p0, p1) == 1) {
						// youppi!
						uint32 my_id = atomicAdd((uint32 *)found, 1) + 1;
						if (my_id < FOUND_ARRAY_SIZE) {
							found_t *f = found + my_id;
							f->offset = static_cast<uint64>(key1);
							f->p1 = p0;
							f->p2 = p1;
							f->which_qroot = which_qroot;
						}
					}
				}
				else {
					// key prefix matches, check whole keys by
					// looking up their original location (before 
					// pass 1 moved them)
					uint32 start0 = subarray_starts[subarray0] &
							0xffffff;
					uint32 start1 = subarray_starts[subarray1] &
							0xffffff;
					uint32 orig0 = start0 + pass1_scratch[offset0];
					uint32 orig1 = start1 + pass1_scratch[offset1];
					KeyType k0 = keys[orig0];
					KeyType k1 = keys[orig1];
					if (k0 == k1) {
						uint32 p0 = static_cast<uint32>(data[orig0]);
						uint32 p1 = static_cast<uint32>(data[orig1]);
						if (gcd(p0, p1) == 1) {
							// youppi!
							uint32 my_id = atomicAdd((uint32 *)found, 1) + 1;
							if (my_id < FOUND_ARRAY_SIZE) {
								found_t *f = found + my_id;
								f->offset = static_cast<uint64>(k0);
								f->p1 = p0;
								f->p2 = p1;
								f->which_qroot = which_qroot;
							}
						}
					}
				}
			}
			next = b1.llist.next;
		}
	}
	__syncthreads(); // make count of collision array visible
}

template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void BucketSortPass2(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	const uint32 * __restrict__ key_prefix,
	const uint16 * __restrict__ pass1_scratch,
	const uint32 * __restrict__ sorted_offsets,
	bucket_entry * __restrict__ overflow,
	uint32 max_array_size,
	uint32 num_subarrays,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch,
	uint32 qroot_batch_start,
	found_t * __restrict__ found)
{
	uint32 array_min = key_array_batch * blockIdx.y;
	uint32 array_max = min(num_key_arrays, array_min + key_array_batch);
	uint32 num_buckets = 1 << bucket_hash_bits;

	for (uint32 i = array_min; i < array_max; i++) {
		for (uint32 j = blockIdx.x; j < num_buckets; j += gridDim.x) {
			BucketSortPass2_OneBin<KeyType, DataType, 
					THREADS_PER_BLOCK,
					HASH1_BITS, HASH2_BITS>(
					keys + i * max_array_size,
					data + i * max_array_size,
					key_prefix + i * max_array_size,
					pass1_scratch + i * max_array_size,
					sorted_offsets + (i * num_buckets + 
							j) * num_subarrays,
					sorted_offsets + i * num_buckets * 
							num_subarrays,
					overflow + (i * num_buckets + 
							j) * OVERFLOW_LIST_SIZE,
					num_subarrays, bucket_hash_bits, 
					qroot_batch_start + i, found);
		}
	}
}

extern "C"
{

__global__ void
bucket_sort_pass2_32(
	const uint32 * __restrict__ keys,
	const uint16 * __restrict__ data,
	const uint32 * __restrict__ key_prefix,
	const uint16 * __restrict__ pass1_scratch,
	const uint32 * __restrict__ sorted_offsets,
	bucket_entry * __restrict__ overflow,
	uint32 max_array_size,
	uint32 num_subarrays,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch,
	uint32 qroot_batch_start,
	found_t * __restrict__ found)
{
	BucketSortPass2<uint32, uint16, TRANSFORM_NUM_THREADS, 14, 9>(
			keys, data, key_prefix, pass1_scratch,
			sorted_offsets, overflow, max_array_size,
			num_subarrays, bucket_hash_bits,
			num_key_arrays, key_array_batch, 
			qroot_batch_start, found);
}

__global__ void
bucket_sort_pass2_64(
	const uint64 * __restrict__ keys,
	const uint32 * __restrict__ data,
	const uint32 * __restrict__ key_prefix,
	const uint16 * __restrict__ pass1_scratch,
	const uint32 * __restrict__ sorted_offsets,
	bucket_entry * __restrict__ overflow,
	uint32 max_array_size,
	uint32 num_subarrays,
	uint32 bucket_hash_bits,
	uint32 num_key_arrays,
	uint32 key_array_batch,
	uint32 qroot_batch_start,
	found_t * __restrict__ found)
{
	BucketSortPass2<uint64, uint32, TRANSFORM_NUM_THREADS, 14, 9>(
			keys, data, key_prefix, pass1_scratch,
			sorted_offsets, overflow, max_array_size,
			num_subarrays, bucket_hash_bits,
			num_key_arrays, key_array_batch, 
			qroot_batch_start, found);
}

} // extern "C"

/*------------------------------------------------------------------------*/
union hash_entry {
	uint32 word;
	struct {
		uint16 key_off;
		uint16 next;
	} llist;
};

// abbreviated collision search, intended for a number
// of keys signficantly smaller than 1 << HASH1_BITS
template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void CollisionSearchOneBinSmall(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	hash_entry * __restrict__ overflow,
	uint32 start_off,
	uint32 end_off,
	uint32 sorted_bits,
	uint32 which_qroot,
	found_t * __restrict__ found)
{
	typedef cub::BlockScan<uint16, THREADS_PER_BLOCK, 
				cub::BLOCK_SCAN_RAKING> PrefixSum;

	__shared__ struct {
		uint32 num_overflow;
		union {
			uint32 stage1_bits0[1 << (HASH1_BITS-5)];
			hash_entry hashtable[1 << HASH2_BITS];
		} d0;
		union {
			uint32 stage1_bits1[1 << (HASH1_BITS-5)];
			typename PrefixSum::TempStorage prefix_tmp;
		} d1;
	} shared_data;

	// stage1: set a bit in the first stage 1 table based
	// on the HASH1_BITS low-order bits after sorted_bits
	// of each key; set the corresponding bit in the second
	// table if a bit in the first table is set 2+ times

	// clear shared mem
	{
		uint32 * s = (uint32 *)&shared_data;
		uint32 shared_words = sizeof(shared_data) / sizeof(uint32);
		for (uint32 i = threadIdx.x; i < shared_words; 
				i += THREADS_PER_BLOCK) {
			s[i] = 0;
		}
		__syncthreads();
	}

	// fill the stage 1 bit arrays

	uint32 stage1_mask = (1 << HASH1_BITS) - 1;

	for (uint32 i = start_off + threadIdx.x; i < end_off;
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bit = (uint32)(key >> sorted_bits) & stage1_mask;
		uint32 update_loc = bit / 32;
		uint32 update_mask = 1 << (bit % 32);
		uint32 last_mask = atomicOr(shared_data.d0.stage1_bits0 + 
						update_loc, update_mask);
		if (last_mask & update_mask) {
			atomicOr(shared_data.d1.stage1_bits1 + 
					update_loc, update_mask);
		}
	}
	__syncthreads(); // necessary for reading final bitfields

	// stage 2 is limited to keys whose stage1 mask occurs in
	// the second table; these are hashed and keys with the 
	// same hashes are linked into lists in parallel
	//
	// The hashtable is a concatenation of 1<<HASH2_BITS heads
	// of linked lists

	// clear the linked list heads

	hash_entry * h = shared_data.d0.hashtable;
	const uint32 num_bins = 1 << HASH2_BITS;
	for (uint32 i = threadIdx.x; i < num_bins; i += THREADS_PER_BLOCK)
		h[i].word = 0;
	__syncthreads();

	uint32 stage2_mask = (1 << HASH2_BITS) - 1;
	uint32 stage2_shift = sorted_bits + HASH1_BITS;

	for (uint32 i = start_off + threadIdx.x; i < end_off;
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bit = (uint32)(key >> sorted_bits) & stage1_mask;
		uint32 update_loc = bit / 32;
		uint32 update_mask = 1 << (bit % 32);

		if (shared_data.d1.stage1_bits1[update_loc] & update_mask) {

			// add offset i to the hashtable. We want the
			// hashtable bins to also store keys, as that
			// increases the capacity of the table greatly

			// calculate the bin to use

			uint32 bin = (uint32)(key >> stage2_shift) & stage2_mask;

			// form the entry to add. We start by assuming 
			// bin is empty, and form a linked list entry
			// with one link (next = 0). The offsets to store
			// are 1-based, to distinguish them from an
			// empty entry that has offset 0

			hash_entry new_entry;
			new_entry.llist.key_off = i - start_off + 1;
			new_entry.llist.next = 0;

			// attempt to add new_entry. If the linked list
			// head for the hashtable bin is empty (value 0), 
			// this will succeed and we are done

			hash_entry curr_entry;
			curr_entry.word = atomicCAS(&h[bin].word, 0, 
						new_entry.word);
			if (curr_entry.llist.key_off != 0) {

				// linked list was not empty; reserve an
				// entry in the overflow array

				uint32 new_loc = atomicAdd(
						&shared_data.num_overflow, 1);

				// point to it, make new_entry the
				// new head of list and push the 
				// previous head to overflow.
				// Note that curr_entry may have
				// changed in the meantime, but that's 
				// okay since we will always have 
				// to store something. The overflow
				// offset is 1-based

				new_entry.llist.next = new_loc + 1;
				curr_entry.word = atomicExch(&h[bin].word, 
							new_entry.word);
				overflow[start_off + new_loc] = curr_entry;
			}
		}
	}

	__syncthreads();

	// we need overflow entries to have a chance of collisions

	uint32 num_overflow = shared_data.num_overflow;
	if (num_overflow == 0)
		return;

	// proceed through the bins THREADS_PER_BLOCK at a time
	// (the prefix sum needs all threads contributing)

	for (uint32 batch_start = 0; batch_start < num_bins;
			batch_start += THREADS_PER_BLOCK) {

		// squeeze out bins with <= 1 entry 
		// (nothing to collide with)

		uint32 curr_bin = batch_start + threadIdx.x;
		uint16 save_bin = 0;

		if (curr_bin < num_bins && h[curr_bin].llist.next > 0)
			save_bin = 1;

		// prefix sum the nonempty bin numbers

		uint16 my_off;
		uint16 total_nonempty;
		PrefixSum(shared_data.d1.prefix_tmp).ExclusiveSum(
				save_bin, my_off, total_nonempty);

		// augment the overflow array with the surviving
		// hashtable bins

		if (save_bin) {
			overflow[start_off + num_overflow + 
					my_off] = h[curr_bin];
		}

		// account for larger array size, prepare shared
		// memory for the next iteration

		num_overflow += total_nonempty;
		__syncthreads();
	}

	// start at each saved key and compare to all the others
	// downstream in its hashtable chain. We expect hashtable
	// chains to be rare and very short, and so use all the 
	// threads in the block to balance the load of potentially 
	// a quadratic number of comparisons

	for (uint32 i = threadIdx.x; i < num_overflow; 
				i += THREADS_PER_BLOCK) {

		hash_entry h0 = overflow[start_off + i];
		uint32 offset0 = start_off + h0.llist.key_off - 1;
		KeyType key0 = keys[offset0];

		uint16 next = h0.llist.next;

		while (next != 0) {
			hash_entry h1 = overflow[start_off + next - 1];
			uint32 offset1 = start_off + h1.llist.key_off - 1;
			KeyType key1 = keys[offset1];

			if (key0 == key1) {
				uint32 p0 = static_cast<uint32>(data[offset0]);
				uint32 p1 = static_cast<uint32>(data[offset1]);
				if (gcd(p0, p1) == 1) {
					// youppi!
					uint32 my_id = atomicAdd((uint32 *)found, 1) + 1;
					if (my_id < FOUND_ARRAY_SIZE) {
						found_t *f = found + my_id;
						f->offset = static_cast<uint64>(key1);
						f->p1 = p0;
						f->p2 = p1;
						f->which_qroot = which_qroot;
					}
				}
			}
			next = h1.llist.next;
		}
	}
	__syncthreads(); // make count of found array visible
}

template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void CollisionSearchUnsortedSmall(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	uint32 * __restrict__ collision_scratch,
	uint32 qroot_batch_start,
	uint32 max_array_size,
	const uint32 * __restrict__ array_sizes,
	uint32 num_key_arrays,
	uint32 key_array_batch,
	found_t * __restrict__ found)
{
	uint32 array_min = key_array_batch * blockIdx.y;
	uint32 array_max = min(num_key_arrays, array_min + key_array_batch);

	// Note that the number of elements in array i below
	// was not previously clamped to the maximum, so do
	// that here

	for (uint32 i = array_min; i < array_max; i++) {

		CollisionSearchOneBinSmall<KeyType, DataType, THREADS_PER_BLOCK,
					HASH1_BITS, HASH2_BITS>(
				keys + i * max_array_size,
				data + i * max_array_size,
				(hash_entry *)(collision_scratch + i * max_array_size),
				0, min(array_sizes[i], max_array_size), 
				0, qroot_batch_start + i, found);
	}
}

extern "C"
{

__global__ void
collision_search_unsorted32_small(
	const uint32 * __restrict__ keys, 
	const uint16 * __restrict__ data,
	uint32 * __restrict__ collision_scratch,
	uint32 qroot_batch_start,
	uint32 max_array_size,
	const uint32 * __restrict__ array_sizes, 
	uint32 num_key_arrays,
	uint32 key_array_batch,
	found_t * __restrict__ found)
{
	CollisionSearchUnsortedSmall<uint32, uint16, 
			TRANSFORM_NUM_THREADS, 14, 9>(
				keys, data, collision_scratch, 
				qroot_batch_start, max_array_size, 
				array_sizes, num_key_arrays, 
				key_array_batch, found);
}

} // extern "C"


#if __CUDA_ARCH__ >= 700  //-------  older cards will not have __match_any_sync
template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void CollisionSearchOneBinLarge(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	uint32 * __restrict__ sorted_offsets,
	uint32 start_off,
	uint32 end_off,
	uint32 sorted_bits,
	uint32 which_qroot,
	found_t * __restrict__ found)
{
	typedef cub::BlockScan<uint32, THREADS_PER_BLOCK, 
				cub::BLOCK_SCAN_RAKING> PrefixSum;

	__shared__ struct {
		uint32 num_overflow;
		union {
			uint32 stage1_bits0[1 << (HASH1_BITS-5)];
			uint32 bucket_size[(1 << HASH2_BITS) + 1];
		} d0;
		union {
			uint32 stage1_bits1[1 << (HASH1_BITS-5)];
		} d1;
		typename PrefixSum::TempStorage prefix_tmp;
	} shared_data;

	// stage1: set a bit in the first stage 1 table based
	// on the HASH1_BITS low-order bits after sorted_bits
	// of each key; set the corresponding bit in the second
	// table if a bit in the first table is set 2+ times

	uint32 stage1_mask = (1 << HASH1_BITS) - 1;

	// clear shared mem
	{
		uint32 * s = (uint32 *)&shared_data;
		uint32 shared_words = sizeof(shared_data) / sizeof(uint32);
		for (uint32 i = threadIdx.x; i < shared_words; 
				i += THREADS_PER_BLOCK) {
			s[i] = 0;
		}
		__syncthreads();
	}

	// fill the stage 1 bit arrays

	for (uint32 i = start_off + threadIdx.x; i < end_off; i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bit = (uint32)(key >> sorted_bits) & stage1_mask;
		uint32 update_loc = bit / 32;
		uint32 update_mask = 1 << (bit % 32);
		uint32 last_mask = atomicOr(shared_data.d0.stage1_bits0 + 
						update_loc, update_mask);
		if (last_mask & update_mask) {
			atomicOr(shared_data.d1.stage1_bits1 + 
					update_loc, update_mask);
		}
	}
	__syncthreads(); // necessary for reading final bitfields

	// stage 2 is limited to keys whose stage1 mask occurs in
	// the second table; these are hashed and keys with the 
	// same hashes are bucket sorted

	// clear the bucket sizes

	uint32 * buckets = shared_data.d0.bucket_size;
	const uint32 num_bins = 1 << HASH2_BITS;
	for (uint32 i = threadIdx.x; i < num_bins; 
				i += THREADS_PER_BLOCK) {
		buckets[i] = 0;
	}
	__syncthreads();

	uint32 stage2_mask = (1 << HASH2_BITS) - 1;

	// count the surviving keys in each bin

	for (uint32 i = start_off + threadIdx.x; i < end_off; 
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bit = (uint32)(key >> sorted_bits) & stage1_mask;
		uint32 update_loc = bit / 32;
		uint32 update_mask = 1 << (bit % 32);

		if (shared_data.d1.stage1_bits1[update_loc] & update_mask) {
			uint32 bin = (uint32)(key >> sorted_bits) & stage2_mask;
			atomicAdd(buckets + bin, 1);
		}
	}

	// proceed through the bins THREADS_PER_BLOCK at a time
	// (the prefix sum needs all threads contributing)

	uint32 num_survivors = 0;

	for (uint32 batch_start = 0; batch_start < num_bins;
			batch_start += THREADS_PER_BLOCK) {

		// fence off shared memory from previous loop

		__syncthreads();

		// bins must have more than 1 entry (need
		// something to collide with)

		uint32 my_bin = batch_start + threadIdx.x;
		uint32 my_size = 0;

		if (my_bin < num_bins) {
			my_size = buckets[my_bin];
			if (my_size == 1)
				my_size = 0;
		}

		// prefix sum the bin sizes

		uint32 my_off;
		uint32 curr_survivors;
		PrefixSum(shared_data.prefix_tmp).ExclusiveSum(
				my_size, my_off, curr_survivors);

		// save the resulting offset

		if (my_bin < num_bins)
			buckets[my_bin] = num_survivors + my_off;
		num_survivors += curr_survivors;
	}

	// save last offset
	if (threadIdx.x == 0)
		buckets[num_bins] = num_survivors;
	__syncthreads();

	// place offsets of survivors in their respective bin,
	// along with the 16 bits above HASH2_BITS;
	// reuse the top half of each bucket entry for the current
	// offset, to allow binning in parallel

	uint32 shift2 = sorted_bits + HASH2_BITS;
	for (uint32 i = start_off + threadIdx.x; i < end_off; 
				i += THREADS_PER_BLOCK) {
		KeyType key = keys[i];
		uint32 bit = (uint32)(key >> sorted_bits) & stage1_mask;
		uint32 update_loc = bit / 32;
		uint32 update_mask = 1 << (bit % 32);

		if (shared_data.d1.stage1_bits1[update_loc] & update_mask) {
			uint32 bin = (uint32)(key >> sorted_bits) & stage2_mask;
			uint32 my_bin_off = atomicAdd(buckets + bin, 1 << 16);
			uint32 bin_off = my_bin_off & 0xffff;
			uint32 res = (i - start_off) << 16 | 
					((uint32)(key >> shift2) & 0xffff);
			sorted_offsets[start_off + bin_off + 
					(my_bin_off >> 16)] = res;
		}
	}

	__syncthreads();
	
	// use a warp to process each bin

	const uint32 warp_size = 32;
	uint32 my_warp_lane = threadIdx.x % warp_size;

	for (uint32 bin = threadIdx.x / warp_size; bin < num_bins; 
			bin += THREADS_PER_BLOCK / warp_size) {

		uint32 bin_start = buckets[bin] & 0xffff;
		uint32 bin_end = buckets[bin + 1] & 0xffff;
		uint32 num_keys = min(warp_size, bin_end - bin_start);

		if (my_warp_lane >= num_keys)
			continue;

		// perform warp-wide all-against-all compare,
		// continue only if there is a match in a higher-
		// numbered lane

		uint32 read_val0 = sorted_offsets[start_off + 
					bin_start + my_warp_lane];
		uint32 match_mask = __match_any_sync(
					0xffffffff >> (32 - num_keys), 
					read_val0 & 0xffff);
		uint32 curr_match_lane = my_warp_lane;
		uint32 curr_match_mask = (match_mask >> curr_match_lane) & (~1);
		if (!curr_match_mask)
			continue;

		// at least two of the keys in the bin have
		// a 16-bit match, and current thread owns
		// the lower-indexed one; test all the other
		// match candidates owned by higher warp
	    	// lanes for exact equality

		uint32 key_off0 = start_off + (read_val0 >> 16);
		KeyType key0 = keys[key_off0];
		do {

			uint32 next_lane = curr_match_lane + 
						__ffs(curr_match_mask) - 1;
			uint32 read_val1 = sorted_offsets[start_off + 
						bin_start + next_lane];
			uint32 key_off1 = start_off + (read_val1 >> 16);
			KeyType key1 = keys[key_off1];

			if (key0 == key1) {
				uint32 p0 = static_cast<uint32>(data[key_off0]);
				uint32 p1 = static_cast<uint32>(data[key_off1]);
				if (gcd(p0, p1) == 1) {
					// youppi!
					uint32 my_id = atomicAdd((uint32 *)found, 1) + 1;
					if (my_id < FOUND_ARRAY_SIZE) {
						found_t *f = found + my_id;
						f->offset = static_cast<uint64>(key1);
						f->p1 = p0;
						f->p2 = p1;
						f->which_qroot = which_qroot;
					}
				}
			}

			curr_match_lane = next_lane;
			curr_match_mask = (match_mask >> curr_match_lane) & (~1);
		} while (curr_match_mask);
	}
	__syncthreads(); // make count of found array visible
}

template<typename KeyType, typename DataType,
	uint32 THREADS_PER_BLOCK,
	uint32 HASH1_BITS, uint32 HASH2_BITS>
__device__ void CollisionSearchUnsortedLarge(
	const KeyType * __restrict__ keys,
	const DataType * __restrict__ data,
	uint32 * __restrict__ collision_scratch,
	uint32 qroot_batch_start,
	uint32 max_array_size,
	const uint32 * __restrict__ array_sizes,
	uint32 num_key_arrays,
	uint32 key_array_batch,
	found_t * __restrict__ found)
{
	uint32 array_min = key_array_batch * blockIdx.y;
	uint32 array_max = min(num_key_arrays, array_min + key_array_batch);

	// Note that the number of elements in array i below
	// was not previously clamped to the maximum, so do
	// that here

	for (uint32 i = array_min; i < array_max; i++) {

		CollisionSearchOneBinLarge<KeyType, DataType, THREADS_PER_BLOCK,
					HASH1_BITS, HASH2_BITS>(
				keys + i * max_array_size,
				data + i * max_array_size,
				collision_scratch + i * max_array_size,
				0, min(array_sizes[i], max_array_size), 
				0, qroot_batch_start + i, found);
	}
}

extern "C"
{

__global__ void
collision_search_unsorted32_large(
	const uint32 * __restrict__ keys, 
	const uint16 * __restrict__ data,
	uint32 * __restrict__ collision_scratch,
	uint32 qroot_batch_start,
	uint32 max_array_size,
	const uint32 * __restrict__ array_sizes, 
	uint32 num_key_arrays,
	uint32 key_array_batch,
	found_t * __restrict__ found)
{
	CollisionSearchUnsortedLarge<uint32, uint16, 
			TRANSFORM_NUM_THREADS, 14, 9>(
				keys, data, collision_scratch, 
				qroot_batch_start, max_array_size, 
				array_sizes, num_key_arrays, 
				key_array_batch, found);
}

} // extern "C"

#endif // __CUDA_ARCH__ >= 700
