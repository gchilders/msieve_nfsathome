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

#include <cuda_xface.h>

#ifdef  HAVE_CUDA

/*------------------------------------------------------------------------*/
void
gpu_init(gpu_config_t *config)
{
	int32 i, j;

	/* determine the specifics of CUDA GPUs using the 14 different
	   methods in the Nvidia documentation */

	memset(config, 0, sizeof(gpu_config_t));

	CUDA_TRY(cuInit(0))
	CUDA_TRY(cuDeviceGetCount(&config->num_gpu))
	if (config->num_gpu == 0)
		return;

	for (i = 0; i < (int32)config->num_gpu; i++) {
		CUdevice device;
		CUdevprop prop;
		gpu_info_t *info = config->info + i;

		CUDA_TRY(cuDeviceGet(&device, i))

		info->device_handle = device;

		CUDA_TRY(cuDeviceGetName(info->name,
				sizeof(info->name), device))
		CUDA_TRY(cuDeviceComputeCapability(
				&info->compute_version_major,
				&info->compute_version_minor, device))
		CUDA_TRY(cuDeviceGetProperties(&prop, device))

		info->clock_speed = prop.clockRate;
		info->constant_mem_size = prop.totalConstantMemory;
		info->shared_mem_size = prop.sharedMemPerBlock;
		info->registers_per_block = prop.regsPerBlock;
		info->max_threads_per_block = prop.maxThreadsPerBlock;
		info->warp_size = prop.SIMDWidth;
		for (j = 0; j < 3; j++) {
			info->max_thread_dim[j] = prop.maxThreadsDim[j];
			info->max_grid_size[j] = prop.maxGridSize[j];
		}
		
		CUDA_TRY(cuDeviceTotalMem(
			&info->global_mem_size, device))

		CUDA_TRY(cuDeviceGetAttribute(&info->can_overlap,
				CU_DEVICE_ATTRIBUTE_GPU_OVERLAP, device))

		CUDA_TRY(cuDeviceGetAttribute(&info->num_compute_units,
				CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
				device))

		CUDA_TRY(cuDeviceGetAttribute(&info->has_timeout,
				CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT,
				device))
	}
}

/*------------------------------------------------------------------------*/
void gpu_launch_init(CUmodule gpu_module, const char *func_name,
			gpu_launch_t *launch)
{
	memset(launch, 0, sizeof(gpu_launch_t));

	CUDA_TRY(cuModuleGetFunction(&launch->kernel_func,
			gpu_module, func_name))

	CUDA_TRY(cuFuncGetAttribute(&launch->threads_per_block,
			CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
			launch->kernel_func))

	CUDA_TRY(cuFuncGetAttribute(&launch->num_regs,
			CU_FUNC_ATTRIBUTE_NUM_REGS,
			launch->kernel_func))

	CUDA_TRY(cuFuncGetAttribute(&launch->static_shared_mem,
			CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
			launch->kernel_func))
}

#endif
