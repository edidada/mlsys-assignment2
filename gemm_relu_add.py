from typing import Tuple

from tvm import tir
from tvm.script import tir as T
from tvm.tir.schedule import BlockRV

M = 2048
N = 2048
K = 2048


@T.prim_func
def gemm_relu_add(
    A: T.Buffer((M, K), "float32"),
    B: T.Buffer((K, N), "float32"),
    C: T.Buffer((M, N), "float32"),
    D: T.Buffer((M, N), "float32"),
) -> None:
    matmul = T.alloc_buffer((M, N), "float32", scope="global")
    relu = T.alloc_buffer((M, N), "float32", scope="global")
    # Compute GeMM
    for i, j, k in T.grid(M, N, K):
        with T.block("gemm"):
            vi = T.axis.spatial(M, i)
            vj = T.axis.spatial(N, j)
            vk = T.axis.reduce(K, k)
            with T.init():
                matmul[vi, vj] = T.float32(0)
            matmul[vi, vj] += A[vi, vk] * B[vk, vj]
    # Compute ReLU
    for i, j in T.grid(M, N):
        with T.block("relu"):
            vi = T.axis.spatial(M, i)
            vj = T.axis.spatial(N, j)
            relu[vi, vj] = T.max(matmul[vi, vj], T.float32(0))
    # Compute add
    for i, j in T.grid(M, N):
        with T.block("add"):
            vi = T.axis.spatial(M, i)
            vj = T.axis.spatial(N, j)
            D[vi, vj] = relu[vi, vj] + C[vi, vj]


def manual_schedule() -> tir.Schedule:
    """The function that manually schedules and optimizes
    the GeMM + ReLU + add workload.

    Returns
    -------
    sch : tir.Schedule
        The schedule of the GeMM + ReLU + add workload.

    Note
    ----
    You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    """
    # Create a schedule from the workload.
    sch = tir.Schedule(gemm_relu_add)
    # Define the shared memory tile sizes and register tile sizes.
    tile_x, tile_y, tile_k = 64, 64, 64
    thread_tile_x, thread_tile_y, thread_tile_k = 4, 4, 1

    # Step 1. Shared memory tiling.
    A_shared, B_shared = shared_memory_tiling(sch, tile_x, tile_y, tile_k)
    # Step 2. Register tiling.
    register_tiling(sch, thread_tile_x, thread_tile_y, thread_tile_k)
    # Step 3. Cooperative fetching.
    cooperative_fetching(
        sch, A_shared, B_shared, tile_x // thread_tile_x, tile_y // thread_tile_y
    )
    # Step 4. Write cache.
    write_cache(sch)
    # Step 5. Epilogue fusion.
    epilogue_fusion(sch)

    return sch


def shared_memory_tiling(
    sch: tir.Schedule, tile_x: int, tile_y: int, tile_k: int
) -> Tuple[BlockRV, BlockRV]:
    """The implementation of shared memory tiling.

    Parameters
    ----------
    sch : tir.Schedule
        The schedule instance.

    tile_x : int
        The shared memory tile size along the `M` dimension.

    tile_y : int
        The shared memory tile size along the `N` dimension.

    tile_k : int
        The shared memory tile size along the `K` dimension.

    Returns
    -------
    A_shared : tir.schedule.BlockRV
        The generated shared memory read stage of `A`.
        It is returned for the cooperative fetching in later tasks.

    B_shared : tir.schedule.BlockRV
        The generated shared memory read stage of `B`.
        It is returned for the cooperative fetching in later tasks.

    Note
    ----
    - You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    - We do not return `sch`, because it is in-place updated during scheduling.
    """
    block_gemm = sch.get_block("gemm")
    # Fetch the loops outside the "gemm" block.
    i, j, k = sch.get_loops(block_gemm)

    # Split loop `i` into an outer loop and an inner loop with regard to tile_x.
    # Here `None` in `factors` means the factor of this loop will be
    # automatically inferred.
    i_outer, i_inner = sch.split(i, factors=[None, tile_x])
    j_outer, j_inner = sch.split(j, factors=[None, tile_y])
    k_outer, k_inner = sch.split(k, factors=[None, tile_k])
    sch.reorder(i_outer, j_outer, k_outer, i_inner, j_inner, k_inner)
    sch.bind(i_outer, "blockIdx.x")
    sch.bind(j_outer, "blockIdx.y")

    # NOTE: by finishing the schedule above, you have already specified
    # the computation region of each thread block.
    # You can use
    # sch.show()
    # to print out the function to get a sense of how it is right now.
    # We recommend you to frequently use `sch.show()` between step
    # for better understanding of this assignment and how the optimization
    # works in general.

    # Generate the shared memory read stage for `A`.
    # `A` is the first buffer in block "gemm"'s read region
    # (shown in `T.reads` in the printed out function).
    # So the read buffer index for `A` is 0.
    A_shared = sch.cache_read(block_gemm, read_buffer_index=0, storage_scope="shared")
    sch.compute_at(A_shared, k_outer)
    B_shared = sch.cache_read(block_gemm, read_buffer_index=1, storage_scope="shared")
    sch.compute_at(B_shared, k_outer)

    return A_shared, B_shared


def register_tiling(
    sch: tir.Schedule,
    thread_tile_x: int,
    thread_tile_y: int,
    thread_tile_k: int,
) -> None:
    """The implementation of register tiling.

    Parameters
    ----------
    sch : tir.Schedule
        The schedule instance.

    thread_tile_x : int
        The register tile size along the `M` dimension.

    thread_tile_y : int
        The register tile size along the `N` dimension.

    thread_tile_k : int
        The register tile size along the `K` dimension.

    Note
    ----
    - You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    - We do not return `sch`, because it is in-place updated during scheduling.
    """
    block_gemm = sch.get_block("gemm")
    # Fetch the last three loops of the "gemm" block,
    # which are exactly the `i_inner`, `j_inner` and `k_inner` you get
    # in the last task.
    i, j, k = sch.get_loops(block_gemm)[-3:]

    i_thread, i_reg = sch.split(i, factors=[None, thread_tile_x])
    j_thread, j_reg = sch.split(j, factors=[None, thread_tile_y])
    k_outer, k_reg = sch.split(k, factors=[None, thread_tile_k])
    sch.reorder(i_thread, j_thread, k_outer, i_reg, j_reg, k_reg)
    sch.bind(i_thread, "threadIdx.x")
    sch.bind(j_thread, "threadIdx.y")
    A_local = sch.cache_read(block_gemm, 0, "local")
    sch.compute_at(A_local, k_outer)
    B_local = sch.cache_read(block_gemm, 1, "local")
    sch.compute_at(B_local, k_outer)


def cooperative_fetching(
    sch: tir.Schedule,
    A_shared: BlockRV,
    B_shared: BlockRV,
    thread_extent_x: int,
    thread_extent_y: int,
) -> None:
    """The implementation of cooperative fetching.

    Parameters
    ----------
    sch : tir.Schedule
        The schedule instance.

    A_shared : tir.schedule.BlockRV
        The shared memory read stage of `A` generated by shared memory tiling.

    B_shared : tir.schedule.BlockRV
        The shared memory read stage of `B` generated by shared memory tiling.

    thread_extent_x : int
        The number of threads along the `x` dimension in a thread block,
        or equivalently, the value of `blockDim.x` in GPU.

    thread_extent_y : int
        The number of threads along the `y` dimension in a thread block,
        or equivalently, the value of `blockDim.y` in GPU.

    Note
    ----
    - You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    - We do not return `sch`, because it is in-place updated during scheduling.
    """

    def _cooperative_fetching_impl(block: BlockRV):
        row, col = sch.get_loops(block)[-2:]
        fused = sch.fuse(row, col)
        _, thread_y, thread_x = sch.split(
            fused, factors=[None, thread_extent_y, thread_extent_x]
        )
        sch.bind(thread_y, "threadIdx.y")
        sch.bind(thread_x, "threadIdx.x")

    _cooperative_fetching_impl(A_shared)
    _cooperative_fetching_impl(B_shared)


def write_cache(sch: tir.Schedule) -> None:
    """The implementation of write cache.

    Parameters
    ----------
    sch : tir.Schedule
        The schedule instance.

    Note
    ----
    - You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    - We do not return `sch`, because it is in-place updated during scheduling.
    """
    block_gemm = sch.get_block("gemm")
    # Store the per-thread register tile after its reduction loop.
    write_cache_loc = sch.get_loops(block_gemm)[4]
    local_write = sch.cache_write(block_gemm, 0, "local")
    sch.reverse_compute_at(local_write, write_cache_loc)


def epilogue_fusion(sch: tir.Schedule) -> None:
    """The implementation of epilogue_fusion.

    Parameters
    ----------
    sch : tir.Schedule
        The schedule instance.

    Note
    ----
    - You can use `sch.show()` to print out the function after
    scheduling so far at any time.
    - We do not return `sch`, because it is in-place updated during scheduling.
    """
    sch.reverse_compute_inline(sch.get_block("add"))
    sch.reverse_compute_inline(sch.get_block("relu"))


if __name__ == "__main__":
    sch = manual_schedule()
    sch.show()
