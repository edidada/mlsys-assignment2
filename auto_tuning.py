import tempfile

import tvm
from tvm import meta_schedule as ms
from tvm import tir
from tvm.meta_schedule.space_generator import ScheduleFn

from evaluate import test_numerical_correctness
from gemm_relu_add import gemm_relu_add


def auto_tuning_schedule(sch: tir.Schedule) -> tir.Schedule:
    """The function that defines the schedule space for automatic tuning.

    Parameters
    ----------
    sch : tir.Schedule
        An empty schedule of the GeMM + ReLU + add workload.

    Returns
    -------
    sch : tir.Schedule
        The updated schedule of the GeMM + ReLU + add workload.
    """

    # Keep sampled RVs in the split instructions so trace mutation changes
    # actual tile sizes, rather than just disconnected sampling decisions.
    reg_x = sch.sample_categorical([4, 8], [0.5, 0.5])
    reg_y = sch.sample_categorical([4, 8], [0.5, 0.5])
    tile_k = sch.sample_categorical([16, 32, 64], [1 / 3] * 3)
    block = sch.get_block("gemm")
    i, j, k = sch.get_loops(block)
    bx, tx, ix = sch.split(i, factors=[None, 8, reg_x])
    by, ty, iy = sch.split(j, factors=[None, 8, reg_y])
    ko, ki = sch.split(k, factors=[None, tile_k])
    kr, ik = sch.split(ki, factors=[None, 1])
    sch.reorder(bx, by, ko, tx, ty, kr, ix, iy, ik)
    sch.bind(bx, "blockIdx.x")
    sch.bind(by, "blockIdx.y")
    sch.bind(tx, "threadIdx.x")
    sch.bind(ty, "threadIdx.y")
    shared_a = sch.cache_read(block, 0, "shared")
    sch.compute_at(shared_a, ko, preserve_unit_loops=True)
    shared_b = sch.cache_read(block, 1, "shared")
    sch.compute_at(shared_b, ko, preserve_unit_loops=True)
    local_a = sch.cache_read(block, 0, "local")
    sch.compute_at(local_a, kr, preserve_unit_loops=True)
    local_b = sch.cache_read(block, 1, "local")
    sch.compute_at(local_b, kr, preserve_unit_loops=True)
    for stage in (shared_a, shared_b):
        row, col = sch.get_loops(stage)[-2:]
        fused = sch.fuse(row, col)
        _, fy, fx = sch.split(fused, factors=[None, 8, 8])
        sch.bind(fy, "threadIdx.y")
        sch.bind(fx, "threadIdx.x")
    local_write = sch.cache_write(block, 0, "local")
    sch.reverse_compute_at(local_write, ty, preserve_unit_loops=True)
    sch.reverse_compute_inline(sch.get_block("add"))
    sch.reverse_compute_inline(sch.get_block("relu"))

    return sch


def auto_tune():
    with tempfile.TemporaryDirectory() as work_dir:
        target = tvm.target.Target(
            {
                "kind": "cuda",
                "max_shared_memory_per_block": 49152,
                "max_threads_per_block": 1024,
                "thread_warp_size": 32,
            }
        )
        # Tune the workload and record the evaluated schedules into the database.
        database = ms.tir_integration.tune_tir(
            mod=gemm_relu_add,
            target=target,
            work_dir=work_dir,
            max_trials_global=64,  # We try 64 schedules in the search space.
            num_trials_per_iter=32,
            space=ScheduleFn(sch_fn=auto_tuning_schedule),
        )
        # Retrieve the best performant schedule from the database.
        sch = ms.tir_integration.compile_tir(database, gemm_relu_add, target)
        assert sch is not None, "No valid schedule found!"
        # Print out the optimized function and the schedule.
        sch.mod.show()
        sch.trace.show()
        # Test the numerical correctness.
        test_numerical_correctness(sch)


if __name__ == "__main__":
    auto_tune()
