# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
import numpy as np
import torch
import os
import tempfile
import subprocess
import shutil
import sys
import sysconfig
import json

from ._native.core import *
from ._native.kernel import get_key_paths, KNGraph, TBGraph
from .speculative import (
    SpecDecodeConfig,
    PromptLookupConfig,
)
from .multigpu import (
  auto_select_allreduce_implementation
)
from typing import Optional
from .kv_planner import KVGroupSpec

def prefill_skip_code(positions: list[int]) -> str:
    """SuperInfer: `mpk_prefill_skip_bits`, bit p of word p / 32 set for each task position in `positions`."""
    words = [0] * (max(positions) // 32 + 1)
    for p in positions:
        words[p >> 5] |= 1 << (p & 31)
    body = ",".join(str(w) for w in words)
    return f"\n__device__ unsigned int mpk_prefill_skip_bits[{len(words)}] = {{{body}}};\n"


def draft_rows_code(positions: list[int], rows: int, task_count: int) -> str:
    """The draft's private row metadata; never change the scheduler's target metadata."""
    if rows < 1 or not positions or any(p < 0 or p >= task_count for p in positions):
        raise ValueError("draft rows: require positive rows and nonempty in-range task positions")
    words = [0] * ((task_count + 31) // 32)
    for p in positions:
        words[p >> 5] |= 1 << (p & 31)
    body = ",".join(str(w) for w in words)
    bits = f"\n__device__ unsigned int mpk_draft_row_bits[{len(words)}] = {{{body}}};\n"
    indptr = f"__device__ int mpk_draft_qo_indptr[2] = {{0,{rows}}};\n"
    return bits + indptr


HARD_CODE = """
#include <Python.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

extern std::string g_task_graph_json_path;

static PyObject *init_func(PyObject *self, PyObject *args) {
  PyObject *meta_list, *py_profiler_buffer, *tensor_names_list, *tensor_ptrs_list, *py_json_path, *kv_block_sizes_list, *kv_window_sizes_list;
  std::vector<void*> meta_tensors;
  std::vector<std::string> model_tensor_names;
  std::vector<void*> model_tensor_ptrs;
  std::vector<int> kv_group_block_sizes;
  std::vector<int> kv_group_window_sizes;
  int my_mpi_rank, num_workers, num_local_schedulers, num_remote_schedulers, max_seq_length, total_num_requests;
  long long eos_token_id;
  int allocate_nvshmem_teams;
  void *profiler_buffer;

  if (!PyArg_ParseTuple(args, "OOiiiiiiLiOOOOO", &meta_list, &py_profiler_buffer, &my_mpi_rank, &num_workers, &num_local_schedulers, &num_remote_schedulers, &max_seq_length, &total_num_requests, &eos_token_id, &allocate_nvshmem_teams, &tensor_names_list, &tensor_ptrs_list, &py_json_path, &kv_block_sizes_list, &kv_window_sizes_list)) {
    PyErr_SetString(PyExc_TypeError, "Invalid parameters");
    return NULL;
  }

  if(!PyList_Check(meta_list)) {
    PyErr_SetString(PyExc_TypeError, "arg1 must be a list.");
    return NULL;
  }
  if(!PyList_Check(kv_block_sizes_list)) {
    PyErr_SetString(PyExc_TypeError, "kv_group_block_sizes must be a list.");
    return NULL;
  }
  Py_ssize_t num_kv_groups = PyList_Size(kv_block_sizes_list);
  for(Py_ssize_t i = 0; i < num_kv_groups; i++) {
    long bs = PyLong_AsLong(PyList_GetItem(kv_block_sizes_list, i));
    if (bs <= 0) {
      PyErr_Format(PyExc_ValueError, "kv_group_block_sizes[%zd] must be a positive int", i);
      return NULL;
    }
    kv_group_block_sizes.push_back((int)bs);
  }
  if(!PyList_Check(kv_window_sizes_list) || PyList_Size(kv_window_sizes_list) != num_kv_groups) {
    PyErr_SetString(PyExc_TypeError, "kv_group_window_sizes must be a list, one entry per KV group.");
    return NULL;
  }
  for(Py_ssize_t i = 0; i < num_kv_groups; i++) {
    long ws = PyLong_AsLong(PyList_GetItem(kv_window_sizes_list, i));
    if (ws < 0) {
      PyErr_Format(PyExc_ValueError, "kv_group_window_sizes[%zd] must be >= 0 (0 = full attention)", i);
      return NULL;
    }
    kv_group_window_sizes.push_back((int)ws);
  }
  if(!PyList_Check(tensor_names_list)) {
    PyErr_SetString(PyExc_TypeError, "tensor_names must be a list.");
    return NULL;
  }
  if(!PyList_Check(tensor_ptrs_list)) {
    PyErr_SetString(PyExc_TypeError, "tensor_ptrs must be a list.");
    return NULL;
  }

  Py_ssize_t meta_size = PyList_Size(meta_list);
  for(Py_ssize_t i = 0; i < meta_size; i++) {
    PyObject *item = PyList_GetItem(meta_list, i);
    void* tensor = PyLong_AsVoidPtr(item);
    if(!tensor) {
      PyErr_Format(PyExc_TypeError, "Failed to convert item %d (meta) to void pointer", i);
      return NULL;
    }
    meta_tensors.push_back(PyLong_AsVoidPtr(item));
  }
  profiler_buffer = PyLong_AsVoidPtr(py_profiler_buffer);

  Py_ssize_t num_tensors = PyList_Size(tensor_names_list);
  for(Py_ssize_t i = 0; i < num_tensors; i++) {
    PyObject *name_item = PyList_GetItem(tensor_names_list, i);
    PyObject *ptr_item = PyList_GetItem(tensor_ptrs_list, i);
    
    const char *name_str = PyUnicode_AsUTF8(name_item);
    if (!name_str) {
      PyErr_Format(PyExc_TypeError, "Failed to convert tensor name %d to string", i);
      return NULL;
    }
    model_tensor_names.push_back(std::string(name_str));
    
    void *ptr = PyLong_AsVoidPtr(ptr_item);
    model_tensor_ptrs.push_back(ptr);
  }

  if (PyUnicode_Check(py_json_path)) {
    const char *json_path = PyUnicode_AsUTF8(py_json_path);
    if (json_path && strlen(json_path) > 0) {
      g_task_graph_json_path = std::string(json_path);
    }
  }

  init_persistent_kernel(meta_tensors, profiler_buffer, my_mpi_rank, num_workers, num_local_schedulers, num_remote_schedulers, max_seq_length, total_num_requests, eos_token_id, allocate_nvshmem_teams, model_tensor_names, model_tensor_ptrs, kv_group_block_sizes, kv_group_window_sizes);

#ifdef MPK_CAPTURE_LOGITS
  auto *trace = static_cast<uint16_t *>(global_model_tensors.at("__v41_diagnostic_logits"));
  auto *step = static_cast<int const *>(meta_tensors[0]);
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_diagnostic_logits, &trace, sizeof(trace)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_diagnostic_step, &step, sizeof(step)));
#endif

  Py_RETURN_NONE;
}

static PyObject *init_request_func(PyObject *self, PyObject *args) {
  Py_BEGIN_ALLOW_THREADS
  init_request_resources();
  Py_END_ALLOW_THREADS
  Py_RETURN_NONE;
}

static PyObject *launch_func(PyObject *self, PyObject *args) {
  PyObject *py_stream;
  cudaStream_t stream;
  if (!PyArg_ParseTuple(args, "O", &py_stream)) {
    PyErr_SetString(PyExc_TypeError, "Invalid parameters");
    return NULL;
  }
  stream = (cudaStream_t)PyLong_AsVoidPtr(py_stream);
  launch_persistent_kernel(stream);

  Py_RETURN_NONE;
}

static PyObject *wait_func(PyObject *self, PyObject *args) {
  cudaError_t err;
  Py_BEGIN_ALLOW_THREADS
  err = wait_persistent_kernel();
  Py_END_ALLOW_THREADS
  if (err != cudaSuccess) {
    PyErr_Format(PyExc_RuntimeError,
                 "persistent kernel failed: %s",
                 cudaGetErrorString(err));
    return NULL;
  }
  Py_RETURN_NONE;
}

static PyObject *finalize_func(PyObject *self, PyObject *args) {
  finalize_persistent_kernel();

  Py_RETURN_NONE;
}

static PyObject *load_i32_acquire(PyObject *self, PyObject *args) {
  PyObject *py_ptr;
  Py_ssize_t index;
  if (!PyArg_ParseTuple(args, "On", &py_ptr, &index)) {
    return NULL;
  }
  auto *ptr = static_cast<int32_t *>(PyLong_AsVoidPtr(py_ptr));
  if (PyErr_Occurred()) {
    return NULL;
  }
  int32_t value = __atomic_load_n(ptr + index, __ATOMIC_ACQUIRE);
  return PyLong_FromLong(value);
}

static PyObject *store_i32_release(PyObject *self, PyObject *args) {
  PyObject *py_ptr;
  Py_ssize_t index;
  int value;
  if (!PyArg_ParseTuple(args, "Oni", &py_ptr, &index, &value)) {
    return NULL;
  }
  auto *ptr = static_cast<int32_t *>(PyLong_AsVoidPtr(py_ptr));
  if (PyErr_Occurred()) {
    return NULL;
  }
  __atomic_store_n(ptr + index, static_cast<int32_t>(value), __ATOMIC_RELEASE);
  Py_RETURN_NONE;
}

// SuperInfer: the event counters, copied on `stream` (a side stream: a copy engine read while the kernel runs) into
// `host` (num_events x 8 bytes); returns num_events. The hang watchdog's view (wire._Watchdog).
static PyObject *event_counters_func(PyObject *self, PyObject *args) {
  PyObject *py_stream, *py_host;
  if (!PyArg_ParseTuple(args, "OO", &py_stream, &py_host)) {
    return NULL;
  }
  cudaStream_t stream = (cudaStream_t)PyLong_AsVoidPtr(py_stream);
  void *host = PyLong_AsVoidPtr(py_host);
  if (PyErr_Occurred()) {
    return NULL;
  }
  int n = global_runtime_config.num_events;
  cudaError_t err;
  Py_BEGIN_ALLOW_THREADS
  err = cudaMemcpyAsync(host, global_runtime_config.all_event_counters, sizeof(EventCounter) * n,
                        cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(stream);
  }
  Py_END_ALLOW_THREADS
  if (err != cudaSuccess) {
    PyErr_Format(PyExc_RuntimeError, "event counters: %s", cudaGetErrorString(err));
    return NULL;
  }
  return PyLong_FromLong(n);
}

// SuperInfer: the profiler buffer the next launch records into (a profiling build, -DMPK_ENABLE_PROFILING); 0 turns
// recording off for it. The launch passes global_runtime_config by value, so it takes effect at the next launch.
static PyObject *profile_func(PyObject *self, PyObject *args) {
  PyObject *py_buffer;
  if (!PyArg_ParseTuple(args, "O", &py_buffer)) {
    return NULL;
  }
  void *buffer = PyLong_AsVoidPtr(py_buffer);
  if (PyErr_Occurred()) {
    return NULL;
  }
  global_runtime_config.profiler_buffer = buffer;
  Py_RETURN_NONE;
}

static PyMethodDef ModuleMethods[] = {
  {"init_func", init_func, METH_VARARGS, "initialize persistent kernel"},
  {"init_request_func", init_request_func, METH_VARARGS, "initialize request resources"},
  {"launch_func", launch_func, METH_VARARGS, "launch persistent kernel"},
  {"wait_func", wait_func, METH_NOARGS, "wait for persistent kernel"},
  {"finalize_func", finalize_func, METH_VARARGS, "finalize persistent kernel"},
  {"load_i32_acquire", load_i32_acquire, METH_VARARGS, "acquire-load int32"},
  {"store_i32_release", store_i32_release, METH_VARARGS, "release-store int32"},
  {"event_counters_func", event_counters_func, METH_VARARGS, "copy the event counters on a side stream"},
  {"profile_func", profile_func, METH_VARARGS, "set the profiler buffer of the next launch (0: off)"},
  {NULL, NULL, 0, NULL} // sentinel
};

static struct PyModuleDef ModuleDef = {
  PyModuleDef_HEAD_INIT,
  "__mirage_launcher",
  NULL, //documentation
  -1, //size
  ModuleMethods,
  NULL, // m_slots
  NULL, // m_traverse
  NULL, // m_clear
  NULL  // m_free
};

PyMODINIT_FUNC PyInit___mirage_launcher(void) {
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {
    return NULL;
  }
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}
"""

valid_persistent_kernel_modes = {"offline", "online", "online_notoken", "onepass", "online_multi_turn", "online_pinned"}

def _detect_cxx_standard():
    """Use c++20 if the host compiler supports it, otherwise fall back to c++17."""
    try:
        result = subprocess.run(
            ["g++", "-std=c++20", "-x", "c++", "-E", "-"],
            input="", capture_output=True, text=True,
        )
        if result.returncode == 0:
            return "-std=c++20"
    except FileNotFoundError:
        pass
    return "-std=c++17"

def _spec_decode_enabled(mpk) -> bool:
    cfg = getattr(mpk, "spec_decode_config", None)
    return cfg is not None and getattr(cfg, "method", None) == "eagle3"


def get_compile_command(
    mpk,
    target_cc,
    cc,
    file_name,
    py_include_dir,
    mirage_home_path,
    mirage_inc_path,
    mirage_deps_path,
    nvshmem_inc_path,
    nvshmem_lib_path,
    mpi_inc_path,
    mpi_lib_path,
    py_so_path,
    profiling,
    use_nvshmem,
    num_workers=None,
    num_local_schedulers=None,
    num_remote_schedulers=None,
    use_cutlass_kernel=True,
    test_mode=False,
):
    max_worker_per_scheduler = 128
    if num_workers != None and num_local_schedulers != None and num_remote_schedulers != None:
        min_schedulers = 0
        if num_remote_schedulers == 0:
            min_schedulers = num_local_schedulers
        else:
            min_schedulers = min(num_local_schedulers, num_remote_schedulers)
        # advance by 1 for the scheduler who are handling the not divisiable num_worker.
        max_worker_per_scheduler = (num_workers // min_schedulers) + 1

    common_cmd = [
        cc,
        # "--default-stream per-thread" is used to create new stream for 
        # each host thread as default stream instead of using the same 
        # legacy stream for all host threads
        # This is important in multi-threaded environment.
        # "--default-stream",
        # "per-thread",
        file_name,
        "-O3",
        # Use following flags when debugging
        # "-O0",
        # "-g",
        # "-G",
        "-lineinfo",
        f"-I{py_include_dir}",
        f"-I{mirage_inc_path}",
        f"-I{mirage_home_path}",
        f"-I{os.path.join(mirage_inc_path, 'mirage/persistent_kernel')}",
        f"-I{os.path.join(mirage_deps_path, 'cutlass/include')}",
        f"-I{os.path.join(mirage_deps_path, 'cutlass/tools/util/include')}",
        f"-I{os.path.join(mirage_deps_path, 'json/include')}",
        f"-DMAX_WORKER_PER_SCHEDULER={max_worker_per_scheduler}",
        f"-DMIRAGE_USE_CUTLASS_KERNEL={'1' if use_cutlass_kernel else '0'}",
    ]
    flags = [
        "-shared",
        _detect_cxx_standard(),
        "-rdc=false" if not use_nvshmem else "-rdc=true",
        "-use_fast_math",
        "-lcuda",
        "-lcudart",
        "-lstdc++fs",
        "-Xcompiler=-fPIC",
        "--expt-relaxed-constexpr",
        "-o",
        py_so_path,
    ]
    flags = flags + [f"-DMPK_TARGET_CC={target_cc}", "-DMIRAGE_BACKEND_USE_CUDA"]
    if test_mode:
        flags = flags + ["-DMPK_TEST_MODE"]
    if mpk.mode == "offline":
        flags = flags + ["-DMODE_OFFLINE"]
    elif mpk.mode == "online":
        flags = flags + ["-DMODE_ONLINE"]
    elif mpk.mode == "online_notoken":
        flags = flags + ["-DMODE_ONLINE_NOTOKEN"]
    elif mpk.mode == "onepass":
        flags = flags + ["-DMODE_ONEPASS"]
    elif mpk.mode == "online_multi_turn":
        flags = flags + ["-DMODE_MULTI_TURN"]
    elif mpk.mode == "online_pinned":
        flags = flags + ["-DMODE_ONLINE_PINNED",
                         f"-DMPK_PINNED_RING_CAPACITY={mpk.pinned_ring_capacity}"]
    else:
        raise ValueError(f"Invalid persistent kernel mode: {mpk.mode}")

    flags = flags + [f"-DMPK_MAX_NUM_BATCHED_REQUESTS={mpk.max_num_batched_requests}"]

    flags = flags + [f"-DMPK_MAX_NUM_BATCHED_TOKENS={mpk.max_num_batched_tokens}"]
    flags = flags + [f"-DMPK_MAX_TOKENS_PER_REQUEST={mpk.max_tokens_per_request}"]
    flags = flags + [f"-DMPK_MAX_NUM_PAGES={mpk.max_num_pages}"]
    flags = flags + [f"-DMPK_NUM_KV_GROUPS={len(mpk.kv_groups)}"]
    if "kv_event_log" in mpk.meta_tensors:
        flags = flags + [
            f"-DMPK_KV_EVENT_LOG={mpk.meta_tensors['kv_event_log'].numel()}"]
    flags = flags + [f"-DMPK_MAX_SEQ_LENGTH={mpk.max_seq_length}"]

    if _spec_decode_enabled(mpk):
        flags = flags + ["-DMPK_SPEC_DECODE"]
        if getattr(mpk, "draft_rows", None) is not None:
            flags = flags + ["-DMPK_DRAFT_LOCAL_ROWS"]
        if getattr(mpk, "prefill_skip_tasks", None):  # SuperInfer: the table compile() appended (prefill_skip_code)
            flags = flags + ["-DMPK_PREFILL_SKIP"]
        verify = mpk.spec_decode_config.spec_length + 1
        if verify < mpk.max_num_batched_tokens:  # SuperInfer (MPK_PREFILL_ROWS): prefill wider than a verify pass
            flags = flags + [f"-DMPK_SPEC_DECODE_ROWS={verify}"]

    if use_nvshmem:
        nvshmem_cmd = [
            f"-I{nvshmem_inc_path}",
            f"-I{mpi_inc_path}",
            f"-L{nvshmem_lib_path}",
            f"-L{mpi_lib_path}",
        ]
        # SuperInfer: NVSHMEM_BUILD_P2P_ONLY folds NVSHMEM's device-side path
        # predicates to the P2P (NVLink load/store) path and stubs the
        # transport calls, so worker_kernel calls no NVSHMEM extern (the
        # barrier's nvshmemi_transfer_amo_nonfetch); any extern call makes
        # ptxas serialize every wgmma (C7509). The wheel's library is built
        # without it; the device state is the same struct either way, and
        # init_kernel refuses a job that is not P2P with atomics.
        nvshmem_flags = ["-DUSE_NVSHMEM", "-DNVSHMEM_BUILD_P2P_ONLY",
                         "-ccbin=mpic++", "-lnvshmem_host", "-lnvshmem_device", "-lmpi",
                         "-Xlinker", "--disable-new-dtags",
                         "-Xlinker", f"-rpath", "-Xlinker", nvshmem_lib_path,
                         "-Xlinker", f"-rpath", "-Xlinker", mpi_lib_path]
        common_cmd = common_cmd + nvshmem_cmd
        flags = flags + nvshmem_flags
        # SuperInfer: a debug build names PE, task_offset and rc before the
        # allreduce trap (tasks/hopper/allreduce.cuh); off by default, as the
        # printf serializes wgmma (ptxas C7509).
        if os.environ.get("MPK_TRAP_PRINTF") == "1":
            flags = flags + ["-DMPK_TRAP_PRINTF"]
        # SuperInfer (patch 0056, wire.ar_ll): the oneshot exchange as the LL protocol; wire sizes the buffers for it
        if getattr(mpk, "ar_ll", False):
            flags = flags + ["-DMPK_AR_LL"]

    if target_cc == 90:
        specific_cmd = [
            "-gencode=arch=compute_90a,code=sm_90a",
            "-DMPK_ENABLE_TMA",
            "-DMIRAGE_GRACE_HOPPER",
            "-DNDEBUG",
        ] + (["-DMIRAGE_ENABLE_PROFILER"] if profiling else [])
    elif target_cc in (100, 103):
        # B200 (10.0) and B300 (10.3): same task code, arch-specific build
        specific_cmd = [
            f"-gencode=arch=compute_{target_cc}a,code=sm_{target_cc}a",
            "-DMPK_ENABLE_TMA",
            "-DMIRAGE_GRACE_BLACKWELL",
        ]
    else:
        specific_cmd = [
            "-arch=native",
        ]
    
    if profiling:
        # SuperInfer: the profiler writes at most the buffer's entries (profiler.h); a full buffer stops recording.
        flags = flags + ["-DMPK_ENABLE_PROFILING", f"-DMPK_PROFILE_ENTRIES={mpk.profiler_tensor.numel()}"]

    return common_cmd + specific_cmd + flags


def _page_stride_rows(*caches):
    """Rows between consecutive pages of a cache shaped
    [num_pages, entries_per_page, *entry_shape].

    A cache carved out of the shared KV pool is strided by the whole page,
    which is wider than its own entries whenever the page carries padding or
    multiple components (K and V)."""
    rows = []
    for c in caches:
        if c is None:
            continue
        row_elems = 1
        for d in range(2, c.num_dims):
            row_elems *= c.dim(d)
        stride = c.stride[0]
        assert stride % row_elems == 0, (
            f"paged cache page stride {stride} is not a multiple of its "
            f"{row_elems}-element row")
        rows.append(stride // row_elems)
    assert len(set(rows)) == 1, (
        f"paged caches in one task disagree on page stride: {rows}")
    return rows[0]


def _f32_bits(x: float) -> int:
    """x as float32, its bits as an int task param; the emitter writes __int_as_float(bits), exact where a decimal
    literal is not (1e-20 printed with $f is 0)."""
    import struct

    return struct.unpack("i", struct.pack("f", x))[0]


class PersistentKernel:
    def __init__(
        self,
        mode: str,
        world_size: int,
        mpi_rank: int,
        num_workers: int,
        num_local_schedulers: int,
        num_remote_schedulers: int,
        max_seq_length: int,
        max_num_batched_requests: int,
        max_num_batched_tokens: int,
        max_num_pages: int,
        meta_tensors: dict,
        profiler_tensor: torch.Tensor,
        trace_name: str,
        spec_decode_config: SpecDecodeConfig,
        use_cutlass_kernel: bool,
        eos_token_id: int64 = -1,
        pinned_ring_capacity: int = 0,
        test_mode: bool = False,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        sampling_seed: int = 42,
        sampling_topk_max: int = 32,
        kv_groups: list = None,
        page_size: int = None,
        max_tokens_per_request: Optional[int] = None,
        target_cc: Optional[int] = None,
    ):
        self.__finalized__ = False
        self._is_compiled = False
        self._planning_only = False
        self.test_mode = test_mode
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.sampling_seed = sampling_seed
        self.sampling_topk_max = sampling_topk_max
        if do_sample and temperature <= 0.0:
            raise ValueError(
                "do_sample=True requires temperature > 0 "
                "(temperature <= 0 is greedy decoding)")
        if top_k > sampling_topk_max:
            raise ValueError(
                f"top_k={top_k} exceeds sampling_topk_max={sampling_topk_max}")
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")

        if mode not in valid_persistent_kernel_modes:
            raise ValueError(f"Invalid persistent kernel mode: {mode}")
        self.mode = mode
        self.pinned_ring_capacity = pinned_ring_capacity
        self.world_size = world_size
        self.mpi_rank = mpi_rank
        self.num_workers = num_workers
        self.num_local_schedulers = num_local_schedulers
        self.num_remote_schedulers = num_remote_schedulers
        self.max_seq_length = max_seq_length
        self.max_num_batched_requests = max_num_batched_requests
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_pages = max_num_pages
        # kv_groups is the source of truth for block sizes; page_size is the
        # single-group shorthand and must agree when both are given.
        if kv_groups is None:
            assert page_size is not None, (
                "PersistentKernel needs kv_groups (or page_size as the "
                "single-group shorthand)")
            kv_groups = [KVGroupSpec(block_size=page_size)]
        elif page_size is not None:
            assert page_size == kv_groups[0].block_size, (
                f"page_size {page_size} disagrees with "
                f"kv_groups[0].block_size {kv_groups[0].block_size}")
        self.kv_groups = kv_groups
        self.page_size = kv_groups[0].block_size
        # Default to the batch bound unless the caller sets a tighter request bound.
        if max_tokens_per_request is None:
            max_tokens_per_request = max_num_batched_tokens
        assert 1 <= max_tokens_per_request <= max_num_batched_tokens, (
            f"max_tokens_per_request={max_tokens_per_request} must be in "
            f"[1, max_num_batched_tokens={max_num_batched_tokens}]")
        self.max_tokens_per_request = max_tokens_per_request
        self.eos_token_id = eos_token_id
        self.kn_graph = KNGraph(CyKNGraph(disable_fingerprint=True))
        # Prevent GC of PyTorch tensors whose GPU pointers are baked into the
        # generated persistent-kernel code (attach_input stores raw pointers).
        self._torch_tensor_refs = []
        self.meta_tensors = meta_tensors
        # Backward compat: remap old-style paged_kv_* keys to per-group _0 keys
        for _old, _new in [
            ("paged_kv_indptr_buffer",       "paged_kv_indptr_buffer_0"),
            ("paged_kv_indices_buffer",      "paged_kv_indices_buffer_0"),
            ("paged_kv_last_page_len_buffer","paged_kv_last_page_len_buffer_0"),
            ("paged_kv_indices_snapshot",    "paged_kv_indices_snapshot_0"),
        ]:
            if _old in self.meta_tensors and _new not in self.meta_tensors:
                self.meta_tensors[_new] = self.meta_tensors[_old]
        # Per-group snapshot buffers for in-place compaction sized by page-table span.
        for _g in range(len(self.kv_groups)):
            _snap_key = f"paged_kv_indices_snapshot_{_g}"
            if _snap_key not in self.meta_tensors and self.mode != "online_pinned":
                self.meta_tensors[_snap_key] = torch.empty(
                    self._kv_indices_span(_g), dtype=torch.int32, device="cuda")
        self.profiler_tensor = profiler_tensor
        self.trace_name = trace_name
        self.use_nvshmem = world_size > 1
        self.spec_decode_config = spec_decode_config
        self.use_cutlass_kernel = use_cutlass_kernel
        # Dictionary to track attached model tensors for kernel reuse
        self._model_tensors = {}
        self._tensor_names = {}   # DTensor guid -> name (frontend bookkeeping)
        self._spec_decode_handlers = {
            "promptlookup": self.prompt_lookup_spec_handler,
        }
        self._spec_verify_handlers = {
            "promptlookup": self.prompt_lookup_verify_handler,
        }
        self.allocate_nvshmem_teams = 0
        # determine total number of requests for offline serving
        # An explicit target permits native task-graph emission on the CPU.
        self.target_cc = target_cc if target_cc is not None else (
            torch.cuda.get_device_properties(0).major * 10 + torch.cuda.get_device_properties(0).minor)

        if test_mode:
            # Auto-allocate any meta tensors the test author didn't provide so
            # the kernel sees valid GPU pointers. Shapes are derived from the
            # kernel-level params already on `self`. Defaults model "single
            # prefill of max_num_batched_tokens tokens, content all zero" — the
            # test author overrides any subset by setting them in
            # `params["meta_tensors"]` before constructing PersistentKernel.
            self._apply_test_mode_meta_defaults()

        self.total_num_requests = self.meta_tensors["tokens"].shape[0]

        # Checks
        assert self.max_seq_length == self.meta_tensors["tokens"].shape[1]
        qo_indptr_buffer = self.meta_tensors["qo_indptr_buffer"]
        # Asserts "==" below is not guaranteed by vllm, because the shape is changed depending on real situation. But the mem space won't change.
        assert qo_indptr_buffer.shape[0] <= self.max_num_batched_requests+1, f"qo_indptr_buffer.shape: {qo_indptr_buffer.shape}, max_num_batched_requests: {self.max_num_batched_requests}"
        paged_kv_indptr_buffer = self.meta_tensors["paged_kv_indptr_buffer_0"]
        assert paged_kv_indptr_buffer.shape[0] <= self.max_num_batched_requests+1, f"paged_kv_indptr_buffer_0.shape: {paged_kv_indptr_buffer.shape}, max_num_batched_requests: {self.max_num_batched_requests}"
        paged_kv_indices_buffer = self.meta_tensors["paged_kv_indices_buffer_0"]
        self._check_kv_capacity()
        paged_kv_last_page_len_buffer = self.meta_tensors["paged_kv_last_page_len_buffer_0"]
        assert paged_kv_last_page_len_buffer.shape[0] <= self.max_num_batched_requests, f"paged_kv_last_page_len_buffer_0.shape: {paged_kv_last_page_len_buffer.shape}, max_num_batched_requests: {self.max_num_batched_requests}"

        # check type of meta_tensors
        assert self.meta_tensors["tokens"].dtype == torch.int64, f"tokens.dtype: {self.meta_tensors['tokens'].dtype}"
        assert self.meta_tensors["input_tokens"].dtype == torch.int64, f"input_tokens.dtype: {self.meta_tensors['input_tokens'].dtype}"
        assert self.meta_tensors["output_tokens"].dtype == torch.int64, f"output_tokens.dtype: {self.meta_tensors['output_tokens'].dtype}"
        assert self.meta_tensors["num_new_tokens"].dtype == torch.int32, f"num_new_tokens.dtype: {self.meta_tensors['num_new_tokens'].dtype}"
        assert self.meta_tensors["prompt_lengths"].dtype == torch.int32, f"prompt_lengths.dtype: {self.meta_tensors['prompt_lengths'].dtype}"
        assert qo_indptr_buffer.dtype == torch.int32, f"qo_indptr_buffer.dtype: {qo_indptr_buffer.dtype}"
        assert paged_kv_indptr_buffer.dtype == torch.int32, f"paged_kv_indptr_buffer_0.dtype: {paged_kv_indptr_buffer.dtype}"
        assert paged_kv_indices_buffer.dtype == torch.int32, f"paged_kv_indices_buffer_0.dtype: {paged_kv_indices_buffer.dtype}"
        assert paged_kv_last_page_len_buffer.dtype == torch.int32, f"paged_kv_last_page_len_buffer_0.dtype: {paged_kv_last_page_len_buffer.dtype}"

    def _kv_indices_span(self, group_id: int) -> int:
        """Entries a group's page-table index buffer must hold: one slot per
        page of every batched request's whole sequence."""
        block_size = self.kv_groups[group_id].block_size
        pages_per_seq = (self.max_seq_length + block_size - 1) // block_size
        return max(self.max_num_pages,
                   self.max_num_batched_requests * pages_per_seq)

    def _check_kv_capacity(self):
        """Fail at graph-build time if the page pool cannot hold the batch
        at worst-case demand."""
        from .kv_planner import pages_per_request

        # Only the offline scheduler returns pages fallen out of a window.
        recycles = self.mode == "offline" and not _spec_decode_enabled(self)
        per_group = [
            pages_per_request(g.block_size,
                              g.window_size if recycles else 0,
                              self.max_seq_length,
                              self.max_num_batched_tokens)
            for g in self.kv_groups
        ]
        # online_pinned stages the page table in STATIC shared memory, which
        # caps the pool.
        if self.mode == "online_pinned":
            smem = len(self.kv_groups) * self.max_num_pages * 4
            assert smem <= 40 * 1024, (
                f"online_pinned: {len(self.kv_groups)} group(s) x "
                f"{self.max_num_pages} pages needs {smem / 1024:.1f} KiB of "
                f"static shared memory, over the ~40 KiB budget. Lower the KV "
                f"budget or raise the page size (fewer, larger pages).")

        demand = self.max_num_batched_requests * sum(per_group)
        assert demand <= self.max_num_pages, (
            f"KV page pool too small: {self.max_num_batched_requests} "
            f"request(s) need {demand} pages at once (per group: {per_group}) "
            f"but max_num_pages is {self.max_num_pages}. Raise max_num_pages, "
            f"raise the block size, or lower max_seq_length.")
        for _g in range(len(self.kv_groups)):
            need = self._kv_indices_span(_g)
            for _key in (f"paged_kv_indices_buffer_{_g}",
                         f"paged_kv_indices_snapshot_{_g}"):
                buf = self.meta_tensors.get(_key)
                if buf is None:
                    continue
                assert buf.shape[0] >= need, (
                    f"{_key} holds {buf.shape[0]} entries but the page table "
                    f"spans {need}; pass max_seq_length to "
                    f"KVCachePlan.build_meta_tensors")

    def _apply_test_mode_meta_defaults(self):
        # Allocate any missing meta tensors with shapes derived from the
        # kernel-level params. Mirrors the production wiring in
        # demo/qwen3/demo.py (qo/paged_kv buffers sized to max_num_*).
        # `total_num_requests` is taken from `tokens.shape[0]` after this
        # function runs, so default `tokens` to a single-request buffer.
        device = "cuda"
        if "tokens" not in self.meta_tensors:
            self.meta_tensors["tokens"] = torch.zeros(
                1, self.max_seq_length, dtype=torch.int64, device=device)
        n_req = self.meta_tensors["tokens"].shape[0]
        if "step" not in self.meta_tensors:
            self.meta_tensors["step"] = torch.zeros(
                n_req, dtype=torch.int32, device=device)
        if "prompt_lengths" not in self.meta_tensors:
            # Default to a single prefill that fills one iter's batched-token
            # budget. Test authors override for decode/multi-request scenarios.
            self.meta_tensors["prompt_lengths"] = torch.full(
                (n_req,), self.max_num_batched_tokens,
                dtype=torch.int32, device=device)
        if "input_tokens" not in self.meta_tensors:
            self.meta_tensors["input_tokens"] = torch.zeros(
                self.max_num_batched_tokens, dtype=torch.int64, device=device)
        if "output_tokens" not in self.meta_tensors:
            self.meta_tensors["output_tokens"] = torch.zeros(
                self.max_num_batched_tokens, dtype=torch.int64, device=device)
        if "num_new_tokens" not in self.meta_tensors:
            self.meta_tensors["num_new_tokens"] = torch.zeros(
                1, dtype=torch.int32, device=device)
        if "qo_indptr_buffer" not in self.meta_tensors:
            self.meta_tensors["qo_indptr_buffer"] = torch.zeros(
                self.max_num_batched_requests + 1,
                dtype=torch.int32, device=device)
        for _g in range(len(self.kv_groups)):
            if f"paged_kv_indptr_buffer_{_g}" not in self.meta_tensors:
                self.meta_tensors[f"paged_kv_indptr_buffer_{_g}"] = torch.zeros(
                    self.max_num_batched_requests + 1,
                    dtype=torch.int32, device=device)
            if f"paged_kv_indices_buffer_{_g}" not in self.meta_tensors:
                self.meta_tensors[f"paged_kv_indices_buffer_{_g}"] = torch.zeros(
                    self.max_num_pages, dtype=torch.int32, device=device)
            if f"paged_kv_last_page_len_buffer_{_g}" not in self.meta_tensors:
                self.meta_tensors[f"paged_kv_last_page_len_buffer_{_g}"] = torch.zeros(
                    self.max_num_batched_requests,
                    dtype=torch.int32, device=device)

    @classmethod
    def get_default_init_parameters(cls):
        return {
            "mode": "offline",
            "world_size": 1,
            "mpi_rank": 0,
            "num_workers": 1,
            "num_local_schedulers": 4,
            "num_remote_schedulers": 0,
            "max_seq_length": 1,
            "max_num_batched_requests": 1,
            "max_num_batched_tokens": 1,
            "max_num_pages": 1,
            "page_size": 1,
            "meta_tensors": dict(),
            "profiler_tensor": None,
            "trace_name": "test_trace",
            "spec_decode_config": None,
            "use_cutlass_kernel": False,
            "eos_token_id": -1,
        }

    def _save_kernel_metadata(self, path: str) -> None:
        """Save kernel config for validation when loading."""
        metadata = {
            "mode": self.mode,
            "max_seq_length": self.max_seq_length,
            "max_num_batched_requests": self.max_num_batched_requests,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_tokens_per_request": self.max_tokens_per_request,
            "max_num_pages": self.max_num_pages,
            "page_size": self.page_size,
            "world_size": self.world_size,
            "rank": self.mpi_rank,
            "cuda_cc": self.target_cc,
            "tensor_names": sorted(self._model_tensors.keys()),
        }
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)
    
    def _validate_kernel_compatibility(self, metadata_path: str) -> None:
        """Validate saved kernel is compatible with current config."""
        with open(metadata_path, "r") as f:
            saved = json.load(f)
        
        errors = []
        checks = [
            ("mode", self.mode),
            ("max_seq_length", self.max_seq_length),
            ("max_num_batched_requests", self.max_num_batched_requests),
            ("max_num_batched_tokens", self.max_num_batched_tokens),
            ("max_tokens_per_request", self.max_tokens_per_request),
            ("max_num_pages", self.max_num_pages),
            ("page_size", self.page_size),
            ("world_size", self.world_size),
            ("rank", self.mpi_rank),
            ("cuda_cc", self.target_cc),
        ]
        for key, current in checks:
            if saved.get(key) != current:
                errors.append(f"{key}: saved={saved.get(key)}, current={current}")
        
        # Check tensor names
        saved_tensors = set(saved.get("tensor_names", []))
        current_tensors = set(self._model_tensors.keys())
        if saved_tensors != current_tensors:
            missing = saved_tensors - current_tensors
            extra = current_tensors - saved_tensors
            if missing:
                errors.append(f"missing tensors: {sorted(missing)}")
            if extra:
                errors.append(f"extra tensors: {sorted(extra)}")
        
        if errors:
            raise ValueError(
                f"Kernel incompatible with current config:\n  " + "\n  ".join(errors)
            )

    def attach_input(self, torch_tensor: torch.Tensor, name: str = None) -> DTensor:
        dims = tuple([d for d in torch_tensor.shape])
        strides = tuple([s for s in torch_tensor.stride()])
        # Check layout: row-major (possibly with padded outer strides — supports
        # slice views like q_nope_pe[:, :, :512] of a (mbt, H, 576) parent for
        # the MPK_DSV3_BMM TMA-stride fuse) or column-major (FP8 scale tensors).
        # Padded row-major: each outer stride covers AT LEAST a contiguous
        # row at the next level (== for contig, > for slice view of a wider
        # parent). Innermost stride must still be 1.
        is_row_major = (
            all(strides[d] >= strides[d + 1] * dims[d + 1]
                for d in range(len(dims) - 1))
            and strides[-1] == 1
        )
        is_col_major = len(dims) == 2 and strides[0] == 1 and strides[1] >= dims[0]
        assert is_row_major or is_col_major, \
            f"Tensor must be row-major or column-major, got dims={dims} strides={strides}"
        dtype = convert_torch_type_to_dtype(torch_tensor.dtype)
        t = self.kn_graph.new_input(dims=dims, strides=strides, dtype=dtype)
        # FIXME: currently assert that name is not None
        assert name is not None
        self._tensor_names[t.guid] = name
        if torch_tensor.is_meta:
            # Shape-only operands become real native allocation descriptors;
            # they cannot be compiled into a runnable kernel without weights.
            self._planning_only = True
            self.kn_graph.attach_cuda_tensor(t, name.replace('.', '_'))
            return t
        self.kn_graph.attach_torch_tensor(t, torch_tensor, name)
        # Track tensor for kernel reuse - tensor pointer can be passed at runtime
        self._model_tensors[name] = torch_tensor
        # Sanitize name for C++ codegen (dots are illegal in identifiers)
        safe_name = name.replace('.', '_')
        self.kn_graph.attach_torch_tensor(t, torch_tensor, safe_name)
        # Keep a reference to the PyTorch tensor so it is not garbage-collected.
        # The generated persistent kernel code stores the raw GPU data pointer;
        # if the tensor is freed, the pointer becomes dangling.
        self._torch_tensor_refs.append(torch_tensor)
        return t

    def new_tensor(
        self,
        dims: tuple,
        strides: tuple = None,
        dtype: dtype = bfloat16,
        name: str = None,
        io_category: str = "cuda_tensor",
    ) -> DTensor:
        # Assert a row-major layout
        # if strides is not None:
        #     for d in range(len(dims) - 1):
        #         assert strides[d] == strides[d + 1] * dims[d + 1]
        t = self.kn_graph.new_input(dims=dims, strides=strides, dtype=dtype)
        # FIXME: currently assert that name is not None
        assert name is not None
        self._tensor_names[t.guid] = name
        safe_name = name.replace('.', '_') if name else name
        if io_category == "cuda_tensor":
            self.kn_graph.attach_cuda_tensor(t, safe_name)
        elif io_category == "nvshmem_tensor":
            self.kn_graph.attach_nvshmem_tensor(t, name)
        else:
            raise RuntimeError(f"Invalid io_category: {io_category}")
        return t

    def fuse_tensors(
        self, inputs: list[DTensor], fused_dim: int, num_groups: int, name: str = None
    ) -> DTensor:
        # Currently only support fusing the 0-th dimension
        assert fused_dim == 0
        t = self.kn_graph.fuse_tensors(inputs, fused_dim, num_groups, name)
        return t

    def shuffle_tensors(
        self, inputs: list[DTensor], shuffled_dim: int, num_groups: int, name: str = None
    ) -> DTensor:
        # Currently only support shuffling the 0-th dimension
        assert shuffled_dim == 0
        t = self.kn_graph.shuffle_tensors(inputs, shuffled_dim, num_groups, name)
        return t

    # ---- Virtual tensor (view) APIs ----------------------------------------
    # These operators return DTensors that share memory with `input`. The
    # returned view has its own GUID plus base_guid + view_offset metadata.
    # The dependency analyzer treats any edge involving a view as a coarse
    # barrier edge (one event per layer instead of GCD-based per-tile
    # events); see docs / annotated_graph.cc for details.

    def view(self, input: DTensor, new_shape: list) -> DTensor:
        """Reshape into a new shape that has the same total element count.
        Returns a single virtual DTensor."""
        return self.kn_graph.view(input, list(new_shape))

    def narrow(self, input: DTensor, dim: int, start: int, length: int) -> DTensor:
        """Take a contiguous-window virtual DTensor of `input` along `dim`."""
        return self.kn_graph.narrow(input, dim, start, length)

    def split(self, input: DTensor, sizes_or_chunks, dim: int) -> list:
        """Split `input` into multiple virtual DTensors along `dim`.

        sizes_or_chunks may be an int (equal-size chunk count) or a list of
        explicit sizes summing to `input.dim[dim]`."""
        return self.kn_graph.split(input, sizes_or_chunks, dim)

    def embed_layer(
        self,
        input: DTensor, # [batch_size, num_spec_tokens]
        weight: DTensor, # [vocab_size, hidden_size]
        output: DTensor, # [batch_size, hidden_size]
        grid_dim: tuple,
        block_dim: tuple,
        input_source: int = 0, # 0: all_tokens, 1: input_token
    ):
        # TODO: Support batch size > 1
        # tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # tb_graph.new_input(input, (-1, -1, -1), -1, True)
        # tb_graph.new_input(weight, (-1, -1, -1), -1, True)
        # tb_graph.new_input(output, (-1, -1, -1), -1, True)
        # self.kn_graph.customized([input, weight, output], tb_graph)
        # self.kn_graph.register_task(tb_graph, "embedding")
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, 1, -1), -1, True)
        tb_graph.new_input(weight, (1, -1, -1), -1, True)
        tb_graph.new_input(output, (1, 0, -1), -1, True)
        self.kn_graph.customized([input, weight, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "embedding" if self.target_cc == 90 else "embedding", [input_source])

    def rmsnorm_layer(
        self,
        input: DTensor,
        weight: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        rows_bounded: bool = False,
        eps: Optional[float] = None,
    ):
        # Currently assume that the input/output are 2D tensors
        # superinfer: rows_bounded (Hopper, grid.x 1): the task's rows are the step's tokens, read from qo_indptr at
        # run time (scripts/mirage-native-patches/0014), so a plan of R rows decoding one token normalizes one row.
        # eps (Hopper): the model's rms_norm_eps, passed as its float bits (patch 0028); None keeps the emitter's 1e-6f
        assert input.num_dims == 2
        assert output.num_dims == 2
        assert not rows_bounded or (self.target_cc >= 90 and grid_dim[0] == 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, -1, -1), 1, True)
        tb_graph.new_input(weight, (-1, -1, -1), 0, True)
        tb_graph.new_input(output, (0, -1, -1), 1, True)
        self.kn_graph.customized([input, weight, output], tb_graph)
        assert eps is None or self.target_cc >= 90, "rmsnorm (pre-Hopper) keeps its own eps"
        if rows_bounded or eps is not None:
            self.kn_graph.register_task(tb_graph, "rmsnorm_hopper",
                                        [int(rows_bounded)] + ([_f32_bits(eps)] if eps is not None else []))
        else:
            self.kn_graph.register_task(tb_graph, "rmsnorm_hopper" if self.target_cc >= 90 else "rmsnorm")

    def rmsnorm_linear_layer(
        self,
        input: DTensor,
        weight_norm: DTensor,
        weight_linear: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that the input/weight_linear/output are 2D tensors
        assert input.num_dims == 2
        assert weight_linear.num_dims == 2
        assert output.num_dims == 2
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight_norm, (-1, -1, -1), 0, True)
        tb_graph.new_input(weight_linear, (0, -1, -1), 1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        self.kn_graph.customized([input, weight_norm, weight_linear, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "rmsnorm_linear")

    def attention_layer(
        self,
        input: DTensor,
        k_cache: DTensor,
        v_cache: DTensor,
        q_norm: DTensor,
        k_norm: DTensor,
        cos_pos_embed: DTensor,
        sin_pos_embed: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, fused_outdim / world_size)
        assert output.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert k_cache.num_dims == 4  # (batch_size, seq_len, kv_heads, head_dim)
        assert v_cache.num_dims == 4  # (batch_size, seq_len, kv_heads, head_dim)
        head_dim = k_cache.dim(3)
        num_kv_heads = k_cache.dim(2)
        num_q_heads = output.dim(1) // head_dim
        rotary_embed = 0
        if cos_pos_embed is not None or sin_pos_embed is not None:
            assert cos_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert sin_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert cos_pos_embed.dim(1) == head_dim
            assert sin_pos_embed.dim(1) == head_dim
            rotary_embed = 1
        qk_norm = 0
        if q_norm is not None or k_norm is not None:
            assert q_norm.num_dims == 1  # (head_dim)
            assert k_norm.num_dims == 1  # (head_dim)
            qk_norm = 1
            assert q_norm.dim(0) == head_dim
            assert k_norm.dim(0) == head_dim

        # params[0]: num_q_heads
        # params[1]: num_kv_heads
        # params[2]: qk_norm
        # params[3]: rotary_embed
        params = [num_q_heads, num_kv_heads, qk_norm, rotary_embed]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, 1, -1), -1, True)
        tb_graph.new_input(k_cache, (0, 2, -1), 1, True)
        tb_graph.new_input(v_cache, (0, 2, -1), 1, True)
        tb_graph.new_input(q_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(k_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(cos_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(sin_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized(
            [
                input,
                k_cache,
                v_cache,
                q_norm,
                k_norm,
                cos_pos_embed,
                sin_pos_embed,
                output,
            ],
            tb_graph,
        )
        self.kn_graph.register_task(tb_graph, "attention", params)

    def dflash_attention_layer(
        self,
        q: DTensor,        # [B, q_size]            (q_norm + RoPE applied)
        ctx_k: DTensor,    # [ctx_len, kv_size]     (k_norm + RoPE; context cache)
        ctx_v: DTensor,    # [ctx_len, kv_size]     (raw v; context cache)
        blk_k: DTensor,    # [B, kv_size]           (k_norm + RoPE; this block)
        blk_v: DTensor,    # [B, kv_size]           (raw v; this block)
        output: DTensor,   # [B, q_size]
        grid_dim: tuple,   # (num_requests, 1, 1)
        block_dim: tuple,
        sliding_window: int = 0,
        head_dim: int = 128,
    ):
        # DFlash non-causal block attention (split ctx/block KV).
        # grid_dim[0] > 1 splits the layer across kv heads: each task gets a
        # column slice (dim 1) of every tensor via imap (1, -1, -1).
        for t in (q, ctx_k, ctx_v, blk_k, blk_v, output):
            assert t.num_dims == 2
        G = grid_dim[0]
        if G > 1:
            for t in (q, ctx_k, ctx_v, blk_k, blk_v, output):
                assert t.dim(1) % (G * head_dim) == 0, (
                    "dflash_attention grid split requires dim1 divisible by "
                    f"grid_dim[0]*head_dim ({t.dim(1)} % {G * head_dim})"
                )
        imap = (1, -1, -1) if G > 1 else (-1, -1, -1)
        params = [sliding_window, head_dim]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(q, imap, -1, True)
        tb_graph.new_input(ctx_k, imap, -1, True)
        tb_graph.new_input(ctx_v, imap, -1, True)
        tb_graph.new_input(blk_k, imap, -1, True)
        tb_graph.new_input(blk_v, imap, -1, True)
        tb_graph.new_input(output, imap, -1, True)
        self.kn_graph.customized([q, ctx_k, ctx_v, blk_k, blk_v, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "dflash_attention", params)

    def dflash_norm_rope_layer(
        self,
        x: DTensor,        # [N, num_heads*head_dim]
        weight: DTensor,   # [head_dim]  (q_norm or k_norm)
        cos: DTensor,      # [N, head_dim]
        sin: DTensor,      # [N, head_dim]
        output: DTensor,   # [N, num_heads*head_dim]
        grid_dim: tuple,
        block_dim: tuple,
        head_dim: int = 128,
    ):
        # DFlash per-head RMSNorm (eps 1e-5) + NeoX RoPE.
        assert x.num_dims == 2 and output.num_dims == 2
        params = [head_dim]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(x, (-1, -1, -1), -1, True)
        tb_graph.new_input(weight, (-1, -1, -1), -1, True)
        tb_graph.new_input(cos, (-1, -1, -1), -1, True)
        tb_graph.new_input(sin, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([x, weight, cos, sin, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "dflash_norm_rope", params)

    def dflash_kv_store_layer(
        self,
        kv_in: DTensor,         # [num_tokens, num_kv_heads*head_dim] bf16
        slot_mapping: DTensor,  # [num_tokens] int32 (absolute slot per token)
        cache: DTensor,         # [num_pages, page_size, num_kv_heads, head_dim]
        grid_dim: tuple,
        block_dim: tuple,
        head_dim: int = 128,
    ):
        # DFlash standalone paged KV-cache store (L4 materialize write/overwrite).
        assert kv_in.num_dims == 2
        assert cache.num_dims == 4
        params = [head_dim]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(kv_in, (-1, -1, -1), -1, True)
        tb_graph.new_input(slot_mapping, (-1, -1, -1), -1, True)
        tb_graph.new_input(cache, (-1, -1, -1), -1, True)
        self.kn_graph.customized([kv_in, slot_mapping, cache], tb_graph)
        self.kn_graph.register_task(tb_graph, "dflash_kv_store", params)

    def inkling_attention_layer(
        self,
        q: DTensor,       # [1, num_q_heads*head_dim] (per-head q_norm applied)
        ctx_k: DTensor,   # [max_ctx, num_kv_heads*head_dim] (k cache)
        ctx_v: DTensor,   # [max_ctx, num_kv_heads*head_dim] (v cache)
        blk_k: DTensor,   # [1, num_kv_heads*head_dim] (this step's k)
        blk_v: DTensor,   # [1, num_kv_heads*head_dim]
        bias: DTensor,    # [num_q_heads, extent] bf16 (r @ proj, per step)
        step: DTensor,    # [1] int32 = ctx_len (= position of new token)
        output: DTensor,  # [1, num_q_heads*head_dim]
        grid_dim: tuple,
        block_dim: tuple,
        sliding_window: int = 0,       # 0 = global layer
        extent: int = 1024,            # rel_extent
        head_dim: int = 128,
        log_scaling_alpha: float = 0.0,  # 0 = no log scaling (local layers)
        log_scaling_n_floor: int = 128000,
    ):
        # Inkling GQA decode attention with relative-position bias.
        # grid_dim[0] = G partitions kv heads: imap slices dim 1 of
        # q/ctx/blk/out and dim 0 of bias.
        import struct

        for t in (q, ctx_k, ctx_v, blk_k, blk_v, output):
            assert t.num_dims == 2
        assert bias.num_dims == 2 and bias.dim(1) == extent
        G = grid_dim[0]
        if G > 1:
            for t in (q, ctx_k, ctx_v, blk_k, blk_v, output):
                assert t.dim(1) % (G * head_dim) == 0
            assert bias.dim(0) % G == 0
        cmap = (1, -1, -1) if G > 1 else (-1, -1, -1)
        bmap = (0, -1, -1) if G > 1 else (-1, -1, -1)
        alpha_bits = struct.unpack("i", struct.pack("f", log_scaling_alpha))[0]
        params = [sliding_window, extent, head_dim, alpha_bits, log_scaling_n_floor]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(q, cmap, -1, True)
        tb_graph.new_input(ctx_k, cmap, -1, True)
        tb_graph.new_input(ctx_v, cmap, -1, True)
        tb_graph.new_input(blk_k, cmap, -1, True)
        tb_graph.new_input(blk_v, cmap, -1, True)
        tb_graph.new_input(bias, bmap, -1, True)
        tb_graph.new_input(step, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, cmap, -1, True)
        self.kn_graph.customized(
            [q, ctx_k, ctx_v, blk_k, blk_v, bias, step, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "inkling_attention", params)

    def inkling_sconv_layer(
        self,
        x: DTensor,          # [seq_len, hidden] bf16
        weight: DTensor,     # [hidden, K] fp32 (depthwise taps, [:,0] oldest)
        conv_state: DTensor, # [K-1, hidden] fp32, updated in place
        output: DTensor,     # [seq_len, hidden] bf16 (conv + residual)
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Inkling depthwise short convolution + residual (fp32 math).
        # grid_dim[0] = G partitions the channel dim; imap slices dim 1 of
        # x/state/out and dim 0 of weight.
        assert x.num_dims == 2 and output.num_dims == 2
        assert weight.num_dims == 2 and conv_state.num_dims == 2
        G = grid_dim[0]
        assert x.dim(1) % G == 0
        cmap = (1, -1, -1) if G > 1 else (-1, -1, -1)
        wmap = (0, -1, -1) if G > 1 else (-1, -1, -1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(x, cmap, -1, True)
        tb_graph.new_input(weight, wmap, -1, True)
        tb_graph.new_input(conv_state, cmap, -1, True)
        tb_graph.new_input(output, cmap, -1, True)
        self.kn_graph.customized([x, weight, conv_state, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "inkling_sconv")

    def inkling_moe_router_layer(
        self,
        logits: DTensor,       # [rows, stride>=R+S] bf16 (cols R+S.. padded)
        bias: DTensor,         # [num_routed] fp32 e_score_correction_bias
        global_scale: DTensor, # [1] fp32
        output: tuple,         # (weights, routing_indices, active_expert_ids)
        grid_dim: tuple,
        block_dim: tuple,
        route_scale: float = 8.0,
        n_shared: int = 2,
    ):
        # Inkling router: sigmoid+bias top-k over routed experts, weights =
        # softmax(logsigmoid(selected ++ shared logits)) * route_scale *
        # global_scale. Shared experts are emitted as always-selected experts
        # num_routed..num_routed+n_shared-1 (folded into the expert tensor).
        import struct

        weights, routing_indices, active_ids = output
        assert logits.num_dims == 2
        assert bias.num_dims == 1
        assert weights.num_dims == 2      # [rows, topk + n_shared] fp32
        assert routing_indices.num_dims == 2  # [num_total, rows] int32
        assert active_ids.num_dims == 1   # [num_total + 1] int32
        assert grid_dim == (1, 1, 1)
        scale_bits = struct.unpack("i", struct.pack("f", route_scale))[0]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(logits, (-1, -1, -1), -1, True)
        tb_graph.new_input(bias, (-1, -1, -1), -1, True)
        tb_graph.new_input(global_scale, (-1, -1, -1), -1, True)
        tb_graph.new_input(weights, (-1, -1, -1), -1, True)
        tb_graph.new_input(routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(active_ids, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [logits, bias, global_scale, weights, routing_indices, active_ids],
            tb_graph,
        )
        self.kn_graph.register_task(
            tb_graph, "inkling_moe_router", [scale_bits, n_shared]
        )

    def glm_moe_router_layer(
        self,
        logits: DTensor,   # [rows, stride>=R] bf16 (cols R.. padded)
        bias: DTensor,     # [num_routed] fp32 e_score_correction_bias
        output: tuple,     # (weights, routing_indices, active_expert_ids)
        grid_dim: tuple,
        block_dim: tuple,
        routed_scaling_factor: float = 2.5,
        n_shared: int = 1,
    ):
        # GLM-4.x router (n_group=1): topk on sigmoid(logits)+bias, weights =
        # gathered unbiased sigmoid scores normalized by their sum and scaled
        # by routed_scaling_factor. Shared experts are emitted as
        # always-selected experts num_routed..num_routed+n_shared-1 with
        # weight 1.0 (folded into the expert tensor).
        import struct

        weights, routing_indices, active_ids = output
        assert logits.num_dims == 2
        assert bias.num_dims == 1
        assert weights.num_dims == 2          # [rows, topk + n_shared] fp32
        assert routing_indices.num_dims == 2  # [num_total, rows] int32
        assert active_ids.num_dims == 1       # [num_total + 1] int32
        assert grid_dim == (1, 1, 1)
        scale_bits = struct.unpack(
            "i", struct.pack("f", routed_scaling_factor))[0]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(logits, (-1, -1, -1), -1, True)
        tb_graph.new_input(bias, (-1, -1, -1), -1, True)
        tb_graph.new_input(weights, (-1, -1, -1), -1, True)
        tb_graph.new_input(routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(active_ids, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [logits, bias, weights, routing_indices, active_ids], tb_graph
        )
        self.kn_graph.register_task(
            tb_graph, "glm_moe_router", [scale_bits, n_shared]
        )

    def single_batch_extend_attention_layer(
        self,
        input: DTensor, # [6, 6144]
        k_cache: DTensor, 
        v_cache: DTensor,
        q_norm: DTensor,
        k_norm: DTensor,
        cos_pos_embed: DTensor,
        sin_pos_embed: DTensor,
        output: DTensor,
        grid_dim: tuple, # (6, 8, 1)
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, fused_outdim / world_size)
        assert output.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert k_cache.num_dims == 4  # (batch_size, seq_len, kv_heads, head_dim)
        assert v_cache.num_dims == 4  # (batch_size, seq_len, kv_heads, head_dim)
        head_dim = k_cache.dim(3)
        num_kv_heads = k_cache.dim(2)
        num_q_heads = output.dim(1) // head_dim # 32
        rotary_embed = 0
        output_stride = output.dim(1)

        extend_num = input.dim(0) - 1
        if cos_pos_embed is not None or sin_pos_embed is not None:
            assert cos_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert sin_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert cos_pos_embed.dim(1) == head_dim
            assert sin_pos_embed.dim(1) == head_dim
            rotary_embed = 1
        qk_norm = 0
        if q_norm is not None or k_norm is not None:
            assert q_norm.num_dims == 1  # (head_dim)
            assert k_norm.num_dims == 1  # (head_dim)
            qk_norm = 1
            assert q_norm.dim(0) == head_dim
            assert k_norm.dim(0) == head_dim

        # params[0]: num_q_heads
        # params[1]: num_kv_heads
        # params[2]: qk_norm
        # params[3]: rotary_embed
        # params[4]: extend_num
        # params[5]: output_stride
        params = [num_q_heads, num_kv_heads, qk_norm, rotary_embed, extend_num, output_stride]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, 1, -1), -1, True)
        tb_graph.new_input(k_cache, (0, 2, -1), 1, True)
        tb_graph.new_input(v_cache, (0, 2, -1), 1, True)
        tb_graph.new_input(q_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(k_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(cos_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(sin_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized(
            [
                input,
                k_cache,
                v_cache,
                q_norm,
                k_norm,
                cos_pos_embed,
                sin_pos_embed,
                output,
            ],
            tb_graph,
        )
        self.kn_graph.register_task(tb_graph, "single_batch_extend_attention", params)

    def _resolve_kv_block_size(self, group_id, explicit_page_size=None,
                               cache_dt=None, cache_page_dim=1,
                               layer_window=0):
        """kv_groups[group_id].block_size is the single source of truth for a
        paged layer's logical block size. A caller-passed page_size and the
        attached paged cache's page dimension must both agree — mismatches
        used to silently corrupt data; fail at graph-build time instead."""
        assert 0 <= group_id < len(self.kv_groups), (
            f"group_id {group_id} out of range: {len(self.kv_groups)} "
            f"kv_group(s) declared")
        block_size = self.kv_groups[group_id].block_size
        if explicit_page_size is not None:
            assert explicit_page_size == block_size, (
                f"page_size {explicit_page_size} passed to a group-{group_id} "
                f"layer, but kv_groups[{group_id}].block_size = {block_size}")
        if cache_dt is not None:
            got = cache_dt.dim(cache_page_dim)
            assert got == block_size, (
                f"paged cache page dim {got} != kv_groups[{group_id}]"
                f".block_size {block_size}")
        # Recycling a windowed group's pages is only safe while EVERY layer
        # on that page table masks with the same window.
        group_window = self.kv_groups[group_id].window_size
        assert layer_window == group_window, (
            f"a layer with window_size {layer_window} reads KV group "
            f"{group_id}, which declares {group_window}")
        return block_size

    def paged_attention_layer(
        self,
        input: DTensor,
        k_cache: DTensor,
        v_cache: DTensor,
        q_norm: DTensor,
        k_norm: DTensor,
        cos_pos_embed: DTensor,
        sin_pos_embed: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        enable_qk_norm: bool = True,
        q_len_override: int = 0,
        tail_offset: int = 0,
        rotary_dim: int = 0,        # 0 = full head_dim; GLM-4.6 partial RoPE
        qk_norm_eps: float = 1e-6,
        window_size: int = 0,       # 0 = full causal
        sinks: DTensor = None,      # per-head attention sinks
        group_id: int = 0,          # which KV group's page table this reads
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (num_tokens, fused_outdim / world_size)
        assert output.num_dims == 2  # (num_tokens, hidden_size / world_size)
        assert k_cache.num_dims == 4  # (num_pages, page_size, kv_heads, head_dim)
        assert v_cache.num_dims == 4  # (num_pages, page_size, kv_heads, head_dim)
        assert k_cache.dim(0) == self.max_num_pages
        assert v_cache.dim(0) == self.max_num_pages
        block_size = self._resolve_kv_block_size(group_id, cache_dt=k_cache,
                                                 layer_window=window_size)
        assert v_cache.dim(1) == block_size
        head_dim = k_cache.dim(3)
        num_kv_heads = k_cache.dim(2)
        num_q_heads = output.dim(1) // head_dim
        rotary_embed = 0
        effective_rotary_dim = rotary_dim if rotary_dim > 0 else head_dim
        if cos_pos_embed is not None or sin_pos_embed is not None:
            assert cos_pos_embed.num_dims == 2  # (seq_len, rotary_dim)
            assert sin_pos_embed.num_dims == 2  # (seq_len, rotary_dim)
            assert cos_pos_embed.dim(1) == effective_rotary_dim
            assert sin_pos_embed.dim(1) == effective_rotary_dim
            rotary_embed = 1
        assert q_norm is not None and k_norm is not None, (
            "q_norm/k_norm must be valid DTensors; pass a dummy + "
            "enable_qk_norm=False when norm is disabled")
        assert q_norm.num_dims == 1  # (head_dim)
        assert k_norm.num_dims == 1  # (head_dim)
        assert q_norm.dim(0) == head_dim
        assert k_norm.dim(0) == head_dim
        qk_norm = 1 if enable_qk_norm else 0

        # params[0]: num_q_heads
        # params[1]: num_kv_heads
        # params[2]: qk_norm
        # params[3]: rotary_embed
        # params[4]: max_seq_len
        # params[5]: page_size
        # params[6]:  q_len_override (Eagle3 K>1 chain)
        # params[7]:  tail_offset    (Eagle3 K>1 chain)
        # params[8]:  rotary_dim     (0 = head_dim; GLM-4.6 partial RoPE)
        # params[9]:  qk-norm eps float bits (default 1e-6)
        # params[10]: window_size    (0 = full causal)
        # params[11]: has_sink       (1 = an 8th input holds the sinks)
        # params[12]: group_id       (which KV group's page table this reads)
        # params[13]: page_stride_rows (0 = packed pages)
        # A field keeps its index, so the tail is emitted up to the last
        # non-default one and then rounded up to a size the C++ side accepts.
        import struct
        has_sink = 1 if sinks is not None else 0
        if has_sink:
            assert sinks.num_dims == 2  # (num_kv_heads, num_q_heads/num_kv)
            assert sinks.dim(0) == num_kv_heads
            assert sinks.dim(1) == num_q_heads // num_kv_heads
        eps_bits = struct.unpack("i", struct.pack("f", qk_norm_eps))[0]
        default_eps_bits = struct.unpack("i", struct.pack("f", 1e-6))[0]
        # Packed pages are the default; 0 tells the kernel to derive the
        # stride from the page size.
        stride_rows = _page_stride_rows(k_cache, v_cache)
        stride_field = 0 if stride_rows == block_size else stride_rows
        tail = [q_len_override, tail_offset, rotary_dim, eps_bits,
                window_size, has_sink, group_id, stride_field]
        defaults = [0, 0, 0, default_eps_bits, 0, 0, 0, 0]
        n = 0
        for idx, (got, want) in enumerate(zip(tail, defaults)):
            if got != want:
                n = idx + 1
        for allowed in (0, 2, 4, 5, 6, 7, 8):   # total sizes 6,8,10,11,12,13,14
            if allowed >= n:
                n = allowed
                break
        params = [num_q_heads, num_kv_heads, qk_norm, rotary_embed,
                  self.max_seq_length, block_size] + tail[:n]
        if self.target_cc == 100:
            # params[14]: max_tokens_per_request (rows the CTA buffers hold).
            params = [num_q_heads, num_kv_heads, qk_norm, rotary_embed,
                      self.max_seq_length, block_size] + tail
            assert q_len_override <= self.max_tokens_per_request, (
                f"q_len_override={q_len_override} exceeds "
                f"max_tokens_per_request={self.max_tokens_per_request}")
            params.append(self.max_tokens_per_request)

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        assert grid_dim[0] == self.max_num_batched_requests
        assert grid_dim[1] == num_kv_heads
        tb_graph.new_input(input, (-1, 1, -1), -1, True)
        tb_graph.new_input(k_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(v_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(q_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(k_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(cos_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(sin_pos_embed, (-1, -1, -1), -1, True)
        graph_inputs = [input, k_cache, v_cache, q_norm, k_norm,
                        cos_pos_embed, sin_pos_embed]
        if has_sink:
            # grid.y is the KV head, so each task sees its own head's sinks
            tb_graph.new_input(sinks, (-1, 0, -1), -1, True)
            graph_inputs.append(sinks)
        tb_graph.new_input(output, (-1, 1, -1), -1, True)
        self.kn_graph.customized(graph_inputs + [output], tb_graph)
        # SM100 only: the other kernels drop the extra params in a Release
        # build and fall back to plain causal attention with no sink.
        assert (window_size == 0 and not has_sink) or self.target_cc == 100, (
            f"window_size={window_size} / sinks are only implemented for "
            f"sm100, got target_cc={self.target_cc}")
        if self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "paged_attention_hopper", params)
        elif self.target_cc == 100:
            self.kn_graph.register_task(tb_graph, "paged_attention_sm100", params)
        else:
            self.kn_graph.register_task(tb_graph, "paged_attention", params)

    
    def paged_attention_split_kv_layer(
        self,
        input: DTensor,
        k_cache: DTensor,
        v_cache: DTensor,
        q_norm: DTensor,
        k_norm: DTensor,
        cos_pos_embed: DTensor,
        sin_pos_embed: DTensor,
        lse: DTensor,
        output: DTensor,
        attention_params: tuple,
        grid_dim: tuple,
        block_dim: tuple,
        group_id: int = 0,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (num_tokens, fused_outdim / world_size)
        assert k_cache.num_dims == 4  # (num_pages, page_size, kv_heads, head_dim)
        assert v_cache.num_dims == 4  # (num_pages, page_size, kv_heads, head_dim)
        assert k_cache.dim(0) == self.max_num_pages
        assert v_cache.dim(0) == self.max_num_pages
        block_size = self._resolve_kv_block_size(group_id, cache_dt=k_cache)
        assert v_cache.dim(1) == block_size
        assert output.num_dims == 3  # (num_tokens, num_kv_chunks * num_qo_per_kv * head_dim / world_size, num_kv_heads)
        assert lse.num_dims == 3  # (num_tokens, num_kv_chunks * num_qo_per_kv / world_size, num_kv_heads)

        head_dim = k_cache.dim(3)
        num_kv_heads = k_cache.dim(2)
        num_q_heads = attention_params[0]
        num_kv_chunks = attention_params[1]
        
        rotary_embed = 0
        if cos_pos_embed is not None or sin_pos_embed is not None:
            assert cos_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert sin_pos_embed.num_dims == 2  # (seq_len, head_dim)
            assert cos_pos_embed.dim(1) == head_dim
            assert sin_pos_embed.dim(1) == head_dim
            rotary_embed = 1
        qk_norm = 0
        if q_norm is not None or k_norm is not None:
            assert q_norm.num_dims == 1  # (head_dim)
            assert k_norm.num_dims == 1  # (head_dim)
            qk_norm = 1
            assert q_norm.dim(0) == head_dim
            assert k_norm.dim(0) == head_dim

        # params[0]: num_q_heads
        # params[1]: num_kv_heads
        # params[2]: qk_norm
        # params[3]: rotary_embed
        # params[4]: max_seq_len
        # params[5]: page_size
        # params[6]: num_kv_chunks
        params = [num_q_heads, num_kv_heads, qk_norm, rotary_embed, self.max_seq_length, block_size, num_kv_chunks, group_id,
                  _page_stride_rows(k_cache, v_cache)]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        assert grid_dim[0] == self.max_num_batched_requests
        assert grid_dim[1] == num_kv_heads
        tb_graph.new_input(input, (-1, 1, -1), -1, True)
        tb_graph.new_input(k_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(v_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(q_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(k_norm, (-1, -1, -1), -1, True)
        tb_graph.new_input(cos_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(sin_pos_embed, (-1, -1, -1), -1, True)
        tb_graph.new_input(lse, (-1, 2, 1), -1, True)
        tb_graph.new_input(output, (-1, 2, 1), -1, True)
        self.kn_graph.customized(
            [
                input,
                k_cache,
                v_cache,
                q_norm,
                k_norm,
                cos_pos_embed,
                sin_pos_embed,
                lse,
                output,
            ],
            tb_graph,
        )
        if self.target_cc == 100:
            self.kn_graph.register_task(tb_graph, "paged_attention_split_kv_sm100", params)
        elif self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "paged_attention_split_kv_hopper", params)
        else:
            raise ValueError(f"Unsupported target CC: {self.target_cc}")

    def paged_attention_split_kv_merge_layer(
        self,
        lse: DTensor,
        output_tmp: DTensor,
        output: DTensor,
        attention_params: tuple,
        grid_dim: tuple,
        block_dim: tuple,
        group_id: int = 0,
    ):
        assert lse.num_dims == 3  # (num_tokens, num_kv_chunks * num_qo_per_kv / world_size, num_kv_heads)
        assert output_tmp.num_dims == 3  # (num_tokens, num_chunks, hidden_size / world_size)
        assert output.num_dims == 2  # (num_tokens, hidden_size / world_size)

        num_q_heads = attention_params[0]
        head_dim = attention_params[1]
        num_qo_heads_per_kv = num_q_heads / grid_dim[1]
        num_kv_heads = grid_dim[1]
        # params[0]: num_qo_heads_per_kv
        # params[1]: head_dim
        # params[2]: max_seq_len
        # params[3]: page_size
        # params[4]: num_kv_heads
        block_size = self._resolve_kv_block_size(group_id)
        params = [num_qo_heads_per_kv, head_dim, self.max_seq_length, block_size, num_kv_heads, group_id]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(lse, (-1, 2, -1), -1, True)
        tb_graph.new_input(output_tmp, (-1, 2, -1), -1, True)
        tb_graph.new_input(output, (-1, 1, -1), -1, True)
        self.kn_graph.customized(
            [
                lse,
                output_tmp,
                output,
            ],
            tb_graph,
        )
        if self.target_cc == 100 or self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "paged_attention_split_kv_merge_sm100", params)
        else:
            raise ValueError(f"Unsupported target CC: {self.target_cc}")
            
    # MLA (Multi-head Latent Attention) Layers
    def mla_kv_gather_layer(
        self,
        c_latent_new: DTensor,
        k_pe_new: DTensor,
        paged_cache: DTensor,
        contiguous_kv: DTensor,
        mla_params: tuple,
        grid_dim: tuple,
        block_dim: tuple,
        group_id: int = 0,
    ):
        d_k, d_v, page_size = mla_params
        page_size = self._resolve_kv_block_size(
            group_id, explicit_page_size=page_size, cache_dt=paged_cache)
        params = [d_k, d_v, page_size, group_id,
                  _page_stride_rows(paged_cache)]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(c_latent_new, (-1, 1, -1), -1, True)
        tb_graph.new_input(k_pe_new, (-1, 1, -1), -1, True)
        tb_graph.new_input(paged_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(contiguous_kv, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [c_latent_new, k_pe_new, paged_cache, contiguous_kv], tb_graph)
        self.kn_graph.register_task(tb_graph, "mla_kv_gather_sm100", params)

    def mla_kv_gather_split_layer(
        self,
        c_latent_new: DTensor,
        k_pe_new: DTensor,
        paged_cache: DTensor,
        ckv_sep: DTensor,     # [max_seq_len, D_V=512] output
        kpe_sep: DTensor,     # [max_seq_len, D_K-D_V=64] output
        mla_params: tuple,
        grid_dim: tuple,
        block_dim: tuple,
        group_id: int = 0,
    ):
        """Gather paged KV into SEPARATE CKV / KPE contiguous buffers.

        Variant of ``mla_kv_gather_layer`` that writes the gathered sequence
        to two dense tensors instead of a single concatenated [S, D_K] buffer.
        This is the layout ``mla_prefill_sm100`` expects.
        """
        d_k, d_v, page_size = mla_params
        page_size = self._resolve_kv_block_size(
            group_id, explicit_page_size=page_size, cache_dt=paged_cache)
        params = [d_k, d_v, page_size, group_id,
                  _page_stride_rows(paged_cache)]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(c_latent_new, (-1, 1, -1), -1, True)
        tb_graph.new_input(k_pe_new, (-1, 1, -1), -1, True)
        tb_graph.new_input(paged_cache, (-1, 2, -1), 1, True)
        tb_graph.new_input(ckv_sep, (-1, -1, -1), -1, True)
        tb_graph.new_input(kpe_sep, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [c_latent_new, k_pe_new, paged_cache, ckv_sep, kpe_sep], tb_graph)
        self.kn_graph.register_task(tb_graph, "mla_kv_gather_split_sm100", params)

    def mla_decode_layer(
        self,
        q_input: DTensor,         # Q tensor (attached with TMA desc)
        kv_input: DTensor,        # KV cache tensor (attached with TMA desc)
        output_partial: DTensor,  # partial O: [B*Q_LEN*sk, D_V*NUM_HEADS] float32 (or bf16)
        output_lse: DTensor,      # partial LSE: [B*Q_LEN*sk, NUM_HEADS] float32
        mla_params: tuple,        # (num_heads, d_k, d_v, num_splits, kv_len) or (..., q_len)
        grid_dim: tuple,
        block_dim: tuple,
        q_len: int = 1,
        group_id: int = 0,
    ):
        # Allow q_len passed via mla_params 6-tuple as well as separate arg.
        if len(mla_params) == 6:
            num_heads, d_k, d_v, num_splits, kv_len, q_len = mla_params
        else:
            num_heads, d_k, d_v, num_splits, kv_len = mla_params
        params = [num_heads, d_k, d_v, num_splits, kv_len, q_len, group_id]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(q_input, (0, -1, -1), -1, True)
        tb_graph.new_input(kv_input, (0, -1, -1), -1, True)
        # When q_len > 1, grid is (num_splits, num_head_groups, 1). grid.y
        # blocks read the full output buffer and offset internally via
        # block_linear (bi*num_head_groups*sk + gi*sk + si). Don't partition.
        partial_map = (-1, -1, -1) if q_len > 1 else (0, -1, -1)
        tb_graph.new_input(output_partial, partial_map, -1, True)
        tb_graph.new_input(output_lse, partial_map, -1, True)
        self.kn_graph.customized(
            [q_input, kv_input, output_partial, output_lse], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_decode_sm100", params)

    def mla_reduce_layer(
        self,
        input_partial: DTensor,   # partial O from decode tasks
        input_lse: DTensor,       # partial LSE from decode tasks
        output: DTensor,          # final O: [B*Q_LEN, NUM_HEADS, D_V] bf16
        mla_params: tuple,        # (num_heads, d_v, num_splits, d_start, d_count) or (..., q_len)
        grid_dim: tuple,
        block_dim: tuple,
        q_len: int = 1,
    ):
        if len(mla_params) == 6:
            num_heads, d_v, num_splits, d_start, d_count, q_len = mla_params
        else:
            num_heads, d_v, num_splits, d_start, d_count = mla_params
        params = [num_heads, d_v, num_splits, d_start, d_count, q_len]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # When q_len > 1, grid.x maps to head_group (not batch). The kernel
        # uses block_linear = bi * num_head_groups * sk + gi * sk to
        # offset into the same shared input buffer, so we must NOT partition
        # input/output along grid.x — every block needs the full base pointer.
        partial_map = (-1, -1, -1) if q_len > 1 else (0, -1, -1)
        tb_graph.new_input(input_partial, partial_map, -1, True)
        tb_graph.new_input(input_lse, partial_map, -1, True)
        tb_graph.new_input(output, partial_map, -1, True)
        self.kn_graph.customized(
            [input_partial, input_lse, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_reduce_sm100", params)

    def mla_prefill_layer(
        self,
        q_nope: DTensor,   # [S, H, D_CKV]
        q_pe: DTensor,     # [S, H, D_KPE]
        ckv: DTensor,      # [S, D_CKV]
        kpe: DTensor,      # [S, D_KPE]
        output: DTensor,   # [S, H, D_V]
        mla_params: tuple, # (num_heads, seq_len, d_ckv, d_kpe, d_v)
        grid_dim: tuple,   # (H, num_q_blocks, B)
        block_dim: tuple,  # (256, 1, 1)
        group_id: int = 0,
    ):
        num_heads, seq_len, d_ckv, d_kpe, d_v = mla_params
        params = [num_heads, seq_len, d_ckv, d_kpe, d_v, group_id]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # Kernel reads based on task_metadata.{request_id=head, kv_idx=q_block}
        # and computes its own (S, H, D) offsets, so MPK must NOT try to
        # auto-partition dim 0 by grid.x (grid.x is H, not S). Use -1 on all
        # dims → full barrier event semantics.
        tb_graph.new_input(q_nope, (-1, -1, -1), -1, True)
        tb_graph.new_input(q_pe, (-1, -1, -1), -1, True)
        tb_graph.new_input(ckv, (-1, -1, -1), -1, True)
        tb_graph.new_input(kpe, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [q_nope, q_pe, ckv, kpe, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_prefill_sm100", params)

    def mla_prefill_tp8_layer(
        self,
        q_nope: DTensor,   # [B, S, H, D_QK_NOPE=128]
        q_pe: DTensor,     # [B, S, H, D_QK_ROPE=64]
        k: DTensor,        # [B, S, D_QK=192] (nope+rope concat along last dim)
        v: DTensor,        # [B, S, D_V=128]
        output: DTensor,   # [B, S, H, D_V=128]
        mla_params: tuple, # (num_heads, seq_len)
        grid_dim: tuple,   # (H, num_q_blocks, B)
        block_dim: tuple,  # (128, 1, 1)
    ):
        # MLA Prefill TP=8 (unabsorbed, TMA K/V). NUM_HEADS per rank = 16.
        # Grid: (H, ceil(S/BM), B) where BM=64.
        num_heads, seq_len = mla_params
        params = [num_heads, seq_len]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # Kernel does its own per-block slicing (head, q_block, batch come via
        # task metadata). Each input is presented as the full tensor.
        tb_graph.new_input(q_nope, (-1, -1, -1), -1, True)
        tb_graph.new_input(q_pe, (-1, -1, -1), -1, True)
        tb_graph.new_input(k, (-1, -1, -1), -1, True)
        tb_graph.new_input(v, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [q_nope, q_pe, k, v, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_prefill_tp8_sm100", params)

    def mla_mtp_decode_layer(
        self,
        q_input: DTensor,          # Q tensor [B*Q_LEN*H, D_K] (with TMA desc)
        kv_input: DTensor,         # KV tensor [B*KL, D_K] (with TMA desc)
        output_partial: DTensor,   # Oa: partial output buffer
        output_lse: DTensor,       # La: partial LSE buffer
        q_len: int,
        kv_len: int,
        group_id: int = 0,
    ):
        # Derive internal params (DeepSeek V3: 128 heads, TILE_S=128)
        hpb = 128 // q_len
        while 128 % hpb != 0:
            hpb -= 1
        num_head_groups = 128 // hpb
        num_splits = (kv_len + 128 - 1) // 128

        params = [num_head_groups, q_len, kv_len, num_splits, group_id]
        grid_dim = (num_splits, num_head_groups, self.max_num_batched_requests)
        block_dim = (128, 1, 1)

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(q_input, (-1, -1, -1), -1, True)
        tb_graph.new_input(kv_input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_partial, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_lse, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [q_input, kv_input, output_partial, output_lse], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_mtp_decode_sm100", params)

    def mla_mtp_reduce_layer(
        self,
        input_partial: DTensor,    # Oa from decode tasks
        input_lse: DTensor,        # La from decode tasks
        output: DTensor,           # final O [B, Q_LEN, H, D_V]
        q_len: int,
        kv_len: int,
    ):
        hpb = 128 // q_len
        while 128 % hpb != 0:
            hpb -= 1
        num_head_groups = 128 // hpb
        num_splits = (kv_len + 128 - 1) // 128
        d_v = 512
        # TODO: rd_dv=2 gives 256-1024 reduce blocks (many small tasks in MPK).
        # Consider rd_dv=4 with loop to halve block count, but benchmarked slower.
        # Revisit after MPK runtime refactor when task dispatch overhead is known.
        rd_dv = 2

        params = [num_head_groups, q_len, num_splits, rd_dv]
        grid_dim = ((d_v + rd_dv - 1) // rd_dv,
                    num_head_groups,
                    self.max_num_batched_requests)
        block_dim = (256, 1, 1)

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_partial, (-1, -1, -1), -1, True)
        tb_graph.new_input(input_lse, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [input_partial, input_lse, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, "mla_mtp_reduce_sm100", params)

    # ─────────── MLA-MTP TP variants (ferret-derived, no PDL) ───────────
    # Shape: NUM_HEADS = 128/TP per rank, D_K=576, D_V=512
    # Three variants (TP=2/4/8) — each is a (decode + reduce) pair.

    def _mla_mtp_decode_tp_layer(
        self,
        q_input, kv_input, output_partial, output_lse,
        q_len, kv_len, num_heads,
        task_name, has_v_split=False, q_len_real=None, group_id=0,
    ):
        """Internal helper for TP=2/4/8 decode dispatch.
          q_len: padded Q_LEN passed to the kernel
          q_len_real: TP=8 only — actual unpadded Q_LEN
          num_heads: 64/32/16 per TP variant
          has_v_split: TP=4 only — block_x doubled to encode v_half in low bit
        """
        if num_heads == 64:
            qpg = min(2, q_len)
        elif num_heads == 32:
            qpg = min(4, q_len)
        else:  # TP=8
            qpg = 2
        num_groups = (q_len + qpg - 1) // qpg
        num_splits = (kv_len + 128 - 1) // 128  # TILE_S=128
        # TP=4 packs v_half into block_x low bit → 2× tasks. Kernel unpacks.
        x_mul = 2 if has_v_split else 1
        grid_dim = (num_groups * num_splits * x_mul,
                    self.max_num_batched_requests,
                    1)
        block_dim = (128, 1, 1)

        if num_heads == 16:  # TP=8
            params = [num_groups, q_len, kv_len, num_splits,
                      q_len_real if q_len_real is not None else q_len, group_id]
        else:  # TP=2 and TP=4
            params = [num_groups, q_len, kv_len, num_splits, group_id]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(q_input, (-1, -1, -1), -1, True)
        tb_graph.new_input(kv_input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_partial, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_lse, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [q_input, kv_input, output_partial, output_lse], tb_graph
        )
        self.kn_graph.register_task(tb_graph, task_name, params)

    def _mla_mtp_reduce_tp_layer(
        self,
        input_partial, input_lse, output,
        q_len, kv_len, num_heads, task_name,
    ):
        if num_heads == 64:
            qpg = min(2, q_len)
        elif num_heads == 32:
            qpg = min(4, q_len)
        else:
            qpg = 2
        num_groups = (q_len + qpg - 1) // qpg
        num_splits = (kv_len + 128 - 1) // 128
        d_v = 512
        rd_dv = 2

        params = [num_groups, q_len, num_splits, rd_dv]
        grid_dim = ((d_v + rd_dv - 1) // rd_dv,
                    num_groups,
                    self.max_num_batched_requests)
        block_dim = (256, 1, 1)

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_partial, (-1, -1, -1), -1, True)
        tb_graph.new_input(input_lse, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [input_partial, input_lse, output], tb_graph
        )
        self.kn_graph.register_task(tb_graph, task_name, params)

    def mla_mtp_decode_tp2_layer(
        self, q_input, kv_input, output_partial, output_lse, q_len, kv_len,
        group_id: int = 0,
    ):
        self._mla_mtp_decode_tp_layer(
            q_input, kv_input, output_partial, output_lse,
            q_len, kv_len, num_heads=64,
            task_name="mla_mtp_decode_tp2_sm100", group_id=group_id,
        )

    def mla_mtp_decode_tp2_reduce_layer(
        self, input_partial, input_lse, output, q_len, kv_len,
    ):
        self._mla_mtp_reduce_tp_layer(
            input_partial, input_lse, output, q_len, kv_len, num_heads=64,
            task_name="mla_mtp_decode_tp2_reduce_sm100",
        )

    def mla_mtp_decode_tp4_layer(
        self, q_input, kv_input, output_partial, output_lse, q_len, kv_len,
        group_id: int = 0,
    ):
        # TP=4 V-split: 2× tasks (v_half=0,1). Each writes to a disjoint TMEM
        # column range; output_partial is a single buffer covering both.
        self._mla_mtp_decode_tp_layer(
            q_input, kv_input, output_partial, output_lse,
            q_len, kv_len, num_heads=32,
            task_name="mla_mtp_decode_tp4_sm100", has_v_split=True, group_id=group_id,
        )

    def mla_mtp_decode_tp4_reduce_layer(
        self, input_partial, input_lse, output, q_len, kv_len,
    ):
        self._mla_mtp_reduce_tp_layer(
            input_partial, input_lse, output, q_len, kv_len, num_heads=32,
            task_name="mla_mtp_decode_tp4_reduce_sm100",
        )

    def mla_mtp_decode_tp8_layer(
        self, q_input, kv_input, output_partial, output_lse,
        q_len_real, kv_len, group_id: int = 0,
    ):
        # TP=8 pads Q_LEN to even
        q_len = (q_len_real + 1) & ~1
        self._mla_mtp_decode_tp_layer(
            q_input, kv_input, output_partial, output_lse,
            q_len, kv_len, num_heads=16,
            task_name="mla_mtp_decode_tp8_sm100", q_len_real=q_len_real, group_id=group_id,
        )

    def mla_mtp_decode_tp8_reduce_layer(
        self, input_partial, input_lse, output, q_len_real, kv_len,
    ):
        q_len = (q_len_real + 1) & ~1
        self._mla_mtp_reduce_tp_layer(
            input_partial, input_lse, output, q_len, kv_len, num_heads=16,
            task_name="mla_mtp_decode_tp8_reduce_sm100",
        )

    # MoE Layers
    def tensor_init_layer(
        self,
        input: DTensor,
        dummy_input: DTensor,
        dummy_output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that output
        assert input.num_dims == 2  # (batch_size, output_size)
        assert dummy_input.num_dims == 2 # (batch_size, hidden_size)
        assert dummy_output.num_dims == 2 # (batch_size, output_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, -1, -1), -1, True)
        tb_graph.new_input(dummy_input, (0, -1, -1), -1, True)
        tb_graph.new_input(dummy_output, (0, -1, -1), -1, True)
        self.kn_graph.customized([input, dummy_input, dummy_output], tb_graph)

        self.kn_graph.register_task(tb_graph, "tensor_init")
    
    def moe_topk_softmax_routing_layer(
        self,
        input: DTensor,
        output: tuple[DTensor, DTensor, DTensor],
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, num_experts)
        assert len(output) == 3
        moe_topk_weight, moe_routing_indices, moe_masks = output
        assert moe_topk_weight.num_dims == 2  # (batch_size, num_experts_per_tok)
        assert moe_routing_indices.num_dims == 2  # (num_experts, batch_size)
        assert moe_masks.num_dims == 1  # (num_experts + 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, -1, -1), -1, True)
        tb_graph.new_input(moe_topk_weight, (0, -1, -1), -1, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_masks, (-1, -1, -1), -1, True)
        self.kn_graph.customized([input, moe_topk_weight, moe_routing_indices, moe_masks], tb_graph)

        self.kn_graph.register_task(tb_graph, "moe_topk_softmax_sm100")

    def moe_topk_sigmoid_routing_layer(
        self,
        input: DTensor,
        bias: DTensor,
        output: tuple[DTensor, DTensor, DTensor],
        grid_dim: tuple,
        block_dim: tuple,
        num_groups: int = 8,
        topk_group: int = 4,
        routed_scaling_factor: float = 2.5,
    ):
        import struct

        assert input.num_dims == 2  # (batch_size, num_experts)
        assert bias.num_dims == 1  # (num_experts,)
        assert len(output) == 3
        moe_topk_weight, moe_routing_indices, moe_masks = output
        assert moe_topk_weight.num_dims == 2  # (batch_size, num_experts_per_tok)
        assert moe_routing_indices.num_dims == 2  # (num_experts, batch_size)
        assert moe_masks.num_dims == 1  # (num_experts + 1)

        scaling_bits = struct.unpack("i", struct.pack("f", routed_scaling_factor))[0]
        params = [num_groups, topk_group, scaling_bits]

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, -1, -1), -1, True)
        tb_graph.new_input(bias, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_topk_weight, (0, -1, -1), -1, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_masks, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [input, bias, moe_topk_weight, moe_routing_indices, moe_masks],
            tb_graph,
        )
        self.kn_graph.register_task(tb_graph, "moe_topk_sigmoid_sm100", params)

    def moe_w13_linear_layer(
        self,
        input: DTensor,
        weight: DTensor,
        moe_routing_indices: DTensor,
        moe_mask: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        bias: DTensor = None,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert weight.num_dims == 3  # (num_experts, 2*intermediate_size, hidden_size)
        assert moe_routing_indices.num_dims == 2  # (num_experts_per_tok, batch_size)
        assert moe_mask.num_dims == 1  # (num_experts + 1)
        assert output.num_dims == 3  # (batch_size, num_expert_per_tok, 2*intermediate_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight, (-1, 1, -1), 2, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_mask, (-1, -1, -1), -1, True)
        graph_inputs = [input, weight, moe_routing_indices, moe_mask]
        params = []
        if bias is not None:
            assert bias.num_dims == 2  # (num_experts, 2*intermediate_size)
            assert bias.dim(0) == weight.dim(0)
            assert bias.dim(1) == weight.dim(1)
            # Same partition as the weight's output dim: each task takes its
            # column slice of every expert's row.
            tb_graph.new_input(bias, (-1, 1, -1), -1, True)
            graph_inputs.append(bias)
            params = [1]
        tb_graph.new_input(output, (-1, 2, -1), -1, True)
        self.kn_graph.customized(graph_inputs + [output], tb_graph)

        assert bias is None or self.target_cc == 100, (
            "moe_w13_linear_layer(bias=...) is only implemented for sm100")
        if self.target_cc == 100:
            self.kn_graph.register_task(tb_graph, "moe_w13_linear_sm100", params)
        elif self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "moe_w13_linear_sm90")
        else:
            assert False
            
    def moe_w13_fp8_layer(
        self,
        input_fp8: DTensor,
        input_scale: DTensor,
        weight_fp8: DTensor,
        weight_scale: DTensor,
        moe_routing_indices: DTensor,
        moe_mask: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # input_fp8:           (batch_size, hidden_size)          FP8 E4M3
        # input_scale:         (batch_size, hidden_size//128)     float32
        # weight_fp8:          (num_experts, 2*intermediate_size, hidden_size)  FP8 E4M3
        # weight_scale:        (num_experts, 2*intermediate_size, hidden_size//128)  float32
        # moe_routing_indices: (num_experts, batch_size)  int32, expert-major
        # moe_mask:            (num_experts + 1,)         int32  1-index, not 0-index!
        # output:              (batch_size, num_experts_per_tok, 2*intermediate_size)  BF16
        # The scale factor is fixed to 128.
        assert input_fp8.num_dims == 2
        assert input_scale.num_dims == 2
        assert weight_fp8.num_dims == 3
        assert weight_scale.num_dims == 3
        assert moe_routing_indices.num_dims == 2
        assert moe_mask.num_dims == 1
        assert output.num_dims == 3
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # Note: store_in_dmem=True for all inputs to work around a TBGraph
        # segfault with 3D tensors when store_in_dmem=False.
        tb_graph.new_input(input_fp8,           (-1, -1, -1), -1, True)
        tb_graph.new_input(input_scale,         (-1, -1, -1), -1, True)
        tb_graph.new_input(weight_fp8,          (-1, 1, -1),  -1, True)
        tb_graph.new_input(weight_scale,        (-1, 1, -1),  -1, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_mask,            (-1, -1, -1), -1, True)
        tb_graph.new_input(output,              (-1, 2, -1),  -1, True)
        self.kn_graph.customized(
            [input_fp8, input_scale, weight_fp8, weight_scale,
             moe_routing_indices, moe_mask, output], tb_graph)
        assert self.target_cc == 100, "FP8 group GEMM requires SM100 (Blackwell)"
        self.kn_graph.register_task(tb_graph, "moe_w13_fp8_sm100")

    def moe_w2_fp8_layer(
        self,
        input_fp8: DTensor,
        input_scale: DTensor,
        weight_fp8: DTensor,
        weight_scale: DTensor,
        moe_routing_indices: DTensor,
        moe_mask: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # input_fp8:           (batch_size, num_experts_per_tok, intermediate_size)  FP8 E4M3
        # input_scale:         (batch_size, num_experts_per_tok, intermediate_size//128)  float32
        # weight_fp8:          (num_experts, hidden_size, intermediate_size)  FP8 E4M3
        # weight_scale:        (num_experts, hidden_size, intermediate_size//128)  float32
        # moe_routing_indices: (num_experts, batch_size)  int32, expert-major
        # moe_mask:            (num_experts + 1,)         int32
        # output:              (batch_size, num_experts_per_tok, hidden_size)  BF16
        assert input_fp8.num_dims == 3
        assert input_scale.num_dims == 3
        assert weight_fp8.num_dims == 3
        assert weight_scale.num_dims == 3
        assert moe_routing_indices.num_dims == 2
        assert moe_mask.num_dims == 1
        assert output.num_dims == 3
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # Note: store_in_dmem=True for all inputs to work around a TBGraph
        # segfault with 3D tensors when store_in_dmem=False.
        tb_graph.new_input(input_fp8,           (-1, -1, -1), -1, True)
        tb_graph.new_input(input_scale,         (-1, -1, -1), -1, True)
        tb_graph.new_input(weight_fp8,          (-1, 1, -1),  -1, True)
        tb_graph.new_input(weight_scale,        (-1, 1, -1),  -1, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_mask,            (-1, -1, -1), -1, True)
        tb_graph.new_input(output,              (-1, 2, -1),  -1, True)
        self.kn_graph.customized(
            [input_fp8, input_scale, weight_fp8, weight_scale,
             moe_routing_indices, moe_mask, output], tb_graph)
        assert self.target_cc == 100, "FP8 group GEMM requires SM100 (Blackwell)"
        self.kn_graph.register_task(tb_graph, "moe_w2_fp8_sm100")

    # === FP8 Dense Layers ===
    def quantize_fp8_layer(
        self,
        input: DTensor,
        output_fp8: DTensor,
        output_scale: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        scale_ue8m0: bool = True,
    ):
        """Quantize BF16 input to FP8 with block-wise scale.

        scale_ue8m0=True: output scale is packed UE8M0 uint32 (for FP8 linear GEMM)
        scale_ue8m0=False: output scale is float32 (for MoE group GEMM)
        """
        params = []
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_fp8, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_scale, (-1, -1, -1), -1, True)
        self.kn_graph.customized([input, output_fp8, output_scale], tb_graph)
        task_name = "quantize_fp8_sm100" if scale_ue8m0 else "quantize_fp8_f32scale_sm100"
        self.kn_graph.register_task(tb_graph, task_name, params)

    def linear_fp8_layer(
        self,
        input_fp8: DTensor,
        input_scale: DTensor,
        weight_fp8: DTensor,
        weight_scale: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        params = []
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        # Grid partitions output along dim0 (output_size): each block handles 128 rows
        # input_fp8 and input_scale: not partitioned (all blocks read same input)
        # weight_fp8: partitioned along dim0 by grid.x (output dim)
        # weight_scale: partitioned along dim1 by grid.x (output dim, stored as [pk, aligned_M])
        # output: partitioned along dim1 by grid.x
        # Grid partitions: weight dim0=output, scale dim0=M (column-major), output dim1
        tb_graph.new_input(input_fp8, (-1, -1, -1), -1, True)
        tb_graph.new_input(input_scale, (-1, -1, -1), -1, True)
        tb_graph.new_input(weight_fp8, (0, -1, -1), -1, True)    # grid.x splits dim0 (output)
        tb_graph.new_input(weight_scale, (0, -1, -1), -1, True)  # grid.x splits dim0 (M=output, col-major)
        tb_graph.new_input(output, (1, -1, -1), -1, True)        # grid.x splits dim1 (output)
        self.kn_graph.customized(
            [input_fp8, input_scale, weight_fp8, weight_scale, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "linear_fp8_sm100", params)

    def linear_fp8_with_residual_layer(
        self,
        input_fp8: DTensor,
        input_scale: DTensor,
        weight_fp8: DTensor,
        weight_scale: DTensor,
        residual: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        params = [1]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_fp8, (-1, -1, -1), -1, True)
        tb_graph.new_input(input_scale, (-1, -1, -1), -1, True)
        tb_graph.new_input(weight_fp8, (0, -1, -1), -1, True)    # grid.x splits dim0
        tb_graph.new_input(weight_scale, (0, -1, -1), -1, True)  # grid.x splits dim0 (col-major M)
        tb_graph.new_input(residual, (1, -1, -1), -1, True)      # grid.x splits dim1
        tb_graph.new_input(output, (1, -1, -1), -1, True)        # grid.x splits dim1
        self.kn_graph.customized(
            [input_fp8, input_scale, weight_fp8, weight_scale, residual, output],
            tb_graph)
        self.kn_graph.register_task(
            tb_graph, "linear_fp8_with_residual_sm100", params)

    def moe_silu_mul_layer(
        self,
        input: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        rows_bounded: bool = False,
    ):
        # Currently assume that input/output
        assert input.num_dims == 3 # (batch_size, num_expert_per_tok, 2 * intermediate_size)
        assert output.num_dims == 3 # (batch_size, num_expert_per_tok, intermediate_size)
        # superinfer: rows_bounded (grid.x 1): the active rows are the step's tokens (patch 0014)
        assert not rows_bounded or grid_dim[0] == 1
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, 1, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "moe_silu_mul", [1] if rows_bounded else [])

    def moe_clamped_swiglu_layer(
        self,
        input: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        limit: float = 7.0,
        alpha: float = 1.702,
    ):
        """Gated activation with both halves clamped and a scaled sigmoid:

            out = (clamp(up, -limit, limit) + 1)
                  * min(gate, limit) * sigmoid(min(gate, limit) * alpha)

        `input` holds gate then up, as moe_silu_mul does. A checkpoint that
        stores the two interleaved must be de-interleaved by its loader.
        """
        import struct

        assert input.num_dims == 3  # (batch_size, num_expert_per_tok, 2 * intermediate_size)
        assert output.num_dims == 3  # (batch_size, num_expert_per_tok, intermediate_size)
        params = [struct.unpack("i", struct.pack("f", limit))[0],
                  struct.unpack("i", struct.pack("f", alpha))[0]]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, 1, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "moe_clamped_swiglu", params)
            
    def moe_w2_linear_layer(
        self,
        input: DTensor,
        weight: DTensor,
        moe_routing_indices: DTensor,
        moe_mask: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        bias: DTensor = None,
    ):
        # Currently assume that input/output
        assert input.num_dims == 3  # (batch_size, num_expert_per_tok, intermediate_size)
        assert weight.num_dims == 3  # (num_experts, hidden_size, intermediate_size)
        assert moe_routing_indices.num_dims == 2  # (num_experts_per_tok, batch_size)
        assert moe_mask.num_dims == 1  # (num_experts + 1)
        assert output.num_dims == 3  # (batch_size, num_expert_per_tok, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 2, True)
        tb_graph.new_input(weight, (-1, 1, -1), 2, True)
        tb_graph.new_input(moe_routing_indices, (-1, -1, -1), -1, True)
        tb_graph.new_input(moe_mask, (-1, -1, -1), -1, True)
        graph_inputs = [input, weight, moe_routing_indices, moe_mask]
        params = []
        if bias is not None:
            assert bias.num_dims == 2  # (num_experts, hidden_size)
            assert bias.dim(0) == weight.dim(0)
            assert bias.dim(1) == weight.dim(1)
            tb_graph.new_input(bias, (-1, 1, -1), -1, True)
            graph_inputs.append(bias)
            params = [1]
        tb_graph.new_input(output, (-1, 2, -1), -1, True)
        self.kn_graph.customized(graph_inputs + [output], tb_graph)

        assert bias is None or self.target_cc == 100, (
            "moe_w2_linear_layer(bias=...) is only implemented for sm100")
        if self.target_cc == 100:
            self.kn_graph.register_task(tb_graph, "moe_w2_linear_sm100", params)
        elif self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "moe_w2_linear_sm90")
        else:
            assert False
        
    def moe_mul_sum_add_layer(
        self,
        input: DTensor,
        weight: DTensor,
        residual: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        add_residual_once: bool = True,
        rows_bounded: bool = False,
    ):
        # Currently assume that input/output
        assert input.num_dims == 3  # (batch_size, num_experts_per_tok, hidden_size)
        assert weight.num_dims == 2  # (batch_size, num_experts_per_tok)
        assert residual.num_dims == 2  # (batch_size, hidden_size)
        assert output.num_dims == 2  # (batch_size, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (0, 2, -1), -1, True)
        tb_graph.new_input(weight, (0, -1, -1), -1, True)
        tb_graph.new_input(residual, (0, 1, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized([input, weight, residual, output], tb_graph)

        # Under tensor parallelism the MoE output is row-parallel and followed by
        # an allreduce, so how the residual combines with it depends on what the
        # caller passed:
        #   add_residual_once=True  - the residual holds the same value on every
        #       rank (a skip connection). Exactly one rank may add it, or the
        #       allreduce counts it world_size times (double-counted residual).
        #   add_residual_once=False - the residual is a per-rank partial that the
        #       allreduce is meant to sum, such as a row-parallel shared-expert
        #       output. Every rank must add the partial it was given, or the
        #       other ranks' contributions are dropped.
        # The SM100 kernel skips the residual add when its pointer is null
        # (params[0]==0).
        enable_residual = 1
        if add_residual_once and self.world_size > 1 and self.mpi_rank != 0:
            enable_residual = 0
        # superinfer: rows_bounded (grid.x 1): rows bounded by the step's tokens, as rmsnorm_layer (patch 0014)
        assert not rows_bounded or grid_dim[0] == 1
        self.kn_graph.register_task(
            tb_graph, "moe_mul_sum_add_sm100", [enable_residual] + ([1] if rows_bounded else []))

    # -- DeepSeek-V4.1 glue (superinfer): SIMT tasks in tasks/hopper/v41_*.cuh, native registration in
    # scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch. Hopper builds only: tasks/hopper/task_header.cuh
    # is the one that includes them.

    def _v41_task(self, name: str, tensors: list, maps: list, grid_dim: tuple, block_dim: tuple, params: list):
        assert self.target_cc == 90, f"{name}: the V4.1 glue tasks are in the SM90 task header only"
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for tensor, input_map in zip(tensors, maps, strict=True):
            tb_graph.new_input(tensor, input_map, -1, True)
        self.kn_graph.customized(tensors, tb_graph)
        self.kn_graph.register_task(tb_graph, name, params)

    def v41_router_topk_layer(self, input: DTensor, bias: DTensor, output: tuple[DTensor, DTensor, DTensor],
                              grid_dim: tuple, block_dim: tuple, routed_scaling_factor: float, cap: Optional[DTensor] = None):
        """sqrt(softplus) scores, noaux_tc top-k (v41_router_topk_hopper.cuh). input bf16 (rows, experts or more),
        bias fp32 (experts,); output fp32 weights (rows, k), int32 routing (experts, rows), int32 mask (experts + 1,).
        """
        import struct

        weights, routing, mask = output
        assert input.num_dims == 2 and bias.num_dims == 1 and weights.num_dims == 2
        assert routing.num_dims == 2 and mask.num_dims == 1 and grid_dim == (1, 1, 1)
        scale = struct.unpack("i", struct.pack("f", routed_scaling_factor))[0]
        # cap (patch 0051): the live row count, int32 (1,). When the cap is on every registration of this task takes
        # it, the narrow plans included, so the task type's input count stays constant; a narrow plan ignores it.
        rows = [cap] if cap is not None else []
        self._v41_task("v41_router_topk_sm90", [input, bias, *rows, weights, routing, mask],
                       [(-1, -1, -1)] * (5 + len(rows)), grid_dim, block_dim, [scale])

    def v41_inverse_rope_layer(self, input: DTensor, cos: DTensor, sin: DTensor, output: DTensor, grid_dim: tuple,
                               block_dim: tuple, head_dim: int, rotary_dim: int, interleaved: bool = True,
                               kv_group: int = 0, pos_base: Optional[DTensor] = None):
        """Conjugate RoPE on the last rotary_dim lanes of each head (v41_inverse_rope_hopper.cuh). input/output bf16
        (rows, heads * head_dim); cos/sin (max_position, rotary_dim // 2); grid.x splits the heads. pos_base int32
        (1,): the rows sit at pos_base[0] + t, not at the metadata's positions (the DSpark draft pass, patch 0026)."""
        assert input.num_dims == 2 and output.num_dims == 2 and cos.num_dims == 2 and sin.num_dims == 2
        assert (input.dim(1) // head_dim) % grid_dim[0] == 0
        base = self._v41_base(pos_base)
        self._v41_task("v41_inverse_rope_sm90", [input, cos, sin, *base, output],
                       [(1, -1, -1), (-1, -1, -1), (-1, -1, -1), *[(-1, -1, -1)] * len(base), (1, -1, -1)],
                       grid_dim, block_dim,
                       [head_dim, rotary_dim, self.page_size, int(interleaved), kv_group, len(base)])

    def _v41_base(self, pos_base: Optional[DTensor]) -> list:
        """The optional position-base input (patch 0026): [] or [pos_base], an int32 (1,) tensor every task reads."""
        if pos_base is None:
            return []
        assert pos_base.dtype == int32 and all(d == 1 for d in pos_base.shape), pos_base.shape
        return [pos_base]

    def v41_sparse_mla_split_layer(self, input: DTensor, rows: DTensor, valid: DTensor, cos: DTensor, sin: DTensor,
                                   output: tuple[DTensor, DTensor], grid_dim: tuple, block_dim: tuple,
                                   softmax_scale: float, rotary_dim: int, interleaved: bool = True,
                                   kv_group: int = 0, pos_base: Optional[DTensor] = None):
        """One task per tile of gathered rows and token row (v41_sparse_mla_hopper.cuh). input bf16 q (R, heads,
        head_dim) before RoPE, rows bf16 (R, width, head_dim), valid int32 (R, width) the gather's mask, cos/sin
        (max_position, rotary_dim // 2) the layer's tables; output fp32 partial (R, splits, heads, head_dim), fp32 lse
        (R, splits, heads). grid (splits, R, 1). Each row's task rotates q at its position (interleaved pairs on the
        last rotary_dim lanes, patch 0018), as the CPU reference does in its split. pos_base int32 (1,): row t
        sits at pos_base[0] + t (the DSpark draft pass, patch 0026)."""
        import struct

        partial, lse = output
        assert input.num_dims == 3 and rows.num_dims == 3 and partial.num_dims == 4 and lse.num_dims == 3
        assert grid_dim[0] == partial.dim(1) and rows.dim(1) % grid_dim[0] == 0
        assert grid_dim[1:] == (input.dim(0), 1) and rows.dim(0) == partial.dim(0) == lse.dim(0) == input.dim(0)
        assert valid.dtype == int32 and tuple(valid.shape) == (rows.dim(0), rows.dim(1)), valid.shape
        assert interleaved, "the split rotates interleaved pairs only: a half-split pair spans two lanes' chunks"
        assert cos.num_dims == 2 and sin.num_dims == 2 and cos.dim(1) == rotary_dim // 2
        scale = struct.unpack("i", struct.pack("f", softmax_scale))[0]
        base = self._v41_base(pos_base)
        self._v41_task("v41_sparse_mla_split_sm90", [input, rows, valid, cos, sin, *base, partial, lse],
                       [(-1, 0, -1), (1, 0, -1), (1, 0, -1), (-1, -1, -1), (-1, -1, -1), *[(-1, -1, -1)] * len(base),
                        (1, 0, -1), (1, 0, -1)],
                       grid_dim, block_dim, [scale, rotary_dim, self.page_size, kv_group, len(base)])

    def v41_sparse_mla_merge_layer(self, input: tuple[DTensor, DTensor], sink: Optional[DTensor], output: DTensor,
                                   grid_dim: tuple, block_dim: tuple, rope: Optional[dict] = None):
        """LSE merge of the split partials, with the per-head sink if given (v41_sparse_mla_hopper.cuh). partial
        (R, splits, heads, head_dim), lse (R, splits, heads); output bf16 (R, heads * head_dim); grid.x splits the
        heads, grid.y the rows. rope (patch 0036): v41_inverse_rope_layer's cos, sin, rotary_dim, interleaved,
        kv_group and pos_base, run as the epilogue; output is then the inverse RoPE's."""
        partial, lse = input
        assert partial.num_dims == 4 and lse.num_dims == 3 and output.num_dims == 2
        assert partial.dim(2) % grid_dim[0] == 0 and grid_dim[1:] == (partial.dim(0), 1)
        assert lse.dim(0) == output.dim(0) == partial.dim(0), (lse.shape, output.shape, partial.shape)
        tensors, maps = [partial, lse], [(2, 0, -1), (2, 0, -1)]
        if sink is not None:
            tensors, maps = tensors + [sink], maps + [(0, -1, -1)]
        params = [int(sink is not None)]
        if rope is not None:
            cos, sin = rope["cos"], rope["sin"]
            assert cos.num_dims == sin.num_dims == 2 and cos.dim(1) == rope["rotary_dim"] // 2
            base = self._v41_base(rope.get("pos_base"))
            tensors, maps = tensors + [cos, sin, *base], maps + [(-1, -1, -1)] * (2 + len(base))
            params += [1, rope["rotary_dim"], self.page_size, int(rope["interleaved"]), rope.get("kv_group", 0),
                       len(base)]
        self._v41_task("v41_sparse_mla_merge_sm90", tensors + [output], maps + [(1, 0, -1)], grid_dim, block_dim,
                       params)

    def v41_index_logits_layer(self, input: DTensor, weights: DTensor, k: DTensor, k_scale: DTensor, output: DTensor,
                               grid_dim: tuple, block_dim: tuple):
        """The release reference's bf16 index scores on FP4 q and k (relu(q_h . k_t) w_h summed over the heads), one
        task per page and token row (v41_index_hopper.cuh). input uint8 FP4 (R, heads, dim), weights fp32 (R, heads),
        k uint8 FP4 (pages, page_size, dim), both in the index byte layout; k_scale fp32 (pages, page_size), not read;
        output bf16 (R, pages * page_size). grid (pages, R, 1) (patch 0024)."""
        assert input.num_dims == 3 and weights.num_dims == 2 and k.num_dims == 3 and k_scale.num_dims == 2
        assert grid_dim == (k.dim(0), input.dim(0), 1) and output.dim(1) == k.dim(0) * k.dim(1)
        assert weights.dim(0) == output.dim(0) == input.dim(0), (weights.shape, output.shape, input.shape)
        self._v41_task("v41_index_logits_sm90", [input, weights, k, k_scale, output],
                       [(-1, 0, -1), (-1, 0, -1), (0, -1, -1), (0, -1, -1), (1, 0, -1)], grid_dim, block_dim, [])

    def v41_index_topk_layer(self, input: DTensor, output: DTensor, grid_dim: tuple, block_dim: tuple,
                             num_valid: int, ratio: int, kv_group: int = 0):
        """Top-k logical positions of the index logits, ties to the lower position, -1 fill
        (v41_index_hopper.cuh). input bf16 (R, n), output int32 (R, k); grid (1, R, 1), one task per token row.
        Row t keeps min(num_valid, (p_t + 1) // ratio) positions at run time (patch 0017): the compressed rows of
        the index-K source (compress ratio `ratio`) that exist at its position, not the plan extent."""
        assert input.num_dims == 2 and output.num_dims == 2 and grid_dim == (1, input.dim(0), 1)
        assert output.dim(0) == input.dim(0) and 0 <= num_valid <= input.dim(1) and ratio >= 1
        self._v41_task("v41_index_topk_sm90", [input, output], [(-1, 0, -1), (-1, 0, -1)], grid_dim, block_dim,
                       [num_valid, ratio, self.page_size, kv_group])

    @staticmethod
    def _v41_bits(x: float) -> int:
        import struct

        return struct.unpack("i", struct.pack("f", x))[0]

    def v41_swa_kv_store_layer(self, input: DTensor, weight: DTensor, cos: DTensor, sin: DTensor, output: DTensor,
                               grid_dim: tuple, block_dim: tuple, head_dim: int, rotary_dim: int, kv_offset: int,
                               eps: float, interleaved: bool = True, kv_group: int = 0,
                               pos_base: Optional[DTensor] = None, count: Optional[DTensor] = None):
        """kv_norm + RoPE + E4M3/UE8M0-32 record of the KV row of q_a_kv into the sliding-window ring at
        pos % window (v41_swa_kv_store_hopper.cuh). input bf16 (rows, stride), the row at kv_offset; weight bf16
        (head_dim,); cos/sin (max_position, rotary_dim // 2); output uint8 (1, window, head_dim + head_dim // 32).
        pos_base int32 (1,): row t sits at pos_base[0] + t (the DSpark draft pass); count int32 (1,): only rows
        t < count[0] are stored (the DSpark draft-window store keeps a verify pass's accepted rows). Patch 0026."""
        assert input.num_dims == 2 and weight.num_dims == 1 and output.num_dims == 3 and grid_dim == (1, 1, 1)
        base = self._v41_base(pos_base)
        counts = self._v41_base(count)
        tensors = [input, weight, cos, sin, *base, *counts, output]
        self._v41_task("v41_swa_kv_store_sm90", tensors, [(-1, -1, -1)] * len(tensors), grid_dim,
                       block_dim, [head_dim, rotary_dim, kv_offset, self.page_size, int(interleaved), kv_group,
                                   self._v41_bits(eps), len(base), len(counts)])

    def v41_kv_gather_layer(self, swa: DTensor, topk: Optional[DTensor], cache_c: Optional[DTensor], output: DTensor,
                            valid: DTensor, grid_dim: tuple, block_dim: tuple, head_dim: int, window_rows: int,
                            sliding: int, kv_group: int = 0, pos_base: Optional[DTensor] = None, block: bool = False,
                            block_buffer: Optional[DTensor] = None, store: Optional[dict] = None):
        """Per token row t of the pass, the last `sliding` positions of the ring up to t's own, then (with topk)
        row t's top-k compressed records, dequantized into the split's rows (v41_kv_gather_hopper.cuh). swa uint8
        (1, window, record), topk int32 (R, k), cache_c uint8 (pages, page_size, record); output bf16
        (R, window_rows + k, head_dim), valid int32 (R, window_rows + k): 1 where the row holds a record the query
        sees, else 0, for the split's mask. grid (chunks, R, 1): one task per chunk of width // chunks gathered rows
        (patch 0029, `v41_gather_chunks`) and token row (patch 0014). sliding <= window_rows
        is the model's window; window rows past it stay invalid. Patch 0026: pos_base int32 (1,) puts row t at
        pos_base[0] + t; block (the DSpark draft block): every row sees the last min(sliding + R, kv_len) positions,
        the committed window and the whole block, as CPU dspark_executor.block does. block_buffer uint8
        (1, slots, record): the block's own records, slot pos % slots, so the ring holds the window only (patch 0038).
        store (patch 0039): v41_swa_kv_store_layer's input, weight, cos, sin, eps, kv_offset, rotary_dim and
        interleaved, run in the same tasks (v41_kv_store_gather_hopper.cuh); it writes swa, or with a block buffer
        the block buffer, and every task reads the pass's records from its own copy.
        """
        assert swa.num_dims == 3 and output.num_dims == 3 and grid_dim[1:] == (output.dim(0), 1)
        assert output.dim(1) % grid_dim[0] == 0, (output.shape, grid_dim)
        assert 0 < sliding <= window_rows, (sliding, window_rows)
        assert (topk is None) == (cache_c is None)
        assert topk is None or topk.dim(0) == output.dim(0), (topk.shape, output.shape)
        assert valid.dtype == int32 and tuple(valid.shape) == (output.dim(0), output.dim(1)), valid.shape
        assert block_buffer is None or (block and block_buffer.num_dims == 3), "a block buffer is the block's"
        base, buf = self._v41_base(pos_base), [block_buffer] if block_buffer is not None else []
        if store is not None:
            kv = store["input"]
            assert kv.num_dims == 2 and kv.dim(0) == output.dim(0), (kv.shape, output.shape)
            assert store["kv_offset"] + head_dim <= kv.dim(1)
            whole, written = [(-1, -1, -1)], block_buffer if block_buffer is not None else swa
            tensors = ([kv, store["weight"], store["cos"], store["sin"]] + ([swa] if buf else [])
                       + ([topk, cache_c] if topk is not None else []) + base + [output, valid, written])
            maps = (whole * (4 + len(buf)) + ([(-1, 0, -1), (-1, -1, -1)] if topk is not None else [])
                    + whole * len(base) + [(1, 0, -1)] * 2 + whole)
            self._v41_task("v41_kv_gather_sm90", tensors, maps, grid_dim, block_dim,
                           [head_dim, window_rows, self.page_size, kv_group, int(topk is not None), len(base),
                            sliding, int(block), len(buf), 1, store["rotary_dim"], store["kv_offset"],
                            int(store["interleaved"]), self._v41_bits(store["eps"])])
            return
        tensors = [swa] + ([topk, cache_c] if topk is not None else []) + buf + base + [output, valid]
        maps = ([(-1, -1, -1)] + ([(-1, 0, -1), (-1, -1, -1)] if topk is not None else [])
                + [(-1, -1, -1)] * (len(buf) + len(base)) + [(1, 0, -1)] * 2)
        self._v41_task("v41_kv_gather_sm90", tensors, maps, grid_dim, block_dim,
                       [head_dim, window_rows, self.page_size, kv_group, int(topk is not None), len(base), sliding,
                        int(block), len(buf)])

    @staticmethod
    def v41_gather_chunks(width: int) -> int:
        """The gather's grid.x for `width` rows: one task per 64 rows (the split's tile) when that divides the width
        evenly (640 -> 10, 128 -> 2, 135 -> 3), else one task."""
        chunks = -(-width // 64)
        return chunks if width % chunks == 0 else 1

    def v41_index_q_prep_layer(self, input: tuple[DTensor, DTensor], cos: DTensor, sin: DTensor,
                               output: tuple[DTensor, DTensor], grid_dim: tuple, block_dim: tuple, head_dim: int,
                               rotary_dim: int, interleaved: bool = True, kv_group: int = 0):
        """RoPE + FP4 cast of the index query (blocks of 32, E8M0 scales: the index byte layout) and the head weights
        times softmax_scale * heads^-0.5 (v41_index_q_prep_hopper.cuh). input bf16 q (1, heads * head_dim), bf16
        weights (1, heads); output uint8 q (1, heads, head_dim), fp32 weights (1, heads)."""
        q, weights = input
        q_out, w_out = output
        assert q.num_dims == 2 and weights.num_dims == 2 and q_out.num_dims == 3 and grid_dim == (1, 1, 1)
        self._v41_task("v41_index_q_prep_sm90", [q, weights, cos, sin, q_out, w_out], [(-1, -1, -1)] * 6, grid_dim,
                       block_dim, [head_dim, rotary_dim, self.page_size, int(interleaved), kv_group])

    def v41_index_k_store_layer(self, input: DTensor, weight: DTensor, cos: DTensor, sin: DTensor,
                                output: tuple[DTensor, DTensor], grid_dim: tuple, block_dim: tuple, rotary_dim: int,
                                ratio: int, eps: float, interleaved: bool = True, kv_group: int = 0,
                                cap: Optional[DTensor] = None):
        """k_norm + RoPE + FP4 cast of the index key (the index byte layout) into the index-K cache at the compressed
        position, on a token that completes one (v41_index_k_store_hopper.cuh). input bf16 (1, head_dim); output
        uint8 (pages, page_size, head_dim), fp32 (pages, page_size), the latter not written."""
        k, k_scale = output
        assert input.num_dims == 2 and k.num_dims == 3 and k_scale.num_dims == 2 and grid_dim == (1, 1, 1)
        params = [rotary_dim, ratio, self.page_size, int(interleaved), kv_group, self._v41_bits(eps)]
        # cap (patch 0051): the live row count, as the router's. The task stores min(cap[0], num_tokens) rows.
        rows = [cap] if cap is not None else []
        self._v41_task("v41_index_k_store_sm90", [input, weight, cos, sin, *rows, k, k_scale],
                       [(-1, -1, -1)] * (6 + len(rows)), grid_dim, block_dim, params)

    def v41_kv_compress_layer(self, input: DTensor, weight: DTensor, cos: DTensor, sin: DTensor,
                              output: tuple[DTensor, DTensor], state: Optional[DTensor], grid_dim: tuple,
                              block_dim: tuple, rotary_dim: int, ratio: int, eps: float, interleaved: bool = True,
                              kv_group: int = 0, cap: Optional[DTensor] = None):
        """The C1/C2 compressor: softmax pooling of [Gate | A] over a ratio-2 block (C2) or A itself (C1), then
        compressor.norm (kv_c), RoPE and an E4M3/UE8M0-32 record at the compressed position
        (v41_kv_compress_hopper.cuh). input bf16 (1, ratio > 1 ? 2 * head_dim : head_dim); output uint8 records
        (pages, page_size, record), bf16 kv_c (1, head_dim); state fp32 (slots, 2 * head_dim) for C2, else None: a
        ring of slots >= ratio, slot pos % slots (ratio + R_MAX for a multi-row verify pass)."""
        cache_c, kv_c = output
        assert input.num_dims == 2 and cache_c.num_dims == 3 and kv_c.num_dims == 2 and grid_dim == (1, 1, 1)
        assert ratio in (1, 2) and (state is None) == (ratio == 1)
        assert state is None or (state.num_dims == 2 and state.dim(0) >= ratio), state
        # cap (patch 0051): the live row count, as the index K store's, before the outputs.
        rows = [cap] if cap is not None else []
        tensors = [input, weight, cos, sin, *rows, cache_c, kv_c] + ([state] if state is not None else [])
        params = [rotary_dim, ratio, self.page_size, int(interleaved), kv_group, self._v41_bits(eps)]
        self._v41_task("v41_kv_compress_sm90", tensors, [(-1, -1, -1)] * len(tensors), grid_dim, block_dim, params)

    # -- the packed operand path (superinfer): weights as the release stores them, E4M3 codes or E2M1 pairs with
    # one UE8M0 byte per row and 32 values; tasks/hopper/v41_packed_linear_hopper.cuh, native registration in
    # scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch (TaskType 176, 177).
    _V41_PACKED_FORMATS = {"fp8": 0, "fp4": 1}

    def _v41_packed_operand(self, weight: DTensor, scale: DTensor, k: int, fmt: str) -> None:
        """The operand contract task_register.cc states with assert(), checked here because the native core is a
        Release build (NDEBUG): uint8 codes [.., N, K or K/2] and row scales [.., N, K/32], both contiguous rows."""
        assert fmt in self._V41_PACKED_FORMATS and k % 32 == 0, (fmt, k)
        assert weight.dtype == uint8 and scale.dtype == uint8, (weight.dtype, scale.dtype)
        width = k if fmt == "fp8" else k // 2
        assert weight.dim(weight.num_dims - 1) == width and scale.dim(scale.num_dims - 1) == k // 32, \
            (fmt, k, weight.shape, scale.shape)
        assert weight.stride[-2] == width and scale.stride[-2] == k // 32, (weight.stride, scale.stride)
        assert all(weight.dim(i) == scale.dim(i) for i in range(weight.num_dims - 1)), (weight.shape, scale.shape)

    def v41_linear_packed_layer(self, input: DTensor, weight: DTensor, scale: DTensor, output: DTensor,
                                grid_dim: tuple, block_dim: tuple, fmt: str, residual: Optional[DTensor] = None,
                                rows_bounded: bool = False, act: bool = False, limit: float = 0.0):
        """output = input @ dequant(weight).T (+ residual), BF16 activations, FP32 accumulation. input bf16 (B, K),
        any row stride that is a multiple of 8; weight uint8 (N, K) fp8 or (N, K / 2) fp4; scale uint8 (N, K / 32);
        residual, output bf16 (B, N). grid.x splits the weight rows and the output columns. rows_bounded: the rows
        live this step are the step's tokens (qo_indptr), so a plan of B rows decodes one row a step (patch 0020).
        act: the SwiGLU epilogue, silu(gate) * up clamped by limit > 0 (no residual): each task's weight rows are its
        [gate | up] halves and output (B, N / 2) holds the products (patch 0027)."""
        assert input.num_dims == 2 and weight.num_dims == 2 and scale.num_dims == 2 and output.num_dims == 2
        assert output.dim(1) % grid_dim[0] == 0 and grid_dim[1:] == (1, 1)
        self._v41_packed_operand(weight, scale, input.dim(1), fmt)
        assert input.dtype == bfloat16 and output.dtype == bfloat16 and input.stride[0] % 8 == 0, input.stride
        assert weight.dim(0) == output.dim(1) * (2 if act else 1) and input.dim(0) == output.dim(0), \
            (weight.shape, output.shape)
        assert not act or residual is None
        assert residual is None or (residual.dtype == bfloat16 and tuple(residual.shape) == tuple(output.shape))
        tensors = [input, weight, scale] + ([residual] if residual is not None else []) + [output]
        maps = [(-1, -1, -1), (0, -1, -1), (0, -1, -1)] + ([(1, -1, -1)] if residual is not None else []) \
            + [(1, -1, -1)]
        params = [self._V41_PACKED_FORMATS[fmt], int(residual is not None), int(rows_bounded)]
        if act:
            params += [1, int(np.float32(limit).view(np.int32))]
        self._v41_task("v41_linear_packed_sm90", tensors, maps, grid_dim, block_dim, params)

    def v41_linear_bf16_layer(self, input: DTensor, weight: DTensor, output: DTensor, grid_dim: tuple,
                              block_dim: tuple, rows_bounded: bool = False):
        """output = input @ weight.T, a BF16 weight a few rows a task (tasks/hopper/v41_linear_bf16_hopper.cuh,
        v41_linear_packed_sm90 format 2, patch 0043): the router gate. input bf16 (B, K), any row stride that is a
        multiple of 8; weight bf16 (N, K) contiguous rows; output bf16 (B, N). grid.x splits the weight rows and the
        output columns. rows_bounded as v41_linear_packed_layer's."""
        assert input.num_dims == 2 and weight.num_dims == 2 and output.num_dims == 2
        assert output.dim(1) % grid_dim[0] == 0 and grid_dim[1:] == (1, 1)
        assert input.dtype == bfloat16 and weight.dtype == bfloat16 and output.dtype == bfloat16
        assert input.stride[0] % 8 == 0 and input.dim(1) % 8 == 0 and weight.stride[0] == weight.dim(1), \
            (input.stride, weight.stride)
        assert weight.dim(1) == input.dim(1) and weight.dim(0) == output.dim(1) and input.dim(0) == output.dim(0), \
            (input.shape, weight.shape, output.shape)
        self._v41_task("v41_linear_packed_sm90", [input, weight, output], [(-1, -1, -1), (0, -1, -1), (1, -1, -1)],
                       grid_dim, block_dim, [2, 0, int(rows_bounded)])

    def v41_linear_bf16_argmax_layer(self, input: DTensor, weight: DTensor, residual: DTensor, slots: DTensor,
                                     grid_dim: tuple, block_dim: tuple, rows_bounded: bool = False):
        """A DSpark Markov head with its argmax (v41_linear_packed_sm90 format 3, patch 0050): each task's logits
        bf16(input @ weight.T) + residual over its weight rows, and their argmax (strict >, the lowest row on a tie) as
        argmax_pack's 8 lanes (tasks/hopper/v41_linear_bf16_hopper.cuh); the logits are not stored. input bf16
        (B, K), K a multiple of 256; weight bf16 (N, K) contiguous rows; residual bf16 (B, N); slots bf16
        (B, grid.x * 8), task t's candidate at lanes 8 t (its row task-local). rows_bounded as
        v41_linear_packed_layer's."""
        assert input.num_dims == 2 and weight.num_dims == 2 and residual.num_dims == 2 and slots.num_dims == 2
        assert grid_dim[1:] == (1, 1) and weight.dim(0) % grid_dim[0] == 0 and slots.dim(1) == 8 * grid_dim[0]
        assert all(t.dtype == bfloat16 for t in (input, weight, residual, slots))
        assert input.stride[0] % 8 == 0 and input.dim(1) % 256 == 0 and weight.stride[0] == weight.dim(1), \
            (input.stride, weight.stride)
        assert weight.dim(1) == input.dim(1) and tuple(residual.shape) == (input.dim(0), weight.dim(0)) \
            and slots.dim(0) == input.dim(0), (input.shape, weight.shape, residual.shape, slots.shape)
        self._v41_task("v41_linear_packed_sm90", [input, weight, residual, slots],
                       [(-1, -1, -1), (0, -1, -1), (1, -1, -1), (1, -1, -1)], grid_dim, block_dim,
                       [3, 1, int(rows_bounded)])

    def v41_linear_packed_norm_layer(self, input: DTensor, gamma: DTensor, weight: DTensor, scale: DTensor,
                                     output: DTensor, grid_dim: tuple, block_dim: tuple, fmt: str,
                                     rows_bounded: bool = False, eps: Optional[float] = None):
        """output = rmsnorm(input, gamma) @ dequant(weight).T, the norm recomputed in each task
        (tasks/hopper/v41_linear_packed_norm_hopper.cuh, TaskType 191, patch 0025; E1:
        q_b_proj with q_a_norm as its prologue).
        input bf16 (B, K), any row stride that is a multiple of 8 (q_a, a view of q_a_kv); gamma bf16 (K,); weight,
        scale and output as v41_linear_packed_layer. rows_bounded and eps as rmsnorm_layer's."""
        assert input.num_dims == 2 and weight.num_dims == 2 and scale.num_dims == 2 and output.num_dims == 2
        assert output.dim(1) % grid_dim[0] == 0 and grid_dim[1:] == (1, 1)
        k = input.dim(1)
        self._v41_packed_operand(weight, scale, k, fmt)
        assert input.dtype == bfloat16 and output.dtype == bfloat16 and input.stride[0] % 8 == 0, input.stride
        assert gamma.dtype == bfloat16 and gamma.num_dims == 1 and gamma.dim(0) == k, gamma.shape
        assert weight.dim(0) == output.dim(1) and input.dim(0) == output.dim(0), (weight.shape, output.shape)
        self._v41_task("v41_linear_packed_norm_sm90", [input, gamma, weight, scale, output],
                       [(-1, -1, -1), (-1, -1, -1), (0, -1, -1), (0, -1, -1), (1, -1, -1)], grid_dim, block_dim,
                       [self._V41_PACKED_FORMATS[fmt], int(rows_bounded)]
                       + ([_f32_bits(eps)] if eps is not None else []))

    def v41_moe_packed_layer(
        self,
        input: DTensor,
        weight: DTensor,
        scale: DTensor,
        moe_routing_indices: DTensor,
        moe_mask: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        fmt: str,
        w13: bool,
        expert_lo: int = 0,
        rows_bounded: bool = False,
        act: bool = False,
        limit: float = 0.0,
        act_quant: bool = False,
        split: bool = False,
        split_rows: int = 0,
    ) -> None:
        """Routed experts on packed weights. input bf16 (B, K) for w13, (B, topk, K) for w2; weight uint8
        (experts, N, K or K / 2); scale uint8 (experts, N, K / 32); routing int32 (experts, B); mask int32
        (experts + 1,); output bf16 (B, topk, N). grid (expert stride, column tasks): task x walks the active
        experts x, x + grid.x, ...; grid.y splits the expert rows and the output columns. Expert parallelism: weight
        and scale hold experts [expert_lo, expert_lo + weight.dim(0)) of the routed ones; a selected expert outside
        them gets zeros (patch 0005). rows_bounded: only the step's tokens (qo_indptr) are routed, as the linear's.
        act (w13): the SwiGLU epilogue clamped by limit > 0; output (B, topk, N / 2), grid.y splits it, and each task
        reads its gate rows and their up rows N / 2 later from the whole weight (patch 0027). act_quant (act, FP4):
        x quantized as the release's linear() does, E4M3 per 32 with a UE8M0 scale (patch 0045). split (act, FP4):
        MPK_MOE_SPLIT=active (patch 0049), the tasks cut the step's useful experts by v41_moe_split_chunk and a task's
        columns come at run time, so the output is the whole act, not grid.y's slice of it. split_rows: optional
        active-split width (0058); zero keeps the whole-output width, otherwise it must equal one grid.y tile."""
        assert weight.num_dims == 3 and scale.num_dims == 3 and output.num_dims == 3
        assert input.num_dims == (2 if w13 else 3) and output.dim(2) % grid_dim[1] == 0 and grid_dim[2] == 1
        k = input.dim(input.num_dims - 1)
        self._v41_packed_operand(weight, scale, k, fmt)
        experts, batch, topk = moe_routing_indices.dim(0), output.dim(0), output.dim(1)  # every routed expert
        assert input.dtype == bfloat16 and output.dtype == bfloat16 and input.dim(0) == batch
        assert w13 or input.dim(1) == topk, (input.shape, output.shape)
        assert weight.dim(1) == output.dim(2) * (2 if act else 1) and (w13 or not act), (weight.shape, output.shape)
        assert tuple(moe_routing_indices.shape) == (experts, batch) and tuple(moe_mask.shape) == (experts + 1,)
        assert moe_routing_indices.dtype == int32 and moe_mask.dtype == int32
        assert 0 <= expert_lo and expert_lo + weight.dim(0) <= experts, (expert_lo, weight.shape, experts)
        tensors = [input, weight, scale, moe_routing_indices, moe_mask, output]
        whole = (-1, -1, -1) if act else (-1, 1, -1)  # act: the task finds its rows from bid.y
        # split: the task's columns come at run time, so the output is the whole act, not grid.y's slice (0049)
        maps = [(-1, -1, -1), whole, whole, (-1, -1, -1), (-1, -1, -1), (-1, -1, -1) if split else (-1, 2, -1)]
        params = [self._V41_PACKED_FORMATS[fmt], int(w13), expert_lo, int(rows_bounded)]
        if act:
            params += [1, int(np.float32(limit).view(np.int32))]
        if act_quant or split:
            assert act and fmt == "fp4", "act_quant and the active split are on the W13 + SwiGLU mma path"
            params += [0, int(act_quant)]
        if split:
            assert output.dim(2) % 32 == 0 and grid_dim[1] > 0 and output.dim(2) % grid_dim[1] == 0, (output.shape, grid_dim)
            params += [1]
        assert split_rows == 0 or (split and split_rows > 0 and split_rows % 32 == 0 and split_rows * grid_dim[1] == output.dim(2)), (
            split_rows,
            grid_dim,
        )
        if split_rows:
            params += [split_rows]
        self._v41_task("v41_moe_packed_sm90", tensors, maps, grid_dim, block_dim, params)

    def v41_moe_w2_combine_layer(self, input: DTensor, weight: DTensor, scale: DTensor,
                                 moe_routing_indices: DTensor, topk_weight: DTensor, shared_input: DTensor,
                                 shared_weight: DTensor, shared_scale: DTensor, output: DTensor, grid_dim: tuple,
                                 block_dim: tuple, expert_lo: int = 0, rows_bounded: bool = False,
                                 act_quant: bool = False):
        """experts_w2 + shared_w2 + moe_combine in one task (patch 0031): output (B, N), the rank partial, is
        bf16(shared_input @ dequant(shared_weight).T) + sum over this rank's routed experts of
        bf16(input[b, slot] @ dequant(weight[e]).T) * topk_weight[b, slot]. input bf16 (B, topk, K); weight uint8
        (experts held, N, K / 2) FP4 and scale (experts held, N, K / 32); routing int32 (experts, B); topk_weight fp32
        (B, topk); shared_input bf16 (B, KS); shared_weight uint8 (N, KS) FP8 and shared_scale (N, KS / 32) row
        scales. grid.x splits N. No active list: the task scans the routing table (MPK's 8 inputs). act_quant: the
        routed act quantized as the release's linear() does (patch 0045); the shared input stays bf16."""
        assert input.num_dims == 3 and weight.num_dims == 3 and output.num_dims == 2 and grid_dim[1:] == (1, 1)
        k, n = input.dim(2), weight.dim(1)
        self._v41_packed_operand(weight, scale, k, "fp4")
        self._v41_packed_operand(shared_weight, shared_scale, shared_input.dim(1), "fp8")
        batch, topk, experts = input.dim(0), input.dim(1), moe_routing_indices.dim(0)
        assert input.dtype == bfloat16 and output.dtype == bfloat16 and shared_input.dtype == bfloat16
        assert tuple(output.shape) == (batch, n) and shared_weight.dim(0) == n and n % grid_dim[0] == 0
        assert tuple(moe_routing_indices.shape) == (experts, batch) and moe_routing_indices.dtype == int32
        assert tuple(topk_weight.shape) == (batch, topk) and topk_weight.dtype == float32
        assert 0 <= expert_lo and expert_lo + weight.dim(0) <= experts, (expert_lo, weight.shape, experts)
        tensors = [input, weight, scale, moe_routing_indices, topk_weight, shared_input, shared_weight, shared_scale,
                   output]
        maps = [(-1, -1, -1), (1, -1, -1), (1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (0, -1, -1),
                (0, -1, -1), (1, -1, -1)]
        self._v41_task("v41_moe_packed_sm90", tensors, maps, grid_dim, block_dim,
                       [self._V41_PACKED_FORMATS["fp4"], 0, expert_lo, int(rows_bounded), 0, 0, 1] + [1] * act_quant)

    def v41_argmax_slots_layer(self, value: DTensor, index: DTensor, slots: DTensor, *, pack: bool, world: int,
                               rank: int, vocab_lo: int, grid_dim: tuple, block_dim: tuple):
        """The slotted argmax across tensor-parallel ranks (tasks/hopper/v41_argmax_slots_hopper.cuh, patch 0006).
        pack: value bf16 (B, T) and index int64 (B, T), this rank's argmax_partial over its vocab rows, into slots
        bf16 (B, world * T * 8): 8 byte lanes per candidate, this rank's in slot `rank`, +0 elsewhere, the index
        offset by `vocab_lo`. unpack: the allreduced slots back into value (B, world * T) and index (B, world * T)
        for argmax_reduce."""
        assert value.num_dims == index.num_dims == slots.num_dims == 2 and grid_dim == (1, 1, 1)
        assert value.dtype == bfloat16 and slots.dtype == bfloat16 and index.dtype == int64
        assert 0 <= rank < world and vocab_lo >= 0
        tasks = value.dim(1) if pack else value.dim(1) // world
        assert slots.dim(1) == world * tasks * 8 and index.dim(1) == value.dim(1)
        tensors = [value, index, slots] if pack else [slots, value, index]
        self._v41_task("v41_argmax_slots_sm90", tensors, [(-1, -1, -1)] * 3, grid_dim, block_dim,
                       [int(pack), world, rank, vocab_lo])

    def v41_engram_hash_layer(self, windows: DTensor, constants: DTensor, ids: DTensor, grid_dim: tuple,
                              block_dim: tuple):
        """Engram n-gram hash ids on the device (tasks/hopper/v41_engram_hopper.cuh, patch 0008). windows int64
        (B, ORDER) newest first, constants int64 (ORDER + 2 * (ORDER - 1) * HEADS,): multipliers, primes, row
        offsets; ids int32 (B, (ORDER - 1) * HEADS)."""
        assert windows.num_dims == ids.num_dims == 2 and constants.num_dims == 1 and grid_dim == (1, 1, 1)
        assert windows.dtype == int64 and constants.dtype == int64 and ids.dtype == int32
        self._v41_task("v41_engram_hash_sm90", [windows, constants, ids], [(-1, -1, -1)] * 3, grid_dim, block_dim,
                       [])

    def v41_engram_gather_host_layer(self, ids: DTensor, table: DTensor, scale: DTensor | None, rows: DTensor, *,
                                     row_start: int, grid_dim: tuple, block_dim: tuple):
        """Engram rows read zero-copy from a table in mapped pinned host memory (v41_engram_hopper.cuh, patch
        0008). ids int32 (B, IDS); table (ROWS, DIM): uint8 E4M3 codes with uint8 UE8M0 `scale` (ROWS, DIM / 32),
        or bf16 with `scale` None; rows bf16 (B, IDS, DIM)."""
        assert ids.num_dims == 2 and table.num_dims == 2 and rows.num_dims == 3 and grid_dim == (1, 1, 1)
        assert ids.dtype == int32 and rows.dtype == bfloat16 and row_start >= 0
        packed = scale is not None
        tensors = [ids, table, scale, rows] if packed else [ids, table, rows]
        self._v41_task("v41_engram_gather_host_sm90", tensors, [(-1, -1, -1)] * len(tensors), grid_dim, block_dim,
                       [int(packed), row_start])

    def v41_engram_gate_layer(self, hidden: DTensor, kv: DTensor, q_weight: DTensor, k_weight: DTensor,
                              output: DTensor, *, eps: float, clamp_value: float, grid_dim: tuple, block_dim: tuple):
        """The Engram gate (v41_engram_hopper.cuh, patch 0008): hidden bf16 (B, HC * H), kv bf16 (B, (HC + 1) * H),
        q/k weights bf16 (HC, H) -> output bf16 (B, HC * H). eps and clamp_value pass as their fp32 bits."""
        import struct

        assert hidden.num_dims == kv.num_dims == output.num_dims == 2 and grid_dim == (1, 1, 1)
        bits = [struct.unpack("i", struct.pack("f", v))[0] for v in (eps, clamp_value)]
        self._v41_task("v41_engram_gate_sm90", [hidden, kv, q_weight, k_weight, output], [(-1, -1, -1)] * 5,
                       grid_dim, block_dim, bits)

    def v41_engram_ngram_layer(self, tokens: DTensor, lut: DTensor, windows: DTensor, *, order: int, pad_token_id: int,
                               grid_dim: tuple, block_dim: tuple, kv_group: int = 0):
        """The decoder's Engram windows (v41_engram_hopper.cuh, TaskType 190): tokens int64 (requests, max_seq_len),
        the runtime's own buffer; lut int32 (vocab,); windows int64 (ROWS, order), row t of the step at
        pos = kv_len - num_tokens + t, window[r] = lut[tokens[pos - r]], lut[pad_token_id] before position 0."""
        assert tokens.num_dims == 2 and lut.num_dims == 1 and windows.num_dims == 2 and grid_dim == (1, 1, 1)
        assert tokens.dtype == int64 and lut.dtype == int32 and windows.dtype == int64 and windows.dim(1) == order
        self._v41_task("v41_engram_ngram_sm90", [tokens, lut, windows], [(-1, -1, -1)] * 3, grid_dim, block_dim,
                       [order, pad_token_id, self.page_size, kv_group])

    def v41_dspark_features_layer(self, features: tuple[DTensor, DTensor, DTensor], output: DTensor, *,
                                  grid_dim: tuple, block_dim: tuple):
        """DSpark main_proj's input (v41_dspark_hopper.cuh, patch 0009): the residual stream entering each of the
        three dspark_target_layer_ids layers, bf16 (B, H) each -> output bf16 (B, 3 * H), [a | b | c]."""
        assert len(features) == 3 and output.num_dims == 2 and grid_dim == (1, 1, 1)
        assert all(f.num_dims == 2 and f.dtype == bfloat16 for f in features) and output.dtype == bfloat16
        assert output.dim(1) == 3 * features[0].dim(1)
        self._v41_task("v41_dspark_features_sm90", [*features, output], [(-1, -1, -1)] * 4, grid_dim, block_dim, [])

    def v41_dspark_conf_cap_layer(self, scores: DTensor, buffer: DTensor, count: DTensor, *, grid_dim: tuple,
                                  block_dim: tuple, world: int, rank: int, threshold: float):
        """The confidence cap (v41_dspark_hopper.cuh, patch 0051): scores fp32 (K, 1) -> buffer int32 (1, world + 2),
        one int per rank then the signal word, and count int32 (1,): rank 0's kept rows, also written to
        the count tensor. The verify pass reads it."""
        import struct

        assert scores.dtype == float32 and buffer.dtype == count.dtype == int32 and grid_dim == (1, 1, 1)
        assert buffer.dim(1) == world + 2 and count.dim(0) == 1 and 0 <= rank < world
        bits = struct.unpack("i", struct.pack("f", threshold))[0]
        self._v41_task("v41_dspark_conf_cap_sm90", [scores, buffer, count], [(-1, -1, -1)] * 3, grid_dim, block_dim,
                       [world, rank, bits])

    def v41_dspark_confidence_layer(self, hidden: DTensor, embedding: DTensor, weight: DTensor, output: DTensor, *,
                                    grid_dim: tuple, block_dim: tuple):
        """The DSpark confidence head (v41_dspark_hopper.cuh, patch 0009): hidden bf16 (B, H), the row's Markov
        embedding bf16 (B, R), weight bf16 (1, H + R) -> output fp32 (B, 1), sigmoid([hidden | e] . w)."""
        assert hidden.num_dims == embedding.num_dims == weight.num_dims == output.num_dims == 2
        assert grid_dim == (1, 1, 1) and output.dtype == float32
        assert weight.dim(1) == hidden.dim(1) + embedding.dim(1)
        self._v41_task("v41_dspark_confidence_sm90", [hidden, embedding, weight, output], [(-1, -1, -1)] * 4,
                       grid_dim, block_dim, [])

    def v41_dspark_golden_layer(self, accepted: DTensor, verified: DTensor, output: DTensor, *, grid_dim: tuple,
                                block_dim: tuple):
        """The step's golden token (v41_dspark_hopper.cuh, patch 0010): accepted int32 (1,) from mtp_verify_strict
        (accepted drafts + 1), verified int64 (K + 1,) -> output int64 (1, 1) = verified[accepted - 1]."""
        assert accepted.dtype == int32 and verified.dtype == int64 and output.dtype == int64
        assert grid_dim == (1, 1, 1)
        self._v41_task("v41_dspark_golden_sm90", [accepted, verified, output], [(-1, -1, -1)] * 3, grid_dim,
                       block_dim, [])

    def v41_dspark_accept_layer(self, drafts: DTensor, ids: DTensor, accepted: DTensor, golden: DTensor,
                                position: DTensor, *, grid_dim: tuple, block_dim: tuple):
        """The step's accept (v41_dspark_hopper.cuh, patch 0040): drafts int64 (K,) the previous step's, ids int64
        (rows, ...) the pass's argmax at the plan's rows (K + 1, or MPK_PREFILL_ROWS past it) -> accepted int32 (1,)
        (accepted drafts + 1; a prefill pass: its rows), golden int64 (1, 1) = ids[accepted - 1], position int32
        (1,) = step + accepted. The runtime's step, prompt length, request and qo_indptr are read in the task."""
        assert drafts.dtype == ids.dtype == golden.dtype == int64 and accepted.dtype == position.dtype == int32
        assert ids.dim(0) >= drafts.dim(0) + 1 and grid_dim == (1, 1, 1)
        self._v41_task("v41_dspark_accept_sm90", [drafts, ids, accepted, golden, position], [(-1, -1, -1)] * 5,
                       grid_dim, block_dim, [])

    def v41_prefetch_layer(self, dependency: DTensor, tensors: list, output: DTensor, grid_dim: tuple,
                           block_dim: tuple):
        """L2 prefetch tasks (patch 0046): each of grid.x tasks issues its dim-0 share of every tensor in `tensors`
        (at most 7, row-major) and ends. `dependency` (rows, cols) is never read: task t starts when the producers of
        its dim-1 share are done. A share, not the whole: a whole-tensor reader would join the producer's tasks into
        one event for every reader, the allreduce tiles' too (each would wait for all 128 combine tasks, not its 16).
        `output` (grid.x, 1) is a dummy nothing reads and the tasks never write."""
        assert 1 <= len(tensors) <= 7 and grid_dim[1:] == (1, 1) and output.dim(0) == grid_dim[0]
        assert dependency.num_dims == 2 and dependency.dim(1) % grid_dim[0] == 0
        assert all(t.dim(0) % grid_dim[0] == 0 for t in tensors)
        maps = [(1, -1, -1)] + [(0, -1, -1)] * len(tensors) + [(0, -1, -1)]
        self._v41_task("v41_prefetch_sm90", [dependency, *tensors, output], maps, grid_dim, block_dim,
                       [1 + len(tensors)])

    def v41_dspark_collect_layer(self, golden: DTensor, tokens: list, chain: DTensor, drafts: DTensor, *,
                                 grid_dim: tuple, block_dim: tuple):
        """The step's draft ids (v41_dspark_hopper.cuh, patch 0040): golden int64 (1, 1) and the K Markov tokens
        int64 (1, 1) each -> chain int64 (K, 1) = [golden, t_0 .. t_{K-2}], drafts int64 (1, K) = [t_0 .. t_{K-1}].
        One reader of all K tokens, ordered after the last (each token reaches the next through the chain)."""
        k = len(tokens)
        assert golden.dtype == chain.dtype == drafts.dtype == int64 and all(t.dtype == int64 for t in tokens)
        assert 1 <= k <= 8 and chain.dim(0) == k and drafts.dim(1) == k and grid_dim == (1, 1, 1)
        self._v41_task("v41_dspark_collect_sm90", [golden, *tokens, chain, drafts], [(-1, -1, -1)] * (k + 3),
                       grid_dim, block_dim, [k])

    @staticmethod
    def _f32_bits(value: float) -> int:
        import struct

        return struct.unpack("i", struct.pack("f", value))[0]

    @staticmethod
    def _v41_hc_rows(grid_dim: tuple, rows: int) -> tuple:
        """The map of an hc task's row operands: grid (1, 1, 1), one task over every row; grid (1, R, 1) (patch 0035),
        one task per row, dim 0 split across grid.y (the task's row is bid.y; past the step's tokens it returns)."""
        if grid_dim == (1, 1, 1):
            return (-1, -1, -1)
        assert grid_dim == (1, rows, 1), (grid_dim, rows)
        return (-1, 0, -1)

    def v41_hc_expand_layer(self, x: DTensor, trunk: DTensor, pre_mix: DTensor, *, grid_dim: tuple, block_dim: tuple):
        """The hyper-connection trunk from the embedding (v41_hc_hopper.cuh, patch 0011): x bf16 (B, H) -> trunk bf16
        (B, HC * H), x on every stream, and pre_mix fp32 (B, HC), one-hot on stream 0."""
        assert x.dtype == trunk.dtype == bfloat16 and pre_mix.dtype == float32 and grid_dim == (1, 1, 1)
        self._v41_task("v41_hc_expand_sm90", [x, trunk, pre_mix], [(-1, -1, -1)] * 3, grid_dim, block_dim, [])

    def v41_hc_pre_apply_layer(self, trunk: DTensor, pre_mix: DTensor, x: DTensor, *, grid_dim: tuple,
                               block_dim: tuple, norm_weight: DTensor | None = None, eps: float | None = None):
        """A sub-layer's input (v41_hc_hopper.cuh, patch 0011): trunk bf16 (B, HC * H), pre_mix fp32 (B, HC) -> x
        bf16 (B, H) = sum_s pre_mix[s] * trunk[s]. With `norm_weight` bf16 (H,) (patch 0021), x is that rmsnorm of the
        sum instead: the sub-layer's norm as the epilogue."""
        assert trunk.dtype == x.dtype == bfloat16 and pre_mix.dtype == float32
        row = self._v41_hc_rows(grid_dim, trunk.dim(0))
        if norm_weight is None:
            self._v41_task("v41_hc_pre_apply_sm90", [trunk, pre_mix, x], [row] * 3, grid_dim, block_dim, [])
            return
        assert norm_weight.dtype == bfloat16 and eps is not None
        self._v41_task("v41_hc_pre_apply_sm90", [trunk, pre_mix, norm_weight, x], [row, row, (-1, -1, -1), row],
                       grid_dim, block_dim, [self._f32_bits(eps)])

    def v41_hc_prenorm_layer(self, trunk: DTensor, fn: DTensor, mixes: DTensor, *, hc: int, eps: float,
                             grid_dim: tuple, block_dim: tuple):
        """A site's raw mixes (v41_hc_hopper.cuh, patch 0011): trunk bf16 (B, HC * H), fn fp32 ((2 + HC) * HC,
        HC * H) -> mixes fp32 (B, (2 + HC) * HC) = trunk @ fn^T * rsqrt(mean(trunk^2) + eps). grid.x G > 1 (patch
        0023): G tasks, each a K slice; mixes is then the partials fp32 (B, G * ((2 + HC) * HC + 1)), each task's dots
        and sum of squares, which v41_hc_split_mixes_layer(partials=G) reduces (eps applies there)."""
        g = grid_dim[0]
        assert trunk.dtype == bfloat16 and fn.dtype == mixes.dtype == float32 and grid_dim[1:] == (1, 1)
        if g == 1:
            self._v41_task("v41_hc_prenorm_sm90", [trunk, fn, mixes], [(-1, -1, -1)] * 3, grid_dim, block_dim,
                           [hc, self._f32_bits(eps)])
            return
        assert trunk.dim(1) % g == 0 and (trunk.dim(1) // g) % 4 == 0 and mixes.dim(1) == g * ((2 + hc) * hc + 1)
        self._v41_task("v41_hc_prenorm_sm90", [trunk, fn, mixes], [(1, -1, -1)] * 3, grid_dim, block_dim,
                       [hc, self._f32_bits(eps), g])

    def v41_hc_split_mixes_layer(self, mixes: DTensor, scale: DTensor, base: DTensor,
                                 output: tuple[DTensor, DTensor, DTensor], *, hc: int, pre_eps: float,
                                 post_mult: float, grid_dim: tuple, block_dim: tuple, partials: int = 0,
                                 norm_eps: float | None = None, hidden: int | None = None,
                                 sinkhorn: tuple[int, float] | None = None):
        """A site's pre, post and comb mixes (v41_hc_hopper.cuh, patch 0011): mixes fp32 (B, (2 + HC) * HC), scale
        fp32 (3,), base fp32 ((2 + HC) * HC,) -> pre, post fp32 (B, HC), comb fp32 (B, HC * HC). partials G (patch
        0023): mixes is the wide prenorm's partials (B, G * ((2 + HC) * HC + 1)), reduced here with norm_eps over
        K = HC * hidden. sinkhorn (iters, eps) (patch 0034): comb is Sinkhorn's output, run in the same task."""
        assert all(t.dtype == float32 for t in (mixes, scale, base, *output))
        row = self._v41_hc_rows(grid_dim, mixes.dim(0))
        params = [0, hc, self._f32_bits(pre_eps), self._f32_bits(post_mult)]
        if partials:
            assert norm_eps is not None and hidden is not None and mixes.dim(1) == partials * ((2 + hc) * hc + 1)
            params = [2, *params[1:], partials, self._f32_bits(norm_eps), hidden]
        if sinkhorn is not None:
            assert sinkhorn[0] >= 1
            params += [sinkhorn[0], self._f32_bits(sinkhorn[1])]
        self._v41_task("v41_hc_mixes_sm90", [mixes, scale, base, *output], [row, (-1, -1, -1), (-1, -1, -1)] + [row] * 3,
                       grid_dim, block_dim, params)

    def v41_hc_sinkhorn_layer(self, comb: DTensor, output: DTensor, *, hc: int, iters: int, eps: float,
                              grid_dim: tuple, block_dim: tuple):
        """Sinkhorn normalisation of comb (v41_hc_hopper.cuh, patch 0011): fp32 (B, HC * HC) -> fp32 (B, HC * HC)."""
        assert comb.dtype == output.dtype == float32 and iters >= 1
        self._v41_task("v41_hc_mixes_sm90", [comb, output], [self._v41_hc_rows(grid_dim, comb.dim(0))] * 2, grid_dim,
                       block_dim,
                       [1, hc, iters, self._f32_bits(eps)])

    def v41_hc_post_layer(self, x: DTensor, trunk: DTensor, post_mix: DTensor, comb: DTensor, output: DTensor, *,
                          grid_dim: tuple, block_dim: tuple):
        """A sub-layer's output into the trunk (v41_hc_hopper.cuh, patch 0011): x bf16 (B, H), trunk bf16
        (B, HC * H), post_mix fp32 (B, HC), comb fp32 (B, HC * HC) -> output bf16 (B, HC * H), a new buffer:
        output[o] = post_mix[o] * x + sum_i comb[i][o] * trunk[i]."""
        assert x.dtype == trunk.dtype == output.dtype == bfloat16
        assert post_mix.dtype == comb.dtype == float32
        self._v41_task("v41_hc_post_sm90", [x, trunk, post_mix, comb, output],
                       [self._v41_hc_rows(grid_dim, x.dim(0))] * 5, grid_dim, block_dim, [])

    def v41_hc_post_pre_apply_layer(self, x: DTensor, trunk: DTensor, post_mix: DTensor, comb: DTensor,
                                    pre_mix: DTensor, output: DTensor, y: DTensor, *, grid_dim: tuple,
                                    block_dim: tuple, norm_weight: DTensor | None = None, eps: float | None = None):
        """v41_hc_post_layer, then the next site's v41_hc_pre_apply_layer on its output, in one task (patch 0022):
        also pre_mix fp32 (B, HC) [and norm_weight bf16 (H,)] -> y bf16 (B, H), that pre_apply's x [its rmsnorm]."""
        assert x.dtype == trunk.dtype == output.dtype == y.dtype == bfloat16
        assert post_mix.dtype == comb.dtype == pre_mix.dtype == float32
        row = self._v41_hc_rows(grid_dim, x.dim(0))
        inputs = [x, trunk, post_mix, comb, pre_mix] + ([] if norm_weight is None else [norm_weight])
        maps = [row] * 5 + ([] if norm_weight is None else [(-1, -1, -1)]) + [row, row]
        self._v41_task("v41_hc_post_sm90", inputs + [output, y], maps, grid_dim, block_dim,
                       [1] if norm_weight is None else [1, self._f32_bits(eps)])

    def v41_hc_norm_layer(self, y: DTensor, norm_weight: DTensor, output: DTensor, *, eps: float, grid_dim: tuple,
                          block_dim: tuple):
        """The rmsnorm v41_hc_post_pre_apply_layer runs as its epilogue, as its own task (patch 0044): y bf16 (B, H),
        the x an allreduce's tiles wrote (nvshmem_oneshot_allreduce_hc_post), norm_weight bf16 (H,) -> output."""
        assert y.dtype == norm_weight.dtype == output.dtype == bfloat16
        row = self._v41_hc_rows(grid_dim, y.dim(0))
        self._v41_task("v41_hc_norm_sm90", [y, norm_weight, output], [row, (-1, -1, -1), row], grid_dim, block_dim,
                       [self._f32_bits(eps)])

    def splitk_linear_layer(
        self,
        input: DTensor,
        weight: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert weight.num_dims == 2  # (hidden_size, hidden_size / world_size)
        assert output.num_dims == 2  # (batch_size, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, 1, -1), 1, True)
        tb_graph.new_input(weight, (0, 1, -1), 1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        self.kn_graph.customized([input, weight, output], tb_graph)

        if self.target_cc == 100:
            self.kn_graph.register_task(tb_graph, "splitk_linear_sm100")
        elif self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "splitk_linear_swapAB_hopper")
        else:
            assert False

    def linear_layer(
        self,
        input: DTensor,
        weight: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        bias: DTensor = None,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert weight.num_dims == 2  # (hidden_size, hidden_size / world_size)
        assert output.num_dims == 2  # (batch_size, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight, (0, -1, -1), 1, True)
        if bias is not None:
            assert bias.num_dims == 2  # (1, hidden_size) -- one shared row
            assert bias.dim(0) == 1
            assert bias.dim(1) == output.dim(1)
            # Same partition as the output: each task takes its column slice.
            tb_graph.new_input(bias, (1, -1, -1), -1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        graph_inputs = [input, weight] + ([bias] if bias is not None else [])
        self.kn_graph.customized(graph_inputs + [output], tb_graph)

        # A bias reuses the residual epilogue with a zero row stride, which
        # only sm100 implements; elsewhere the param is dropped in a Release
        # build and the bias lost.
        assert bias is None or self.target_cc == 100, (
            f"linear_layer(bias=...) is only implemented for sm100, "
            f"got target_cc={self.target_cc}")
        if self.target_cc == 100 or 90 <= self.target_cc < 100:
            # The SM100 output TMA needs each task's column slice 16-byte
            # aligned; a misaligned one dies at launch as an illegal
            # instruction. SM90's swapAB output descriptor keeps the allocation
            # base and applies the slice as a TMA store coordinate; that
            # coordinate must still advance in multiples of 16 bytes.
            cols_per_task = output.dim(1) // grid_dim[0]
            assert output.dim(1) % grid_dim[0] == 0 and cols_per_task % 8 == 0, (
                f"linear_layer: {output.dim(1)} output columns over "
                f"{grid_dim[0]} tasks gives {output.dim(1) / grid_dim[0]} "
                f"columns each; it must divide evenly into a multiple of 8")
        if bias is not None:
            # params[0]=1: a bias is added on every rank. Unlike a residual
            # it is column-parallel, so an allreduce does not double-count it.
            self.kn_graph.register_task(
                tb_graph, "linear_with_bias_sm100", [1, 1])
        elif self.target_cc >= 100 and self.target_cc < 120:
            self.kn_graph.register_task(tb_graph, "linear_sm100")
        elif self.target_cc >= 90 and self.target_cc < 100:
            if weight.dim(0) // grid_dim[0] <= 64:
                self.kn_graph.register_task(tb_graph, "linear_swapAB_hopper")
                # self.kn_graph.register_task(tb_graph, "linear_cutlass_hopper")
            else:
                self.kn_graph.register_task(tb_graph, "linear_swapAB_hopper")
        elif self.target_cc >= 80 and self.target_cc < 90:
            self.kn_graph.register_task(tb_graph, "linear")
        else:
            assert False, f"Unsupported compute capability: {self.target_cc}"

    def linear_argmax_lanes_layer(self, input: DTensor, weight: DTensor, output: DTensor, grid_dim: tuple, block_dim: tuple) -> None:
        """linear_layer on SM90 (linear_swapAB_hopper) whose tasks also find their argmax (superinfer patch 0054,
        tasks/hopper/v41_tile_argmax.cuh): each task's candidate over its column slice, argmax_partial's rules, is
        written as argmax_pack's 8 byte lanes over the first 8 columns of that slice of every row; the other
        columns are the logits. nvshmem_oneshot_argmax_lanes_step reads them. Every task's slice is whole 64-column
        atoms, at most 5 (the kernel's output slots)."""
        assert input.num_dims == weight.num_dims == output.num_dims == 2 and 90 <= self.target_cc < 100
        cols = output.dim(1) // grid_dim[0]
        assert output.dim(1) % grid_dim[0] == 0 and cols % 64 == 0 and cols // 64 <= 5, (output.dim(1), grid_dim)
        assert output.dim(0) <= 16
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight, (0, -1, -1), 1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        self.kn_graph.customized([input, weight, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "linear_swapAB_hopper", [1])

    def linear_with_residual_layer(
        self,
        input: DTensor,
        weight: DTensor,
        residual: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        add_residual_once: bool = True,
    ):
        # superinfer: add_residual_once as moe_mul_sum_add_layer's. False: the residual is the rank's own slice of a
        # vocab-parallel output (the DSpark Markov head adds its draft logits slice), which every rank adds.
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, hidden_size / world_size)
        assert weight.num_dims == 2  # (hidden_size, hidden_size / world_size)
        assert residual.num_dims == 2  # (batch_size, hidden_size)
        assert output.num_dims == 2  # (batch_size, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight, (0, -1, -1), 1, True)
        tb_graph.new_input(residual, (1, -1, -1), -1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        self.kn_graph.customized([input, weight, residual, output], tb_graph)
        
        if 90 <= self.target_cc < 100:
            # The residual descriptor's slice base and the output descriptor's
            # column coordinate must both be 16-byte aligned (params 2 and 3).
            cols_per_task = output.dim(1) // grid_dim[0]
            assert output.dim(1) % grid_dim[0] == 0 and cols_per_task % 8 == 0, (
                f"linear_with_residual_layer: {output.dim(1)} output columns "
                f"over {grid_dim[0]} tasks gives "
                f"{output.dim(1) / grid_dim[0]} columns each; it must divide "
                f"evenly into a multiple of 8")
        params = []
        enable_residual = 1
        if add_residual_once and self.world_size > 1 and self.mpi_rank != 0:
            enable_residual = 0
        params.append(enable_residual)
        if self.target_cc >= 100 and self.target_cc < 120:
            self.kn_graph.register_task(tb_graph, "linear_with_residual_sm100", params)
        elif self.target_cc >= 90 and self.target_cc < 100:
            if weight.dim(0) // grid_dim[0] <= 64:
                # self.kn_graph.register_task(tb_graph, "linear_cutlass_with_residual_hopper")
                self.kn_graph.register_task(tb_graph, "linear_swapAB_with_residual_hopper", params)
            else:
                self.kn_graph.register_task(tb_graph, "linear_swapAB_with_residual_hopper", params)
        elif self.target_cc >= 80 and self.target_cc < 90:
            self.kn_graph.register_task(tb_graph, "linear_with_residual")
        else:
            assert False, f"Unsupported compute capability: {self.target_cc}"

    def allreduce_layer(
        self,
        input: DTensor,
        buffer: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, hidden_size)
        assert buffer.num_dims == 3  # (world_size, batch_size, hidden_size)
        assert output.num_dims == 2  # (batch_size, hidden_size)
        # params[0]: num_gpus
        # params[1]: my_gpu_id
        best_implementation = auto_select_allreduce_implementation(self.world_size, self.mpi_rank)
        tensors = {
            "input": input,
            "buffer": buffer,
            "output": output,
        }
        params = [self.world_size, self.mpi_rank]
        best_implementation.register_tasks(self, tensors=tensors, grid_dim=grid_dim,
                                           block_dim=block_dim, params=params)


    def silu_mul_layer(
        self,
        input: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2 # (batch_size, 2 * intermediate_size)
        assert output.num_dims == 2 # (batch_size, intermediate_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (1, -1, -1), 1, True)
        tb_graph.new_input(output, (1, -1, -1), 1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "silu_mul" if self.target_cc == 90 else "silu_mul")

    def identity_layer(
        self,
        input: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        dependent_tensor: DTensor = None,
    ):
        # TODO: Add support from kn_graph
        last_dim = 0
        assert input.num_dims == output.num_dims
        for i in range(input.num_dims):
            assert input.dim(i) == output.dim(i)
            last_dim = i
        assert last_dim == 1 or last_dim == 2
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (last_dim, -1, -1), 1, True)
        tb_graph.new_input(output, (last_dim, -1, -1), 1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "identity")

    def elementwise_add_layer(
        self,
        input_a: DTensor,
        input_b: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        """Element-wise add: output = input_a + input_b.
        Used for residual connections when fused with_residual kernels are broken."""
        assert input_a.num_dims == 2
        assert input_b.num_dims == 2
        assert output.num_dims == 2
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_a, (0, -1, -1), -1, True)
        tb_graph.new_input(input_b, (0, -1, -1), -1, True)
        tb_graph.new_input(output, (0, -1, -1), -1, True)
        self.kn_graph.customized([input_a, input_b, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "elementwise_add_sm100")

    def silu_mul_linear_with_residual_layer(
        self,
        input: DTensor,
        weight: DTensor,
        residual: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, 2*intermediate_size)
        assert weight.num_dims == 2  # (hidden_size, intermediate_size)
        assert residual.num_dims == 2  # (batch_size, hidden_size)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), 1, True)
        tb_graph.new_input(weight, (0, -1, -1), 1, True)
        tb_graph.new_input(residual, (1, -1, -1), 1, True)
        tb_graph.new_input(output, (1, -1, -1), 1, True)
        self.kn_graph.customized([input, weight, residual, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "silu_mul_linear_with_residual")

    def argmax_layer(
        self, input: DTensor, output: DTensor, grid_dim: tuple, block_dim: tuple
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, vocab_size)
        assert output.num_dims == 2  # (batch_size, 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "argmax")

    def argmax_partial_layer(
        self,
        input: DTensor,
        output: tuple[DTensor, DTensor],
        grid_dim: tuple,
        block_dim: tuple,
        vocab_size: int = None,
    ):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, vocab_size)
        assert len(output) == 2
        output_value, output_index = output
        assert output_value.num_dims == 2  # (batch_size, num_tasks)
        assert output_index.num_dims == 2  # (batch_size, num_tasks)
        num_tasks = grid_dim[0]
        self.argmax_partial_output_size = input.dim(1) // num_tasks
        # vocab_size: real vocab size when input.dim(1) is padded (e.g. the
        # lm_head padded to 153600); positions at/after it never win argmax.
        params = [num_tasks] if vocab_size is None else [num_tasks, vocab_size]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (1, 0, -1), -1, True)
        tb_graph.new_input(output_value, (1, 0, -1), -1, True)
        tb_graph.new_input(output_index, (1, 0, -1), -1, True)
        self.kn_graph.customized([input, output_value, output_index], tb_graph)
        if self.target_cc == 100 or self.target_cc == 90:
            self.kn_graph.register_task(tb_graph, "argmax_partial_sm100", params)
        else:
            self.kn_graph.register_task(tb_graph, "argmax_partial", params)

    def argmax_reduce_layer(
        self,
        input: tuple[DTensor, DTensor],
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        # Currently assume that input/output
        assert len(input) == 2
        input_value, input_index = input
        assert input_value.num_dims == 2  # (batch_size, num_tasks)
        assert input_index.num_dims == 2  # (batch_size, num_tasks)
        assert output.num_dims == 2  # (batch_size, 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_value, (1, 0, -1), -1, True)
        tb_graph.new_input(input_index, (1, 0, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True) #TODO: Make sure the output map is expected
        self.kn_graph.customized([input_value, input_index, output], tb_graph)
        if self.target_cc == 100:
            self.kn_graph.register_task(
                tb_graph, "argmax_reduce_sm100", [self.argmax_partial_output_size]
            )
        else:
            self.kn_graph.register_task(
                tb_graph, "argmax_reduce", [self.argmax_partial_output_size]
            )

    def sampling_sm100_layer(
        self,
        logits: DTensor,      # [batch_size, vocab_size]
        output: DTensor,      # [batch_size, 1]
        grid_dim: tuple,
        block_dim: tuple,
        seed: int = 42,
    ):
        """Sampling from logits using Gumbel-Max trick for stochastic token generation.

        Deprecated for production use: no temperature/top-k/top-p, no vocab-pad
        bound, writes int into int64 output_tokens, and freezes the Philox
        offset at compile time. Prefer sampling_partial_layer +
        sampling_reduce_layer.
        """
        assert logits.num_dims == 2      # (batch_size, vocab_size)
        assert output.num_dims == 2      # (batch_size, 1)

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(logits, (0, -1, -1), -1, True)
        tb_graph.new_input(output, (0, -1, -1), -1, True)
        self.kn_graph.customized([logits, output], tb_graph)

        # Register task with seed parameter
        self.kn_graph.register_task(tb_graph, "sampling_sm100", [seed])

    def sampling_partial_layer(
        self,
        input: DTensor,                  # [batch_size, padded_vocab_size]
        output: tuple[DTensor, DTensor], # values fp32, token ids int64
        grid_dim: tuple,
        block_dim: tuple,
        vocab_size: int = None,
        topk_max: int = 32,
        temperature: float = 1.0,
    ):
        # Per-chunk stage of temperature/top-k/top-p sampling: keeps the
        # topk_max largest scaled logits of each vocab chunk plus the chunk's
        # max and exp-sum, so the reduce stage can rebuild the exact softmax
        # normalizer without rereading the logits.
        import struct

        assert input.num_dims == 2
        output_value, output_index = output
        assert output_value.num_dims == 2  # [batch, num_tasks * (topk_max+2)]
        assert output_index.num_dims == 2  # [batch, num_tasks * topk_max]
        num_tasks = grid_dim[0]
        assert output_value.dim(1) == num_tasks * (topk_max + 2)
        assert output_index.dim(1) == num_tasks * topk_max
        # The union of the per-chunk lists contains the global top-topk_max, so
        # a larger top_k (or a wider nucleus) could not be served exactly.
        assert 0 < topk_max <= 128
        self.sampling_num_partial_tasks = num_tasks
        self.sampling_topk_max = topk_max
        # vocab_size: real vocab size when input.dim(1) is padded (e.g. the
        # lm_head padded to 153600); padding rows must never be sampled.
        vocab = input.dim(1) if vocab_size is None else vocab_size
        temp_bits = struct.unpack("i", struct.pack("f", temperature))[0]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (1, 0, -1), -1, True)
        tb_graph.new_input(output_value, (1, 0, -1), -1, True)
        tb_graph.new_input(output_index, (1, 0, -1), -1, True)
        self.kn_graph.customized([input, output_value, output_index], tb_graph)
        self.kn_graph.register_task(
            tb_graph,
            "sampling_partial_sm100",
            [num_tasks, vocab, topk_max, temp_bits],
        )

    def sampling_reduce_layer(
        self,
        input: tuple[DTensor, DTensor],
        output: DTensor,                 # [batch_size, 1] int64 token ids
        grid_dim: tuple,
        block_dim: tuple,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 42,
    ):
        # Applies top-k then top-p to the merged candidates and draws with the
        # Gumbel-Max trick. temperature <= 0 decodes greedily, which keeps one
        # compiled graph usable for both sampled and deterministic decoding.
        import struct

        assert len(input) == 2
        input_value, input_index = input
        assert input_value.num_dims == 2
        assert input_index.num_dims == 2
        assert output.num_dims == 2
        assert 0.0 < top_p <= 1.0
        topk_max = self.sampling_topk_max
        num_tasks = self.sampling_num_partial_tasks
        # top_k above topk_max cannot be answered from the per-chunk lists.
        assert top_k <= topk_max, (
            f"top_k={top_k} exceeds the per-chunk candidate budget "
            f"topk_max={topk_max}; raise topk_max in sampling_partial_layer")
        top_p_bits = struct.unpack("i", struct.pack("f", top_p))[0]
        greedy = 1 if temperature <= 0.0 else 0
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_value, (1, 0, -1), -1, True)
        tb_graph.new_input(input_index, (1, 0, -1), -1, True)
        tb_graph.new_input(output, (0, 1, -1), -1, True)
        self.kn_graph.customized([input_value, input_index, output], tb_graph)
        self.kn_graph.register_task(
            tb_graph,
            "sampling_reduce_sm100",
            [num_tasks, topk_max, top_p_bits, top_k, greedy, seed],
        )

    def find_ngram_partial_layer(
        self, input: DTensor, output: DTensor, grid_dim: tuple, block_dim: tuple, ngram_size: int = 3):
        # Currently assume that input/output
        assert input.num_dims == 2  # (batch_size, seq_len)
        assert output.num_dims == 2  # (batch_size, num_tasks)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (1, -1, -1), -1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "find_ngram_partial", [ngram_size])
        
    def find_ngram_global_layer(
        self, input: tuple[DTensor, DTensor], output: DTensor, grid_dim: tuple, block_dim: tuple, ngram_size: int = 3, spec_length: int = 5):
        # Currently assume that input/output
        assert len(input) == 2
        partial_results, tokens = input
        assert partial_results.num_dims == 2  # (batch_size, num_tasks)
        assert tokens.num_dims == 2  # (batch_size, vocab_size)
        assert output.num_dims == 2  # (batch_size, 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(partial_results, (-1, -1, -1), -1, True)
        tb_graph.new_input(tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([partial_results, tokens, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "find_ngram_global", [ngram_size, spec_length])

    def prompt_lookup_spec_handler(
        self, 
        spec_decode_config: PromptLookupConfig,
        tokens: DTensor,
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
    ):
        partial_ngram_output = self.new_tensor(
            dims=(tokens.dim(0), 96),
            dtype=int64,
            name="partial_ngram_output",
            io_category="cuda_tensor",
        )
        self.find_ngram_partial_layer(
            input=tokens, 
            output=partial_ngram_output, 
            grid_dim=grid_dim, 
            block_dim=block_dim, 
            ngram_size=spec_decode_config.ngram_size
        )
        spec_tokens = self.new_tensor(
            dims=(tokens.dim(0), spec_decode_config.spec_length + 1),
            dtype=int64,
            name="spec_tokens",
            io_category="cuda_tensor",
        )   
        self.find_ngram_global_layer(
            input=(partial_ngram_output, tokens), 
            output=spec_tokens, 
            grid_dim=(1, 1, 1), 
            block_dim=(128, 1, 1), 
            ngram_size=spec_decode_config.ngram_size,
            spec_length=spec_decode_config.spec_length
        )
        return spec_tokens
    
    def draft_forward_layer_dispatcher(
        self,
        spec_decode_config: SpecDecodeConfig,
        tokens: DTensor,
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
    ):
        method = spec_decode_config.method
        handler = self._spec_decode_handlers[method]
        if handler is None:
            raise ValueError(f"Invalid spec decode method: {method}")
        return handler(spec_decode_config, tokens, grid_dim, block_dim)
    
    def target_verify_greedy_layer(
        self, input: tuple[DTensor, DTensor], output: DTensor, grid_dim: tuple, block_dim: tuple):
        # Currently assume that input/output
        # This tensor is not realy used
        assert len(input) == 2
        spec_tokens, target_tokens = input
        assert spec_tokens.num_dims == 2  # (batch_size, vocab_size)
        assert target_tokens.num_dims == 2  # (batch_size, vocab_size)
        assert output.num_dims == 2  # (batch_size, 1)
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(spec_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(target_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([spec_tokens, target_tokens, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "target_verify_greedy")
        
    def prompt_lookup_verify_handler(
        self,
        spec_decode_config: SpecDecodeConfig,
        spec_tokens: DTensor,
        target_output: DTensor,
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
    ):
        # This tensor is not realy used
        verify_out = self.new_tensor(
            dims=(1, 1),
            dtype=int64,
            name="verify_out",
            io_category="cuda_tensor",
        )
        self.target_verify_greedy_layer(
            input=(spec_tokens, target_output), output=verify_out, grid_dim=grid_dim, block_dim=block_dim
        )
        return verify_out
    
    def verify_layer_dispatcher(
        self,
        spec_decode_config: SpecDecodeConfig,
        spec_tokens: DTensor,
        target_output: DTensor,
        grid_dim: tuple[int, int, int] = (1, 1, 1),
        block_dim: tuple[int, int, int] = (128, 1, 1),
    ):
        method = spec_decode_config.method
        handler = self._spec_verify_handlers[method]
        if handler is None:
            raise ValueError(f"Invalid spec decode method: {method}")
        return handler(spec_decode_config, spec_tokens, target_output, grid_dim, block_dim)

    # === MTP (Multi-Token Prediction) Layers ===
    def mtp_token_scatter_layer(
        self,
        src: DTensor,
        dst: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        batch_size: int,
        num_slots: int,
        slot_idx: int,
    ):
        params = [batch_size, num_slots, slot_idx]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(src, (-1, -1, -1), -1, True)
        tb_graph.new_input(dst, (-1, -1, -1), -1, True)
        self.kn_graph.customized([src, dst], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_token_scatter", params)

    def mtp_prepare_verify_layer(
        self,
        main_token: DTensor,
        draft_tokens: DTensor,
        tokens_buffer: DTensor,
        step: DTensor,
        num_new_tokens: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        num_draft_tokens: int,
        max_seq_len: int,
    ):
        params = [num_draft_tokens, max_seq_len]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(main_token, (-1, -1, -1), -1, True)
        tb_graph.new_input(draft_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(tokens_buffer, (-1, -1, -1), -1, True)
        tb_graph.new_input(step, (-1, -1, -1), -1, True)
        tb_graph.new_input(num_new_tokens, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [main_token, draft_tokens, tokens_buffer, step, num_new_tokens], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_prepare_verify", params)

    def mtp_build_embed_input_layer(
        self,
        output_tokens: DTensor,       # [mbt, 1] int64 — main model's argmax
        mtp_input_tokens: DTensor,    # [mbt, 1] int64 — MTP embed input (written)
        grid_dim: tuple,
        block_dim: tuple,
        batch_size: int,
        max_seq_len: int,
    ):
        """Build MTP's per-iteration embedding input token buffer.
        vLLM-aligned (eagle.py L666-669): positions [0..mbt-2] read from shifted
        ground-truth prompt tokens (`runtime_config.tokens[step[0] + i + 1]`),
        position mbt-1 reads from `output_tokens[mbt-1]` (current iter's argmax).
        `tokens` buffer and `step` are read via runtime_config, not attached.
        """
        params = [batch_size, max_seq_len]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(output_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(mtp_input_tokens, (-1, -1, -1), -1, True)
        self.kn_graph.customized([output_tokens, mtp_input_tokens], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_build_embed_input", params)

    def softmax_gather_layer(
        self,
        logits: DTensor,          # [batch, vocab_size] BF16
        token_ids: DTensor,       # [batch, 1] int64
        output_probs: DTensor,    # [batch, 1] float32
        grid_dim: tuple,
        block_dim: tuple,
    ):
        """Fused softmax + gather: output[b] = softmax(logits[b])[token_id[b]]."""
        assert logits.num_dims == 2
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(logits, (-1, -1, -1), -1, True)
        tb_graph.new_input(token_ids, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_probs, (-1, -1, -1), -1, True)
        self.kn_graph.customized([logits, token_ids, output_probs], tb_graph)
        self.kn_graph.register_task(tb_graph, "softmax_gather_sm100")

    def mtp_float_scatter_layer(
        self,
        src: DTensor,       # [batch, 1] float32
        dst: DTensor,       # [batch, num_slots] float32
        grid_dim: tuple,
        block_dim: tuple,
        batch_size: int,
        num_slots: int,
        slot_idx: int,
    ):
        """Copy single float value to specific slot in buffer (compile-time index)."""
        params = [batch_size, num_slots, slot_idx]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(src, (-1, -1, -1), -1, True)
        tb_graph.new_input(dst, (-1, -1, -1), -1, True)
        self.kn_graph.customized([src, dst], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_float_scatter", params)

    def prob_scatter_layer(
        self,
        prob: DTensor,           # [batch, 1] float32
        step_counter: DTensor,   # [batch] int32 (runtime step position)
        buffer: DTensor,         # [batch, max_positions] float32
        grid_dim: tuple,
        block_dim: tuple,
        max_positions: int,
    ):
        """Scatter current prob into per-position buffer at runtime step position."""
        params = [max_positions]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(prob, (-1, -1, -1), -1, True)
        tb_graph.new_input(step_counter, (-1, -1, -1), -1, True)
        tb_graph.new_input(buffer, (-1, -1, -1), -1, True)
        self.kn_graph.customized([prob, step_counter, buffer], tb_graph)
        self.kn_graph.register_task(tb_graph, "prob_scatter_sm100", params)

    def prob_extract_layer(
        self,
        buffer: DTensor,         # [batch, max_positions] float32
        offset: DTensor,         # [batch] int32 (runtime offset)
        output: DTensor,         # [batch, num_extract] float32
        grid_dim: tuple,
        block_dim: tuple,
        max_positions: int,
        num_extract: int,
    ):
        """Extract buffer[batch, offset+1..offset+num_extract] into contiguous output."""
        params = [max_positions, num_extract]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(buffer, (-1, -1, -1), -1, True)
        tb_graph.new_input(offset, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([buffer, offset, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "prob_extract_sm100", params)

    def mtp_verify_probabilistic_layer(
        self,
        draft_token_ids: DTensor,
        target_token_ids: DTensor,
        target_probs: DTensor,
        draft_probs: DTensor,
        seed: DTensor,
        accepted_count: DTensor,
        output_tokens: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        num_draft_tokens: int,
    ):
        """Probabilistic verification: accept if P_target > u * P_draft."""
        params = [num_draft_tokens]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(draft_token_ids, (-1, -1, -1), -1, True)
        tb_graph.new_input(target_token_ids, (-1, -1, -1), -1, True)
        tb_graph.new_input(target_probs, (-1, -1, -1), -1, True)
        tb_graph.new_input(draft_probs, (-1, -1, -1), -1, True)
        tb_graph.new_input(seed, (-1, -1, -1), -1, True)
        tb_graph.new_input(accepted_count, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_tokens, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [draft_token_ids, target_token_ids, target_probs, draft_probs,
             seed, accepted_count, output_tokens], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_verify_probabilistic", params)

    def mtp_verify_strict_layer(
        self,
        draft_token_ids: DTensor,
        target_token_ids: DTensor,
        accepted_count: DTensor,
        output_tokens: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        num_draft_tokens: int,
    ):
        params = [num_draft_tokens]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(draft_token_ids, (-1, -1, -1), -1, True)
        tb_graph.new_input(target_token_ids, (-1, -1, -1), -1, True)
        tb_graph.new_input(accepted_count, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_tokens, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [draft_token_ids, target_token_ids, accepted_count, output_tokens], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_verify_strict", params)

    def mtp_accept_commit_layer(
        self,
        accepted_count: DTensor,
        output_tokens: DTensor,
        current_position: DTensor,
        new_position: DTensor,
        final_output: DTensor,
        num_new_tokens: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
        num_draft_tokens: int,
    ):
        params = [num_draft_tokens]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(accepted_count, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(current_position, (-1, -1, -1), -1, True)
        tb_graph.new_input(new_position, (-1, -1, -1), -1, True)
        tb_graph.new_input(final_output, (-1, -1, -1), -1, True)
        tb_graph.new_input(num_new_tokens, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [accepted_count, output_tokens, current_position,
             new_position, final_output, num_new_tokens], tb_graph)
        self.kn_graph.register_task(tb_graph, "mtp_accept_commit", params)

    # === Eagle3 layers ===
    def copy_layer(
        self,
        input: DTensor,
        output: DTensor,
        grid_dim: tuple,
        block_dim: tuple,
    ):
        """Generic memcpy: dst[i,j] = src[i,j] for a 2D bf16 tensor.

        Used by Eagle3 to capture target's intermediate hidden states into
        dedicated aux buffers.
        """
        assert input.num_dims == 2
        assert output.num_dims == 2
        assert input.dim(0) == output.dim(0)
        assert input.dim(1) == output.dim(1)
        batch_size = input.dim(0)
        hidden_dim = input.dim(1)
        params = [batch_size, hidden_dim]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([input, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "copy", params)

    def concat_layer(
        self,
        inputs: list,      # list of N (batch, hidden_dim) DTensors
        output: DTensor,   # (batch, N * hidden_dim)
        grid_dim: tuple,
        block_dim: tuple,
    ):
        """Concatenate N (B,H) tensors along dim 1 into (B, N*H)."""
        n = len(inputs)
        assert n >= 1
        assert all(t.num_dims == 2 for t in inputs)
        assert output.num_dims == 2
        batch_size = inputs[0].dim(0)
        hidden_dim = inputs[0].dim(1)
        assert all(t.dim(0) == batch_size and t.dim(1) == hidden_dim
                   for t in inputs)
        assert output.dim(0) == batch_size
        assert output.dim(1) == n * hidden_dim
        params = [batch_size, hidden_dim, n]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for t in inputs:
            tb_graph.new_input(t, (-1, -1, -1), -1, True)
        tb_graph.new_input(output, (-1, -1, -1), -1, True)
        self.kn_graph.customized([*inputs, output], tb_graph)
        self.kn_graph.register_task(tb_graph, "concat", params)

    def eagle3_commit_layer(
        self,
        target_argmax: DTensor,     # (batch, 1) int64 — from argmax_reduce (= output_token DTensor)
        draft_tokens_new: DTensor,  # (batch, K) int64 — this iter's drafts (scatter output)
        accepted_count: DTensor,    # (batch, 1) int32 — from verify_strict (1st output)
        tokens_buffer: DTensor,     # (max_requests, max_seq_len) int64 — written in-place
        num_new_tokens: DTensor,    # (max_requests,) int32 — OUTPUT (= accept_count)
        drafts_prev: DTensor,       # (max_requests, K) int64 — attach_input cross-iter snapshot dst
        accept_hist: DTensor,       # (K+2,) int32 — debug: atomicAdd histogram of ac values
        grid_dim: tuple,
        block_dim: tuple,
        num_draft_tokens: int,      # K
        batch_size: int,            # mbt
        max_seq_len: int,
    ):
        params = [num_draft_tokens, batch_size, max_seq_len]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(target_argmax, (-1, -1, -1), -1, True)
        tb_graph.new_input(draft_tokens_new, (-1, -1, -1), -1, True)
        tb_graph.new_input(accepted_count, (-1, -1, -1), -1, True)
        tb_graph.new_input(tokens_buffer, (-1, -1, -1), -1, True)
        tb_graph.new_input(accept_hist, (-1, -1, -1), -1, True)
        tb_graph.new_input(num_new_tokens, (-1, -1, -1), -1, True)
        tb_graph.new_input(drafts_prev, (-1, -1, -1), -1, True)
        self.kn_graph.customized(
            [target_argmax, draft_tokens_new, accepted_count, tokens_buffer,
             accept_hist, num_new_tokens, drafts_prev],
            tb_graph)
        self.kn_graph.register_task(tb_graph, "eagle3_commit", params)

    def eagle3_d2t_remap_layer(
        self,
        hot_token: DTensor,      # (batch, 1) int64 — argmax over draft logits
        d2t_table: DTensor,      # (draft_vocab_real,) int64
        target_token: DTensor,   # (batch, 1) int64 — output
        grid_dim: tuple,
        block_dim: tuple,
        draft_vocab_real: int,   # = d2t_table.dim(0); argmax indices ≥ this come from
                                 # lm_head's padded rows and must be sentinel-mapped to 0
    ):
        assert hot_token.num_dims == 2
        assert d2t_table.num_dims == 1
        assert target_token.num_dims == 2
        assert hot_token.dim(0) == target_token.dim(0)
        batch_size = hot_token.dim(0)
        params = [batch_size, draft_vocab_real]
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(hot_token, (-1, -1, -1), -1, True)
        tb_graph.new_input(d2t_table, (-1, -1, -1), -1, True)
        tb_graph.new_input(target_token, (-1, -1, -1), -1, True)
        self.kn_graph.customized([hot_token, d2t_table, target_token], tb_graph)
        self.kn_graph.register_task(tb_graph, "eagle3_d2t_remap", params)

    def compile(
        self,
        *,
        deps_path=None,
        nvshmem_inc_path=None,
        nvshmem_lib_path=None,
        mpi_inc_path=None,
        mpi_lib_path=None,
        **kwargs,
    ):
        # superinfer: a world > 1 build needs nvshmem.h, libnvshmem_device.a, mpi.h and libmpi.so. An argument wins,
        # then MPK_NVSHMEM_INC / MPK_NVSHMEM_LIB / MPK_MPI_INC / MPK_MPI_LIB, then the nvidia-nvshmem wheel and
        # `mpicc --showme`, then 63af900's defaults (superinfer/mpk/adapters/mirage/compile_paths.py).
        if self.use_nvshmem:
            from superinfer.mpk.adapters.mirage.compile_paths import resolve

            found = resolve()
            nvshmem_inc_path = nvshmem_inc_path or found["nvshmem_inc_path"]
            nvshmem_lib_path = nvshmem_lib_path or found["nvshmem_lib_path"]
            mpi_inc_path = mpi_inc_path or found["mpi_inc_path"]
            mpi_lib_path = mpi_lib_path or found["mpi_lib_path"]
        if self._planning_only:
            raise ValueError("Cannot compile a task graph with meta tensor operands")
        assert not self._is_compiled

        logits_trace = kwargs.get("logits_trace")
        if logits_trace is not None:
            if self.world_size != 1 or logits_trace.ndim != 2 or logits_trace.dtype != torch.bfloat16:
                raise ValueError("logits capture requires a single-rank bf16 [output positions, vocab] tensor")
            self._model_tensors["__v41_diagnostic_logits"] = logits_trace

        target_trace = kwargs.get("target_logits_trace")
        if target_trace is not None:
            if logits_trace is not None or target_trace.ndim != 2 or target_trace.dtype != torch.bfloat16:
                raise ValueError("target capture requires a separate bf16 [absolute positions, local vocab] tensor")
            if "__v41_target_logits_source" not in self._model_tensors:
                raise ValueError("target capture requires the unfused target logits source")
            source = self._model_tensors["__v41_target_logits_source"]
            if (
                not target_trace.is_contiguous()
                or not source.is_contiguous()
                or source.dtype != torch.bfloat16
                or source.ndim != 2
                or target_trace.shape != (self.max_seq_length, source.shape[1])
                or target_trace.device != source.device
                or target_trace.numel() * 2 > 512 * 1024**2
            ):
                raise ValueError("target capture requires contiguous matching bf16 source/trace, full sequence and <=512 MiB/rank")
            self._model_tensors["__v41_target_logits_trace"] = target_trace
        accept_window = kwargs.get("accept_window")
        if accept_window is not None:
            if (
                target_trace is None
                or self.max_num_batched_requests != 1
                or getattr(self, "draft_rows", None) != 5
                or accept_window.shape != (256,)
                or accept_window.dtype != torch.int32
                or not accept_window.is_contiguous()
                or accept_window.device != target_trace.device
            ):
                raise ValueError("acceptance-window capture requires single-request k5 target capture and matching int32[256]")
            self._model_tensors["__v41_accept_window"] = accept_window
        output_dir = kwargs.get("output_dir", None)

        MIRAGE_ROOT, INCLUDE_PATH, DEPS_PATH = get_key_paths()
        if deps_path is not None:
            DEPS_PATH = os.fspath(deps_path)
        if self.mode == "online_notoken" or self.mode == "online" or self.mode == "multi_turn" or self.mode=="online_pinned":
            # We will init for multiple times so the output directory should be permanent
            tempdir = "./permanent_output_dir/"
        else:
            tempdir_obj = tempfile.TemporaryDirectory()
            tempdir = tempdir_obj.name
        os.makedirs(tempdir, exist_ok=True)
        draft_rows = getattr(self, "draft_rows", None)
        emit_args = {"task_local_rows": True} if draft_rows is not None else {}
        results = self.kn_graph.generate_task_graph(num_gpus=self.world_size, my_gpu_id=self.mpi_rank, **emit_args)
        row_code = ""
        if draft_rows is not None:
            if self.max_num_batched_requests != 1 or not _spec_decode_enabled(self):
                raise ValueError("draft rows: require single-request speculative decoding")
            graph = json.loads(results["json_file"])
            row_code = draft_rows_code(self.draft_row_tasks(graph), draft_rows, len(graph["all_tasks"]))
        # SuperInfer (MPK_PREFILL_SKIP): a caller's choice of task positions over this graph (wire.prefill_skip, set
        # as `prefill_skip`), compiled in as the bit table persistent_kernel.cuh's prefill_skipped reads
        choose = getattr(self, "prefill_skip", None)
        self.prefill_skip_tasks = choose(json.loads(results["json_file"])) if choose is not None else None
        skip_code = prefill_skip_code(self.prefill_skip_tasks) if self.prefill_skip_tasks else ""

        cuda_code_path = os.path.join(tempdir, "test.cu")
        so_path = os.path.join(tempdir, "test" + sysconfig.get_config_var("EXT_SUFFIX"))
        # check json file
        json_file_path = os.path.join(tempdir, "task_graph.json")
        # build if files are not exist
            
        with open(json_file_path, "w") as f:
            f.write(results["json_file"])
        hard_code = HARD_CODE
        if target_trace is not None:
            capture_init = """
  auto *target_trace = static_cast<uint16_t *>(global_model_tensors.at("__v41_target_logits_trace"));
  auto *target_source = static_cast<uint16_t const *>(global_model_tensors.at("__v41_target_logits_source"));
  auto *target_step = static_cast<int const *>(meta_tensors[0]);
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_target_logits_trace, &target_trace, sizeof(target_trace)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_target_logits_source, &target_source, sizeof(target_source)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_target_logits_step, &target_step, sizeof(target_step)));
"""
            hard_code = hard_code.replace("  Py_RETURN_NONE;", capture_init + "  Py_RETURN_NONE;", 1)
        if accept_window is not None:
            capture_init = """
  auto *accept_window = static_cast<int *>(global_model_tensors.at("__v41_accept_window"));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::v41_accept_window, &accept_window, sizeof(accept_window)));
"""
            hard_code = hard_code.replace("  Py_RETURN_NONE;", capture_init + "  Py_RETURN_NONE;", 1)
        with open(cuda_code_path, "w") as f:
            f.write(row_code + results["cuda_code"] + skip_code + hard_code)
            
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            shutil.copy(cuda_code_path, os.path.join(output_dir, f"test_rank{self.mpi_rank}.cu"))
            shutil.copy(json_file_path, os.path.join(output_dir, f"task_graph_rank{self.mpi_rank}.json"))
            so_output_path = os.path.join(output_dir, f"mpk_launcher_rank{self.mpi_rank}.cpython-{sys.version_info.major}{sys.version_info.minor}-x86_64-linux-gnu.so")

        cc = shutil.which("nvcc")
        if cc is None:
            raise RuntimeError(
                "nvcc not found. Please make sure you have installed CUDA."
            )
        # This function was renamed and made public in Python 3.10
        if hasattr(sysconfig, "get_default_scheme"):
            scheme = sysconfig.get_default_scheme()
        else:
            scheme = sysconfig._get_default_scheme()
        # 'posix_local' is a custom scheme on Debian. However, starting Python 3.10, the default install
        # path changes to include 'local'. This change is required to use triton with system-wide python.
        if scheme == "posix_local":
            scheme = "posix_prefix"
        py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]

        MIRAGE_HOME_PATH = MIRAGE_ROOT
        NVSHMEM_INC_PATH = nvshmem_inc_path if self.use_nvshmem else None
        NVSHMEM_LIB_PATH = nvshmem_lib_path if self.use_nvshmem else None
        MPI_INC_PATH = mpi_inc_path if self.use_nvshmem else None
        MPI_LIB_PATH = mpi_lib_path if self.use_nvshmem else None
        if self.use_nvshmem:
            for directory, filename, argument, env in (
                (NVSHMEM_INC_PATH, "nvshmem.h", "nvshmem_inc_path", "MPK_NVSHMEM_INC"),
                (NVSHMEM_LIB_PATH, "libnvshmem_device.a", "nvshmem_lib_path", "MPK_NVSHMEM_LIB"),
                (MPI_INC_PATH, "mpi.h", "mpi_inc_path", "MPK_MPI_INC"),
                (MPI_LIB_PATH, "libmpi.so", "mpi_lib_path", "MPK_MPI_LIB"),
            ):
                if directory is None or not os.path.isfile(os.path.join(directory, filename)):
                    raise RuntimeError(f"Cannot find {filename} in {directory}; set {env} or pass {argument} "
                                       "to compile()")

        cc_cmd = get_compile_command(
            mpk=self,
            target_cc=self.target_cc,
            cc=cc,
            file_name=cuda_code_path,
            py_include_dir=py_include_dir,
            mirage_home_path=MIRAGE_HOME_PATH,
            mirage_inc_path=INCLUDE_PATH,
            mirage_deps_path=DEPS_PATH,
            nvshmem_inc_path=NVSHMEM_INC_PATH,
            nvshmem_lib_path=NVSHMEM_LIB_PATH,
            mpi_inc_path=MPI_INC_PATH,
            mpi_lib_path=MPI_LIB_PATH,
            py_so_path=so_path,
            profiling=True if self.profiler_tensor is not None else False,
            use_nvshmem=self.use_nvshmem,
            num_workers=self.num_workers,
            num_local_schedulers=self.num_local_schedulers,
            num_remote_schedulers=self.num_remote_schedulers,
            use_cutlass_kernel=self.use_cutlass_kernel,
            test_mode=self.test_mode,
        )
        print("Compiling megakernel using the following command line:")
        if logits_trace is not None:
            cc_cmd += ["-DMPK_CAPTURE_LOGITS", f"-DMPK_CAPTURE_LOGITS_START={int(kwargs['logits_trace_start'])}",
                       f"-DMPK_CAPTURE_LOGITS_ROWS={logits_trace.shape[0]}",
                       f"-DMPK_CAPTURE_LOGITS_COLS={logits_trace.shape[1]}"]
        if target_trace is not None:
            cc_cmd += [
                "-DMPK_CAPTURE_TARGET_LOGITS",
                f"-DMPK_TARGET_LOGITS_ROWS={target_trace.shape[0]}",
                f"-DMPK_TARGET_LOGITS_COLS={target_trace.shape[1]}",
            ]
        if accept_window is not None:
            cc_cmd += ["-DMPK_CAPTURE_ACCEPT_WINDOW"]
        print(cc_cmd)
        subprocess.check_call(cc_cmd)
        
        # Copy .so to output_dir if specified
        if output_dir is not None:
            so_output_path = os.path.join(output_dir, f"mpk_launcher_rank{self.mpi_rank}.cpython-{sys.version_info.major}{sys.version_info.minor}-x86_64-linux-gnu.so")
            shutil.copy(so_path, so_output_path)
            print(f"Saved compiled kernel to: {so_output_path}")
            
            # Save kernel metadata for compatibility validation during load
            metadata_path = os.path.join(output_dir, f"kernel_metadata_rank{self.mpi_rank}.json")
            self._save_kernel_metadata(metadata_path)

        import importlib.util

        spec = importlib.util.spec_from_file_location("__mirage_launcher", so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.init_func = getattr(mod, "init_func")
        self.launch_func = getattr(mod, "launch_func")
        # SuperInfer: bound here too, not only in load_mpk_kernel, so a compiled kernel resets per request without
        # init_func (which allocates every workspace tensor again; wire.WiredKernel.generate)
        self.init_request_func = getattr(mod, "init_request_func")
        self.wait_func = getattr(mod, "wait_func")
        self.finalize_func = getattr(mod, "finalize_func")
        self.load_i32_acquire = getattr(mod, "load_i32_acquire")
        self.store_i32_release = getattr(mod, "store_i32_release")
        self.event_counters_func = getattr(mod, "event_counters_func", None)  # SuperInfer: the hang watchdog
        self.profile_func = getattr(mod, "profile_func", None)  # SuperInfer: MPK_PROFILE (wire.WiredKernel)
        print("Finished megakernel compilation...")

        _paged_kv_keys = []
        for _g in range(len(self.kv_groups)):
            _paged_kv_keys += [
                f"paged_kv_indptr_buffer_{_g}",
                f"paged_kv_indices_buffer_{_g}",
                f"paged_kv_last_page_len_buffer_{_g}",
                f"paged_kv_indices_snapshot_{_g}",
            ]
        expected_order = [
            "step",
            "tokens",
            "input_tokens",
            "output_tokens",
            "num_new_tokens",
            "prompt_lengths",
            "qo_indptr_buffer",
        ] + _paged_kv_keys
        pinned_extra_order=[
            "pinned_req_ready",
            "pinned_req_request_id",
            "pinned_req_prompt_len",
            "pinned_req_initial_step",
            "pinned_comp_ready",
            "pinned_comp_request_id",
            "pinned_comp_buffer_row",
            "pinned_comp_final_step",
            "pinned_shutdown",
            "pinned_step",
            "pinned_inbox_tokens",
            "pinned_rid_at_row",
        ]
        meta_tensors_ptr = []
        for key in expected_order:
            if key not in self.meta_tensors:
                if self.test_mode:
                    # In test mode, we can allow missing meta tensors and pass null pointer
                    meta_tensors_ptr.append(0)  
                else:
                  raise ValueError(f"Missing meta tensor: {key}")
            else:
              meta_tensors_ptr.append(self.meta_tensors[key].data_ptr())
        if self.mode=="online_pinned":
            for key in pinned_extra_order:
                meta_tensors_ptr.append(self.meta_tensors[key].data_ptr())
        if "kv_event_log" in self.meta_tensors:
            meta_tensors_ptr.append(self.meta_tensors["kv_event_log"].data_ptr())
        profiler_buffer_ptr = (
            self.profiler_tensor.data_ptr() if self.profiler_tensor is not None else 0
        )
        self.eos_token_id = kwargs.get("eos_token_id", self.eos_token_id)
        
        # Build model tensor name/pointer lists for runtime tensor lookup
        model_tensor_names = list(self._model_tensors.keys())
        model_tensor_ptrs = [t.data_ptr() for t in self._model_tensors.values()]
        
        self.init_func(
            meta_tensors_ptr,
            profiler_buffer_ptr,
            self.mpi_rank,
            self.num_workers,
            self.num_local_schedulers,
            self.num_remote_schedulers,
            self.max_seq_length,
            self.total_num_requests,
            self.eos_token_id,
            self.allocate_nvshmem_teams,
            model_tensor_names,
            model_tensor_ptrs,
            "",  # Empty JSON path = use __FILE__ based path during initial compile
            [g.block_size for g in self.kv_groups],
            [g.window_size for g in self.kv_groups],
        )

        self._is_compiled = True

        # self.call_func = getattr(mod, "call_func")

    def load_mpk_kernel(
        self,
        output_dir: str,
        **kwargs,
    ):
        """
        Load a pre-compiled MPK kernel from output_dir instead of recompiling.
        
        Args:
            output_dir: Directory containing the pre-compiled kernel files:
                       - mpk_launcher_rank{N}.cpython-*.so
                       - task_graph_rank{N}.json
        """
        assert not self._is_compiled, "Kernel is already compiled"
        
        # Find the compiled .so file
        so_pattern = f"mpk_launcher_rank{self.mpi_rank}.cpython-{sys.version_info.major}{sys.version_info.minor}-x86_64-linux-gnu.so"
        so_path = os.path.join(output_dir, so_pattern)
        
        if not os.path.exists(so_path):
            raise FileNotFoundError(
                f"Pre-compiled kernel not found at {so_path}. "
                f"Run compile(output_dir='{output_dir}') first to generate it."
            )
        
        json_path = os.path.join(output_dir, f"task_graph_rank{self.mpi_rank}.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"Task graph not found at {json_path}. "
                f"Run compile(output_dir='{output_dir}') first to generate it."
            )
        
        # Validate kernel compatibility if metadata exists
        metadata_path = os.path.join(output_dir, f"kernel_metadata_rank{self.mpi_rank}.json")
        skip_validation = kwargs.get("skip_validation", False)
        if os.path.exists(metadata_path) and not skip_validation:
            self._validate_kernel_compatibility(metadata_path)
            print(f"[load_mpk_kernel] Kernel compatibility check passed!")
        elif not skip_validation:
            print(f"[load_mpk_kernel] Warning: No kernel metadata found. Skipping validation.")
        
        print(f"[load_mpk_kernel] Loading launcher from: {so_path}")
        print(f"[load_mpk_kernel] Using task graph JSON: {json_path}")
        
        import importlib.util
        spec = importlib.util.spec_from_file_location("__mirage_launcher", so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.init_func = getattr(mod, "init_func")
        self.launch_func = getattr(mod, "launch_func")
        self.init_request_func = getattr(mod, "init_request_func")
        self.wait_func = getattr(mod, "wait_func")
        self.finalize_func = getattr(mod, "finalize_func")
        self.load_i32_acquire = getattr(mod, "load_i32_acquire")
        self.store_i32_release = getattr(mod, "store_i32_release")
        self.event_counters_func = getattr(mod, "event_counters_func", None)  # SuperInfer: the hang watchdog
        self.profile_func = getattr(mod, "profile_func", None)  # SuperInfer: MPK_PROFILE (wire.WiredKernel)
        
        # Prepare meta tensors
        meta_tensors = list()
        meta_tensors.append(self.meta_tensors["step"])
        meta_tensors.append(self.meta_tensors["tokens"])
        meta_tensors.append(self.meta_tensors["input_tokens"])
        meta_tensors.append(self.meta_tensors["output_tokens"])
        meta_tensors.append(self.meta_tensors["num_new_tokens"])
        meta_tensors.append(self.meta_tensors["prompt_lengths"])
        meta_tensors.append(self.meta_tensors["qo_indptr_buffer"])
        for _g in range(len(self.kv_groups)):
            meta_tensors.append(self.meta_tensors[f"paged_kv_indptr_buffer_{_g}"])
            meta_tensors.append(self.meta_tensors[f"paged_kv_indices_buffer_{_g}"])
            meta_tensors.append(self.meta_tensors[f"paged_kv_last_page_len_buffer_{_g}"])
            meta_tensors.append(self.meta_tensors[f"paged_kv_indices_snapshot_{_g}"])
        if self.mode == "online_pinned":
            meta_tensors.append(self.meta_tensors["pinned_req_ready"])
            meta_tensors.append(self.meta_tensors["pinned_req_request_id"])
            meta_tensors.append(self.meta_tensors["pinned_req_prompt_len"])
            meta_tensors.append(self.meta_tensors["pinned_req_initial_step"])
            meta_tensors.append(self.meta_tensors["pinned_comp_ready"])
            meta_tensors.append(self.meta_tensors["pinned_comp_request_id"])
            meta_tensors.append(self.meta_tensors["pinned_comp_buffer_row"])
            meta_tensors.append(self.meta_tensors["pinned_comp_final_step"])
            meta_tensors.append(self.meta_tensors["pinned_shutdown"])
            meta_tensors.append(self.meta_tensors["pinned_step"])
            meta_tensors.append(self.meta_tensors["pinned_inbox_tokens"])
            meta_tensors.append(self.meta_tensors["pinned_rid_at_row"])
        if "kv_event_log" in self.meta_tensors:
            meta_tensors.append(self.meta_tensors["kv_event_log"])
        meta_tensors_ptr = [tensor.data_ptr() for tensor in meta_tensors]
        profiler_buffer_ptr = (
            self.profiler_tensor.data_ptr() if self.profiler_tensor is not None else 0
        )
        
        self.eos_token_id = kwargs.get("eos_token_id", self.eos_token_id)
        
        # Build model tensor name/pointer lists for runtime tensor lookup
        model_tensor_names = list(self._model_tensors.keys())
        model_tensor_ptrs = [t.data_ptr() for t in self._model_tensors.values()]
        
        print(f"[load_mpk_kernel] Passing {len(model_tensor_names)} model tensors to kernel")
        
        self.init_func(
            meta_tensors_ptr,
            profiler_buffer_ptr,
            self.mpi_rank,
            self.num_workers,
            self.num_local_schedulers,
            self.num_remote_schedulers,
            self.max_seq_length,
            self.total_num_requests,
            self.eos_token_id,
            self.allocate_nvshmem_teams,
            model_tensor_names,
            model_tensor_ptrs,
            json_path,  # Pass the JSON path for kernel reuse
            [g.block_size for g in self.kv_groups],
            [g.window_size for g in self.kv_groups],
        )

        self._is_compiled = True

    def __call__(self, **kwargs):
        stream = kwargs.get("default_stream", None)
        if stream is None:
           stream = torch.cuda.current_stream()
        # Convert torch.cuda.Stream to raw pointer (integer) for the C launcher
        stream_ptr = 0
        if hasattr(stream, "cuda_stream"):
            try:
                stream_ptr = int(stream.cuda_stream)
            except Exception:
                try:
                    stream_ptr = int(stream.cuda_stream.value)
                except Exception as e:
                    raise ValueError(f"Invalid stream object: {stream} is of type {type(stream)}: {e}")
        elif isinstance(stream, int):
            stream_ptr = stream
        else:
            raise ValueError("Invalid stream object")
        self.launch_func(stream_ptr)
        # SuperInfer: the launch is asynchronous, so the profile is read by the caller after it synchronizes
        # (wire.WiredKernel, MPK_PROFILE=1; mpk_profile decodes it). The upstream exporter (profiler_persistent) read
        # the buffer here and was not copied.

    def __del__(self):
        if not self.__finalized__:
            self.finalize()

    def wait(self) -> None:
        """Block until both persistent GPU streams have exited."""
        self.wait_func()

    def finalize(self):
        assert not self.__finalized__
        if self._is_compiled:
            self.finalize_func()
        self.__finalized__ = True
