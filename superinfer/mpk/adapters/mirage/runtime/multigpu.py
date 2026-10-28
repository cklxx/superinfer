# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
"""
Multi-GPU collective communication implementation selection.

This module provides strategies and utilities for selecting the best implementation
of collective communication operations based on GPU architecture and hardware capabilities.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Tuple, Any, Dict
import warnings
import os

from . import cuda_utils
from .persistent_kernel import TBGraph, CyTBGraph


class GPUArchitecture:
    """GPU architecture types."""
    AMPERE = 80      # SM 80 (A100, etc.)
    HOPPER = 90      # SM 90 (H100, H200, GH200)
    BLACKWELL = 100  # SM 100 (B100, GB200)


class CollectiveCapabilities:
    """
    Stores hardware capabilities relevant to collective communication selection.
    """
    def __init__(self, num_devices: int, device_id: int = 0):
        self.num_devices = num_devices
        self.device_id = device_id
        self.target_cc = None
        self.peer_access_supported = False
        self.vmm_supported = False
        self.multicast_supported = False
        self.posix_handle_supported = False
        
        self._query_capabilities()
    
    def _query_capabilities(self):
        """Query GPU capabilities using cuda_utils."""
        # Query target compute capability
        (major_cc, minor_cc) = cuda_utils.queryComputeCapability(self.device_id)
        self.target_cc = major_cc * 10 + minor_cc

        # Query peer access support
        full_peer_access_supported = True
        for target_id in range(self.num_devices):
            if target_id == self.device_id:
                continue
            supported = cuda_utils.queryPeerAccessSupported(self.device_id, target_id)
            if not supported:
                full_peer_access_supported = False
                break
        self.peer_access_supported = full_peer_access_supported

        # Query virtual memory management
        self.vmm_supported = cuda_utils.queryVMMsupport(self.device_id)
        
        # Query multicast support
        self.multicast_supported = cuda_utils.queryMulticastSupport(self.device_id)
        
        # Query POSIX handle support
        self.posix_handle_supported = cuda_utils.queryHandleTypePosixFileDescriptorSupported(self.device_id)

collective_capabilities = None

def get_collective_capabilities(num_devices: int, device_id: int = 0) -> CollectiveCapabilities:
    """Get or create the CollectiveCapabilities instance."""
    global collective_capabilities
    if collective_capabilities is None:
        collective_capabilities = CollectiveCapabilities(num_devices, device_id)
    return collective_capabilities

def allocate_nvshmem_teams(mpk, num: int):
    # These outputs configure the external NVSHMEM library from the graph size;
    # they are not user configuration or environment-derived defaults.
    # superinfer: each tile task of an allreduce uses teams[task_offset], so the count is the widest allreduce's grid
    # over every registration. It was the last one's: a 1-tile argmax allreduce after the 40-tile ones left 1 team
    # for offsets 0..39, and the 4xH200 run hung after MPK INIT (2026-10-27).
    num = max(num, getattr(mpk, "allocate_nvshmem_teams", 0) or 0)
    os.environ["NVSHMEM_MAX_TEAMS"] = str(num + 6 + 32)
    os.environ["NVSHMEM_MAX_CTAS"] = "1"
    mpk.allocate_nvshmem_teams = num

# ============================================================================
# Strategy Pattern: Base Classes for Collective Implementations
# ============================================================================

class CollectiveStrategy(ABC):
    """Base class for all collective communication strategies."""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def register_tasks(self, mpk, tensors: List, grid_dim: Tuple, 
                      block_dim: Tuple, params: List[int]) -> None:
        """
        Register tasks to the kernel graph.
        
        Args:
            mpk: The persistent kernel instance
            tensors: List of tensors involved in the collective
            grid_dim: Grid dimensions for kernel launch
            block_dim: Block dimensions for kernel launch
            params: Additional parameters (typically [world_size, rank])
        """
        pass

    def __str__(self):
        return f"{self.__class__.__name__}({self.name})"


class AllReduceStrategy(CollectiveStrategy):
    """Base class for AllReduce implementations."""
    pass


class AllGatherStrategy(CollectiveStrategy):
    """Base class for AllGather implementations."""
    pass


class AllToAllStrategy(CollectiveStrategy):
    """Base class for AllToAll implementations."""
    pass


class BroadcastStrategy(CollectiveStrategy):
    """Base class for Broadcast implementations."""
    pass


class ReduceScatterStrategy(CollectiveStrategy):
    """Base class for ReduceScatter implementations."""
    pass


# ============================================================================
# Concrete AllReduce Implementations
# ============================================================================

class AllReduceStrategy_AllgatherReduce(AllReduceStrategy):
    """AllReduce using NVSHMEM allgather + local reduction."""
    
    def __init__(self):
        super().__init__("allgather + reduce")
    
    def register_tasks(self, mpk, tensors: Dict, grid_dim: Tuple,
                      block_dim: Tuple, params: List[int]) -> None:
        assert len(params) == 2, "params should contain [world_size, rank]"
        input_tensor = tensors.pop("input")
        output_tensor = tensors.pop("output")
        buffer_tensor = tensors.pop("buffer")
        if len(tensors) > 0:
            print(f"{self} Unused tensors: {tensors.keys()}")

        # Create allgather task
        allgather_tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        allgather_tb_graph.new_input(input_tensor, (1, -1, -1), -1, True)
        allgather_tb_graph.new_input(buffer_tensor, (2, -1, -1), -1, True)
        mpk.kn_graph.customized([input_tensor, buffer_tensor], allgather_tb_graph)
        mpk.kn_graph.register_task(allgather_tb_graph, "nvshmem_allgather_strided_put", params)
        
        # Create reduction task
        reduction_tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        reduction_tb_graph.new_input(input_tensor, (1, -1, -1), -1, True)
        reduction_tb_graph.new_input(buffer_tensor, (2, -1, -1), -1, True)
        reduction_tb_graph.new_input(output_tensor, (1, -1, -1), -1, True)
        mpk.kn_graph.customized([input_tensor, buffer_tensor, output_tensor], reduction_tb_graph)
        mpk.kn_graph.register_task(reduction_tb_graph, "reduction", params)


class AllReduceStrategy_NvshmemOneshot(AllReduceStrategy):
    """One-shot P2P allreduce (superinfer patch 0030): per tile, put to every peer's symmetric buffer with a signal,
    wait, sum locally (tasks/hopper/allreduce.cuh nvshmem_oneshot_allreduce). buffer: [tiles, world * rows * tile +
    32] bf16, the 32 trailing values each tile's uint64 signal."""

    def __init__(self):
        super().__init__("nvshmem_oneshot_allreduce")

    def register_tasks(self, mpk, tensors: Dict, grid_dim: Tuple,
                      block_dim: Tuple, params: List[int]) -> None:
        assert len(params) == 2, "params should contain [world_size, rank]"
        input_tensor = tensors.pop("input")
        output_tensor = tensors.pop("output")
        buffer_tensor = tensors.pop("buffer")
        # cap (patch 0051): the live row count, int32 (1,), present on every registration when the cap is on
        cap = tensors.pop("cap", None)
        assert not tensors, tensors.keys()
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_tensor, (1, -1, -1), -1, True)
        tb_graph.new_input(buffer_tensor, (0, -1, -1), -1, True)
        if cap is not None:
            tb_graph.new_input(cap, (-1, -1, -1), -1, True)
        tb_graph.new_input(output_tensor, (1, -1, -1), -1, True)
        mpk.kn_graph.customized([input_tensor, buffer_tensor, *([cap] if cap is not None else []), output_tensor],
                                tb_graph)
        mpk.kn_graph.register_task(tb_graph, "nvshmem_oneshot_allreduce", params)


class AllReduceStrategy_NvshmemOneshotHcPost(AllReduceStrategy):
    """The one-shot allreduce of an hc_post's x with that hc_post and the next site's pre_apply on each tile's
    columns (superinfer patch 0044, tasks/hopper/allreduce.cuh nvshmem_oneshot_allreduce_hc_post): no x stored.
    trunk and trunk_out are [rows * hc, hidden] views of the trunks, tiled as the partial; post, comb and pre whole;
    y [rows, hidden], the pre_apply's x, tiled as the partial."""

    def __init__(self):
        super().__init__("nvshmem_oneshot_allreduce_hc_post")

    def register_tasks(self, mpk, tensors: Dict, grid_dim: Tuple,
                      block_dim: Tuple, params: List[int]) -> None:
        assert len(params) == 2, "params should contain [world_size, rank]"
        # cap (patch 0051): the live row count, after the buffer, on every registration when the cap is on
        cap = tensors.pop("cap", None)
        order = ("input", "buffer", "trunk", "post", "comb", "pre", "trunk_out", "y")
        maps = ((1, -1, -1), (0, -1, -1), (1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (1, -1, -1),
                (1, -1, -1))
        assert sorted(tensors) == sorted(order), tensors.keys()
        keys = ["input", "buffer", *(["cap"] if cap is not None else []), "trunk", "post", "comb", "pre",
                "trunk_out", "y"]
        capmap = {**dict(zip(order, maps)), "cap": (-1, -1, -1)}
        if cap is not None:
            tensors["cap"] = cap
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for key in keys:
            tb_graph.new_input(tensors[key], capmap[key], -1, True)
        mpk.kn_graph.customized([tensors[key] for key in keys], tb_graph)
        mpk.kn_graph.register_task(tb_graph, "nvshmem_oneshot_allreduce_hc_post", params)


class AllReduceStrategy_NvshmemOneshotArgmaxStep(AllReduceStrategy):
    """The one-shot exchange of a DSpark Markov step's argmax slots with argmax_unpack, argmax_reduce and the next
    step's markov embed in its tail (superinfer patch 0048, tasks/hopper/allreduce.cuh nvshmem_oneshot_argmax_step):
    input the slots [rows, world * tasks * 8], buffer as the oneshot's, table the markov embed [vocab, dim] bf16
    whole; token [rows, 1] int64 and e [rows, dim] bf16 whole. params [world, rank, tasks per rank, chunk, embed]."""

    def __init__(self):
        super().__init__("nvshmem_oneshot_argmax_step")

    def register_tasks(self, mpk, tensors: Dict, grid_dim: Tuple,
                      block_dim: Tuple, params: List[int]) -> None:
        assert len(params) == 5, "params should contain [world_size, rank, tasks, chunk, embed]"
        order = ("input", "buffer", "table", "token", "e")
        maps = ((1, -1, -1), (0, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1))
        assert sorted(tensors) == sorted(order), tensors.keys()
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for key, input_map in zip(order, maps):
            tb_graph.new_input(tensors[key], input_map, -1, True)
        mpk.kn_graph.customized([tensors[key] for key in order], tb_graph)
        mpk.kn_graph.register_task(tb_graph, "nvshmem_oneshot_argmax_step", params)


class AllReduceStrategy_NvshmemOneshotArgmaxLanesStep(AllReduceStrategy):
    """One task for a target lm_head argmax's argmax_partial, argmax_pack, argmax_allreduce, argmax_unpack and
    argmax_reduce after the lm_head's tasks wrote their candidates' lanes into the logits (superinfer patch 0054,
    tasks/hopper/allreduce.cuh nvshmem_oneshot_argmax_lanes_step): logits bf16 [rows, tasks * chunk] whole; slots
    bf16 [rows, tasks * 8], the scratch the lanes are gathered into; buffer as the oneshot's; token [rows, 1]
    int64, the reduce's output. params [world, rank, tasks per rank, chunk]."""

    def __init__(self) -> None:
        super().__init__("nvshmem_oneshot_argmax_lanes_step")

    def register_tasks(self, mpk: Any, tensors: dict, grid_dim: tuple, block_dim: tuple, params: list[int]) -> None:
        assert len(params) == 4, "params should contain [world_size, rank, tasks, chunk]"
        order = ("logits", "slots", "buffer", "token")
        maps = ((-1, -1, -1), (-1, -1, -1), (0, -1, -1), (-1, -1, -1))
        assert sorted(tensors) == sorted(order), tensors.keys()
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for key, input_map in zip(order, maps, strict=True):
            tb_graph.new_input(tensors[key], input_map, -1, True)
        mpk.kn_graph.customized([tensors[key] for key in order], tb_graph)
        mpk.kn_graph.register_task(tb_graph, "nvshmem_oneshot_argmax_lanes_step", params)


class AllReduceStrategy_NvshmemTile(AllReduceStrategy):
    """AllReduce using NVSHMEM tile-based operations (for SM >= 90)."""
    
    def __init__(self):
        super().__init__("nvshmem_tile_allreduce")
    
    def register_tasks(self, mpk, tensors: Dict, grid_dim: Tuple,
                      block_dim: Tuple, params: List[int]) -> None:
        assert len(params) == 2, "params should contain [world_size, rank]"
        input_tensor = tensors.pop("input")
        output_tensor = tensors.pop("output")
        # if len(tensors) > 0:
        #     print(f"{self} Unused tensors: {tensors.keys()}")

        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        tb_graph.new_input(input_tensor, (1, -1, -1), -1, True)
        tb_graph.new_input(output_tensor, (1, -1, -1), -1, True)
        mpk.kn_graph.customized([input_tensor, output_tensor], tb_graph)
        mpk.kn_graph.register_task(tb_graph, "nvshmem_tile_allreduce", params)

        # We should set NVSHMEM_MAX_TEAMS environment variable
        allocate_nvshmem_teams(mpk, grid_dim[0] * grid_dim[1] * grid_dim[2])

# ============================================================================
# Concrete AllGather Implementations
# ============================================================================


# ============================================================================
# Concrete AllToAll Implementations
# ============================================================================


# ============================================================================
# Selection Functions
# ============================================================================

def auto_select_allreduce_implementation(
    num_gpus: int,
    device_id: int = 0,
) -> AllReduceStrategy:
    """
    Automatically select the best AllReduce implementation.
    
    Args:
        num_gpus: Number of GPUs involved in the collective
        device_id: GPU device ID to query capabilities
        
    Returns:
        An AllReduceStrategy instance ready to register tasks
    """
    capabilities = get_collective_capabilities(num_gpus, device_id)

    # For SM >= 90, prefer tile-based allreduce if available
    if capabilities.target_cc >= 90:
        if (capabilities.vmm_supported and capabilities.multicast_supported
            and capabilities.peer_access_supported):
            return AllReduceStrategy_NvshmemTile()

    # Default to allgather + reduction
    return AllReduceStrategy_AllgatherReduce()


def auto_select_allgather_implementation(
    num_gpus: int,
    device_id: int = 0,
) -> AllGatherStrategy:
    """
    Automatically select the best AllGather implementation.
    
    Args:
        num_gpus: Number of GPUs involved in the collective
        device_id: GPU device ID to query capabilities
        
    Returns:
        An AllGatherStrategy instance ready to register tasks
    """
    raise NotImplementedError("AllGather strategies are not yet implemented.")


def auto_select_broadcast_implementation(
    num_gpus: int,
    device_id: int = 0,
) -> BroadcastStrategy:
    """
    Automatically select the best Broadcast implementation.
    
    Args:
        num_gpus: Number of GPUs involved in the collective
        device_id: GPU device ID to query capabilities
        
    Returns:
        A BroadcastStrategy instance ready to register tasks
    """
    raise NotImplementedError("Broadcast strategies are not yet implemented.")


def auto_select_reduce_scatter_implementation(
    num_gpus: int,
    device_id: int = 0,
) -> ReduceScatterStrategy:
    """
    Automatically select the best ReduceScatter implementation.
    
    Args:
        num_gpus: Number of GPUs involved in the collective
        device_id: GPU device ID to query capabilities
        
    Returns:
        A ReduceScatterStrategy instance ready to register tasks
    """
    raise NotImplementedError("ReduceScatter strategies are not yet implemented.")