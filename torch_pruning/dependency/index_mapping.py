"""Index mapping utility functions for managing pruning indices between layers."""
import torch
from .. import _helpers, ops
from .node import Node
from . import constants
from . import shape_infer

def update_index_mapping(graph):
    """ Update all index mapping in a graph
    """       
    # update index mapping
    for module, node in graph.module2node.items():
        if node.type == ops.OPTYPE.CONCAT:
            update_concat_index_mapping(graph, node)
        if node.type == ops.OPTYPE.SPLIT:
            update_split_index_mapping(graph, node)
        if node.type == ops.OPTYPE.RESHAPE:
            update_reshape_index_mapping(graph, node)
        if node.type == ops.OPTYPE.UNBIND:
            update_unbind_index_mapping(graph, node)
        if node.type == ops.OPTYPE.EXPAND and torch.__version__ >= "1.8":
            update_expand_index_mapping(graph, node)
        if node.type == ops.OPTYPE.SLICE:
            update_slice_index_mapping(graph, node)
        if node.type == ops.OPTYPE.GLU:
            update_glu_index_mapping(graph, node)
        if node.type == ops.OPTYPE.ELEMENTWISE:
            update_shared_parameter_index_mapping(graph, node)


class _FlattenIndexMapping(object):
    def __init__(self, stride=1, reverse=False):
        self._stride = stride
        self.reverse = reverse

    def __call__(self, idxs: _helpers._HybridIndex):
        new_idxs = []
        
        if self.reverse == True:
            for i in idxs:
                new_idxs.append( _helpers._HybridIndex( idx = (i.idx // self._stride), root_idx=i.root_idx ) )
            new_idxs = list(set(new_idxs))
        else:
            for i in idxs:
                new_idxs.extend(
                    [ _helpers._HybridIndex(idx=k, root_idx=i.root_idx) for k in range(i.idx * self._stride, (i.idx + 1) * self._stride) ]  
                )
        return new_idxs


class _ConcatIndexMapping(object):
    def __init__(self, offset, reverse=False):
        self.offset = offset
        self.reverse = reverse

    def __call__(self, idxs: _helpers._HybridIndex):
        if self.reverse == True:
            new_idxs = [
                _helpers._HybridIndex(idx = i.idx - self.offset[0], root_idx=i.root_idx )
                for i in idxs
                if (i.idx >= self.offset[0] and i.idx < self.offset[1])
            ]
        else:
            new_idxs = [ _helpers._HybridIndex(idx=i.idx + self.offset[0], root_idx=i.root_idx) for i in idxs]
        return new_idxs

class _GLUIndexMapping(object):
    """GLU output channel j is computed from input channels j and j + half."""
    def __init__(self, half, reverse=False):
        self.half = half
        self.reverse = reverse

    def __call__(self, idxs: _helpers._HybridIndex):
        if self.reverse == True: # output -> input
            new_idxs = []
            for i in idxs:
                new_idxs.append(_helpers._HybridIndex(idx=i.idx, root_idx=i.root_idx))
                new_idxs.append(_helpers._HybridIndex(idx=i.idx + self.half, root_idx=i.root_idx))
        else: # input -> output
            new_idxs, seen = [], set()
            for i in idxs:
                j = i.idx % self.half
                if j not in seen:
                    seen.add(j)
                    new_idxs.append(_helpers._HybridIndex(idx=j, root_idx=i.root_idx))
        return new_idxs

class _SharedParameterIndexMapping(object):
    """A 1-D parameter of size D applied to G groups of channels, e.g. the (head_dim,) weight of a q/k RMSNorm
    shared by all heads: channel i of the activation uses entry i % D of the parameter."""
    def __init__(self, size, groups, reverse=False):
        self.size = size
        self.groups = groups
        self.reverse = reverse

    def __call__(self, idxs: _helpers._HybridIndex):
        if self.reverse == True: # parameter -> activation: entry d is used by channels d, d + D, ..., d + (G-1) * D
            return [_helpers._HybridIndex(idx=i.idx + g * self.size, root_idx=i.root_idx) for i in idxs for g in range(self.groups)]
        # activation -> parameter: entry d can be removed only if it is removed from all groups,
        # e.g. pruning whole heads keeps the weight, pruning the same head dim of every head removes one entry
        first, groups = {}, {}
        for i in idxs:
            if i.idx >= self.size * self.groups: # outside of the channels of this activation, e.g. query channels reaching the keys of a GQA
                continue
            d = i.idx % self.size
            first.setdefault(d, i)
            groups.setdefault(d, set()).add(i.idx // self.size)
        return [_helpers._HybridIndex(idx=d, root_idx=first[d].root_idx) for d in first if len(groups[d]) >= self.groups]

class _GQAIndexMapping(object):
    def __init__(self, repeat, head_dim, reverse=False):
        self.repeat = repeat
        self.reverse = reverse
        self.head_dim = head_dim

    def __call__(self, idxs: _helpers._HybridIndex):
        head_dim = self.head_dim
        repeat = self.repeat
        if self.reverse == True: 
            new_idxs = [ _helpers._HybridIndex(idx=( i.idx - i.idx // (head_dim * repeat) * head_dim * (repeat - 1) - i.idx//head_dim%repeat * head_dim ), root_idx=None) for i in idxs ]
        else:
            new_idxs = []
           
        return new_idxs

class _SliceIndexMapping(object):
    def __init__(self, dim, start, step, end, reverse=False):
        self.start = start
        self.step = step
        self.end = end
        self.reverse = reverse
        self.dim = dim
    
    def __call__(self, idxs: _helpers._HybridIndex):
        
        if self.reverse == True:
            new_idxs = [ _helpers._HybridIndex(idx=i.idx * self.step + self.start, root_idx=i.root_idx) for i in idxs]
        else:
            new_idxs = [ _helpers._HybridIndex(idx=(i.idx - self.start) // self.step, root_idx=i.root_idx) for i in idxs if (i.idx >= self.start and i.idx < self.end and (i.idx-self.start)%self.step==0) ]
        return new_idxs

class _SplitIndexMapping(object):
    def __init__(self, offset, reverse=False):
        self.offset = offset
        self.reverse = reverse

    def __call__(self, idxs: _helpers._HybridIndex):
        if self.reverse == True:
            new_idxs = [ _helpers._HybridIndex(idx=i.idx + self.offset[0], root_idx=i.root_idx) for i in idxs]
        else:
            new_idxs = [
                _helpers._HybridIndex(idx = i.idx - self.offset[0], root_idx=i.root_idx)
                for i in idxs
                if (i.idx >= self.offset[0] and i.idx < self.offset[1])
            ]
        return new_idxs


def update_slice_index_mapping(graph, slice_node: Node):
    """Update index mapping for slice operations."""
    if slice_node.type != ops.OPTYPE.SLICE:
        return
    grad_fn = slice_node.grad_fn
    if hasattr(grad_fn, '_saved_self_sym_sizes'):
        ndim = len(grad_fn._saved_self_sym_sizes)
        dim = _helpers.normalize_saved_dim(grad_fn._saved_dim, ndim) # e.g. torch.narrow(x, -1, ...)
        if ndim==4 and dim != 1 and dim<constants.MAX_VALID_DIM:
            return
        elif ndim==3 and dim != 2 and dim<constants.MAX_VALID_DIM:
            return
        # A positive dim 1 is the channel dim for NCHW activations, but a spatial dim for
        # channel-last (NHWC) tensors such as Swin's [B, H, W, C] patch merging, whose
        # input_feature[:, 0::2, 0::2, :] slices height/width and must not remap channels (#490).
        # The rank check above admits dim 1 on faith; disambiguate it by the channel count of the
        # tensor being sliced. The slice has no channels of its own, so this resolves to its
        # producer (e.g. the chunk of a split). A spatial slice of a channel-last tensor slices a
        # dim of another size and remaps nothing; a real channel slice, e.g. x[:, k:] in ReXNet or
        # DPN, slices exactly these channels and keeps its mapping.
        if ndim == 4 and dim == 1:
            in_channels = shape_infer.infer_out_channels_recursively(graph, slice_node, recursive_depth=[0])
            if in_channels is not None and int(grad_fn._saved_self_sym_sizes[dim]) != in_channels:
                return

    start, step, end, dim = slice_node.module.start, slice_node.module.step, slice_node.module.end, slice_node.module.dim
    for node in slice_node.inputs:
        for dep in slice_node.dependencies:
            if dep.target == node:
                dep.index_mapping[0] = _SliceIndexMapping(
                    dim=dim, start=start, end=end, step=step, reverse=True
                )
        for dep in node.dependencies:
            if dep.target == slice_node:
                dep.index_mapping[0] = _SliceIndexMapping(
                    dim=dim, start=start, end=end, step=step, reverse=False
                )

def update_flatten_index_mapping(graph, fc_node: Node):
    """Update index mapping for flatten operations."""
    if fc_node.type != ops.OPTYPE.LINEAR:
        return
    fc_in_features = fc_node.module.in_features
    feature_channels = 0
    for n in fc_node.inputs:
        recursive_depth = [0]
        feature_channels = shape_infer._infer_out_channels_recursively(graph, n, recursive_depth)
        if feature_channels is not None:
            break
                
    if feature_channels is None:  # the first layer: https://github.com/VainF/Torch-Pruning/issues/21
        return
    stride = fc_in_features // feature_channels
    if stride > 1 and fc_in_features % feature_channels == 0:
        for in_node in fc_node.inputs:
            for dep in fc_node.dependencies:
                if dep.target == in_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=stride, reverse=True
                    )
            for dep in in_node.dependencies:
                if dep.target == fc_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=stride, reverse=False
                    )

def update_reshape_index_mapping(graph, reshape_node: Node):
    
    # Only Supports 2D/4D tensors
    # TODO: Better support for reshape/view/flatten
    if hasattr(reshape_node.grad_fn, '_saved_self_sizes'): 
        size = reshape_node.grad_fn._saved_self_sizes
        if (len(size)!=1 and len(size)!=4):
            return
    else: # legacy version
        if not graph._2d_4d:
            return 

    out_channels = None
    for n in reshape_node.outputs:
        recursive_depth = [0]
        out_channels = shape_infer.infer_in_channels_recursively(graph, n, recursive_depth)
        if recursive_depth[0] > constants.MAX_RECURSION_DEPTH:
            return
        if out_channels is not None:  # =0 if there is a residual connection to model inputs
            break
    
    in_channels = None
    for n in reshape_node.inputs:
        recursive_depth = [0]
        in_channels = shape_infer.infer_out_channels_recursively(graph, n, recursive_depth)
        if recursive_depth[0] > constants.MAX_RECURSION_DEPTH:
            return
        if in_channels is not None:  # =0 if there is a residual connection to model inputs
            break
    
    if out_channels is None or in_channels is None: return
    if out_channels==in_channels: return
    
    if hasattr(reshape_node.grad_fn, '_saved_self_sizes'):
        if len(size)==4 and size[1]*size[2]*size[3]!=out_channels:
            return
    
    # Flatten
    if out_channels > in_channels:
         for in_node in reshape_node.inputs:
            for dep in reshape_node.dependencies:
                if dep.target == in_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=out_channels // in_channels, reverse=True
                    )
            for dep in in_node.dependencies:
                if dep.target == reshape_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=out_channels // in_channels, reverse=False
                    )
    else: # 1D -> 2D
        for out_node in reshape_node.outputs:
            for dep in reshape_node.dependencies:
                if dep.target == out_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=in_channels // out_channels, reverse=True
                    )
            for dep in out_node.dependencies:
                if dep.target == reshape_node:
                    dep.index_mapping[0] = _FlattenIndexMapping(
                        stride=in_channels // out_channels, reverse=False
                    )
        
def update_concat_index_mapping(graph, cat_node: Node):
    if cat_node.type != ops.OPTYPE.CONCAT:
        return
        
    if hasattr(cat_node.grad_fn, '_saved_dim'):
        out_shape = _helpers.grad_fn_output_shape(cat_node.grad_fn)
        if not shape_infer.acts_on_feature_dim(cat_node.grad_fn._saved_dim, len(out_shape) if out_shape is not None else None):
            return

    if cat_node.module.concat_sizes is not None:
        chs = cat_node.module.concat_sizes
    else:
        chs = []
        for n in cat_node.inputs:
            chs.append(shape_infer.infer_channels_between(graph, n, cat_node))
        cat_node.module.concat_sizes = chs

    out_size = shape_infer.infer_in_channels_recursively(graph, cat_node, recursive_depth=[0])
    if out_size is not None:
        if out_size != sum(chs):
            return # the concat was applied on a different dimension than the feature dimension

    offsets = [0]
    for ch in chs:
        if ch is None: 
            return
        offsets.append(offsets[-1] + ch)
    cat_node.module.offsets = offsets

    # no transform if the concat dim is different from the feature dim
    # TODO: make the index mapping more flexible
    addressed_dep = []
    for i, in_node in enumerate(cat_node.inputs):
        for dep in cat_node.dependencies:
            if any((dep is d) for d in addressed_dep): continue
            if dep.target == in_node:
                if cat_node.enable_index_mapping:
                    dep.index_mapping[1] = _ConcatIndexMapping(
                        offset=offsets[i: i + 2], reverse=True
                    )
                    addressed_dep.append(dep)
                    break
                    
    addressed_dep = []
    for i, in_node in enumerate(cat_node.inputs):
        for dep in in_node.dependencies:
            if any((dep is d) for d in addressed_dep): continue
            if dep.target == cat_node:
                if cat_node.enable_index_mapping:
                    dep.index_mapping[1] = _ConcatIndexMapping(
                        offset=offsets[i: i + 2], reverse=False
                    )
                    addressed_dep.append(dep)
                    break

def update_split_index_mapping(graph, split_node: Node):
    if split_node.type != ops.OPTYPE.SPLIT:
        return

    if hasattr(split_node.grad_fn, '_saved_dim'): # this only works for Pytorch>=1.12
        # There a issue in some pytorch version, where the _saved_dim is an uninitialized value like 118745347895359
        # So we need to check if the _saved_dim is a valid value (<len(_saved_self_sym_sizes) or a nominal value like 20)
        if hasattr(split_node.grad_fn, '_saved_self_sym_sizes'):
            if not shape_infer.acts_on_feature_dim(split_node.grad_fn._saved_dim, len(split_node.grad_fn._saved_self_sym_sizes)):
                return
        else:
            if split_node.grad_fn._saved_dim>=0 and split_node.grad_fn._saved_dim != 1:
                return 

    offsets = split_node.module.offsets

    if offsets is None:
        return
    addressed_dep = []
    for k, out_node in enumerate(split_node.outputs):
        i = split_node.output_nr(k) # the chunk consumed by this output edge
        for dep in split_node.dependencies:
            if any((dep is d) for d in addressed_dep): continue
            if dep.target == out_node:
                if split_node.enable_index_mapping:
                    dep.index_mapping[0] = (_SplitIndexMapping(
                        offset=offsets[i: i + 2], reverse=False
                    ))
                    addressed_dep.append(dep)
                    break
    
    addressed_dep = []
    for k, out_node in enumerate(split_node.outputs):
        i = split_node.output_nr(k)
        for dep in out_node.dependencies:
            if dep.target == split_node:
                if any((dep is d) for d in addressed_dep): continue
                if split_node.enable_index_mapping:
                    dep.index_mapping[0] = (_SplitIndexMapping(
                        offset=offsets[i: i + 2], reverse=True
                    ))
                    addressed_dep.append(dep)
                    break

def update_unbind_index_mapping(graph, unbind_node: Node):
    if unbind_node.type != ops.OPTYPE.UNBIND:
        return

    out_shape = _helpers.grad_fn_output_shape(unbind_node.grad_fn)
    if hasattr(unbind_node.grad_fn, '_saved_dim'): # this only works for Pytorch>=1.12
        ndim = len(out_shape) + 1 if out_shape is not None else None
        if _helpers.normalize_saved_dim(unbind_node.grad_fn._saved_dim, ndim) != 0:
            return

    # The number of tensors returned by torch.unbind. len(unbind_node.outputs) counts the downstream ops instead,
    # which is larger when a tensor is consumed several times, e.g. q by both the pow and the mul of a RMSNorm (#524).
    num_chunks = _helpers.grad_fn_num_outputs(unbind_node.grad_fn)
    if num_chunks is None:
        recorded = [nr for nr in unbind_node.output_nrs if nr is not None]
        num_chunks = max(recorded) + 1 if recorded else len(unbind_node.outputs)

    for input_node in unbind_node.inputs:
        input_dims = shape_infer.infer_out_channels_recursively(graph, input_node, [0])
        if input_dims is not None:
            break
    if input_dims is None: return
    unbind_node.module.offsets = [i*input_dims//num_chunks for i in range(num_chunks+1)]

    offsets = unbind_node.module.offsets
    if offsets is None:
        return
    addressed_dep = []
    for k, out_node in enumerate(unbind_node.outputs):
        i = unbind_node.output_nr(k) # the chunk consumed by this output edge
        for dep in unbind_node.dependencies:
            if any((dep is d) for d in addressed_dep): continue
            if dep.target == out_node:
                if unbind_node.enable_index_mapping:
                    dep.index_mapping[0] = (_SplitIndexMapping(
                        offset=offsets[i: i + 2], reverse=False
                    ))
                    addressed_dep.append(dep)
                    break
    
    addressed_dep = []
    for k, out_node in enumerate(unbind_node.outputs):
        i = unbind_node.output_nr(k)
        for dep in out_node.dependencies:
            if dep.target == unbind_node:
                if any((dep is d) for d in addressed_dep): continue
                if unbind_node.enable_index_mapping:
                    dep.index_mapping[0] = (_SplitIndexMapping(
                        offset=offsets[i: i + 2], reverse=True
                    ))
                    addressed_dep.append(dep)
                    break

def update_expand_index_mapping(graph, node: Node):
    out_channels = None
    for n in node.outputs:
        recursive_depth = [0]
        out_channels = shape_infer.infer_in_channels_recursively(graph, n, recursive_depth)
        if recursive_depth[0] > constants.MAX_RECURSION_DEPTH:
            return
        if out_channels is not None:  # =0 if there is a residual connection to model inputs
            break
    if not hasattr(node.grad_fn, '_saved_self_sym_sizes'):
        #warnings.warn("Expand operation detected but the shape information is not available")
        return 

    # for Huggingface GQA only, will support more expand operations in the future
    if len(node.grad_fn._saved_self_sym_sizes) == 5:
        batch, num_key_value_heads, n_rep, slen, head_dim = node.grad_fn._saved_self_sym_sizes
        in_channels = num_key_value_heads * n_rep * head_dim
        if out_channels is None or in_channels is None: return
        repeat = out_channels // in_channels
        addressed_dep = []

        for i, in_node in enumerate(node.inputs):
            for dep in node.dependencies:
                if any((dep is d) for d in addressed_dep): continue
                if dep.target == in_node:
                    if node.enable_index_mapping:
                        dep.index_mapping[0] = (_GQAIndexMapping(repeat=repeat, reverse=True, head_dim=head_dim))
                        addressed_dep.append(dep)
                        break
        
        addressed_dep = []
        for i, in_node in enumerate(node.inputs):
            for dep in in_node.dependencies:
                if dep.target == node:
                    if any((dep is d) for d in addressed_dep): continue
                    if node.enable_index_mapping:
                        dep.index_mapping[0] = (_GQAIndexMapping(repeat=repeat, reverse=False, head_dim=head_dim))
                        addressed_dep.append(dep)
                        break

def update_glu_index_mapping(graph, glu_node: Node):
    """nn.GLU / F.glu along the feature dim: pruning output channel j removes input channels j and j + C/2 (#366)."""
    if glu_node.type != ops.OPTYPE.GLU:
        return
    half = glu_node.module.half # None if the GLU is not applied to the feature dim
    if half is None:
        return
    for input_node in glu_node.inputs:
        in_channels = shape_infer.infer_out_channels_recursively(graph, input_node, [0])
        if in_channels is not None and in_channels != 2 * half:
            return
    for in_node in glu_node.inputs:
        for dep in glu_node.dependencies:
            if dep.target == in_node:
                dep.index_mapping[0] = _GLUIndexMapping(half=half, reverse=True)
        for dep in in_node.dependencies:
            if dep.target == glu_node:
                dep.index_mapping[0] = _GLUIndexMapping(half=half, reverse=False)

def update_shared_parameter_index_mapping(graph, node: Node):
    """Map the channels of an element-wise op to a 1-D parameter that is shared by several groups of channels,
    e.g. ``q_norm.weight`` of shape (head_dim,) times queries of shape (B, H, N, head_dim) (#524)."""
    if len(node.inputs) < 2:
        return
    out_shape = _helpers.grad_fn_output_shape(node.grad_fn)
    for k, param_node in enumerate(node.inputs):
        if param_node.type != ops.OPTYPE.PARAMETER or param_node.module.dim() != 1:
            continue
        # the parameter must be broadcast against the last dim of a tensor with extra feature dims (checked on the traced shapes)
        in_shape = node.input_shapes[k] if k < len(node.input_shapes) else None
        if in_shape is None or out_shape is None or len(in_shape) != 1 or len(out_shape) < 4 or out_shape[-1] != in_shape[0]:
            continue
        size = param_node.module.shape[0]
        channels = None
        for j, other in enumerate(node.inputs):
            if j != k:
                channels = shape_infer.infer_out_channels_recursively(graph, other, [0])
                if channels is not None:
                    break
        if channels is None or channels <= size or channels % size != 0:
            continue
        groups = channels // size
        for dep in node.dependencies:
            if dep.target == param_node:
                dep.index_mapping[0] = _SharedParameterIndexMapping(size=size, groups=groups, reverse=False)
        for dep in param_node.dependencies:
            if dep.target == node:
                dep.index_mapping[0] = _SharedParameterIndexMapping(size=size, groups=groups, reverse=True)
