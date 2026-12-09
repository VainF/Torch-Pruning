import torch.nn as nn
from enum import IntEnum
from ._helpers import normalize_saved_dim

class DummyMHA(nn.Module):
    def __init__(self):
        super(DummyMHA, self).__init__()


class _CustomizedOp(nn.Module):
    def __init__(self, op_class):
        self.op_cls = op_class

    def __repr__(self):
        return "CustomizedOp({})".format(str(self.op_cls))
    

class _ConcatOp(nn.Module):
    def __init__(self, id):
        super(_ConcatOp, self).__init__()
        self.offsets = None
        self.concat_sizes = None
        self.id = id

    def __repr__(self):
        return "_ConcatOp_{}({})".format(self.id, self.offsets)


class _SplitOp(nn.Module):
    def __init__(self, id):
        super(_SplitOp, self).__init__()
        self.offsets = None
        self.split_sizes = None  
        self.id = id

    def __repr__(self):
        return "_SplitOp_{}({})".format(self.id,self.offsets)


class _UnbindOp(nn.Module):
    def __init__(self, id):
        super(_UnbindOp, self).__init__()
        self.offsets = None
        self.split_sizes = None  
        self.id = id

    def __repr__(self):
        return "_UnbindOp_{}({})".format(self.id,self.offsets)
    
class _ReshapeOp(nn.Module):
    def __init__(self, id):
        super(_ReshapeOp, self).__init__()
        self.id = id
    def __repr__(self):
        return "_Reshape_{}()".format(self.id)

class _SliceOp(nn.Module):
    def __init__(self, id, grad_fn):
        super(_SliceOp, self).__init__()
        self.grad_fn = grad_fn
        self.id = id
        self.start = grad_fn._saved_start
        self.end = grad_fn._saved_end
        self.step = grad_fn._saved_step
        sizes = getattr(grad_fn, '_saved_self_sym_sizes', None)
        self.dim = normalize_saved_dim(grad_fn._saved_dim, len(sizes) if sizes is not None else None)

    def __repr__(self):
        return "_Slice_{}()".format(self.id)

class _OutputOp(nn.Module):
    def __init__(self, id, shape=None):
        super(_OutputOp, self).__init__()
        self.id = id
        self.shape = list(shape)

    def __repr__(self):
        return "_OutputOp_{}({})".format(self.id, self.shape if self.shape is not None else "None")

class _GLUOp(nn.Module):
    """nn.GLU / F.glu: splits its input in two halves a, b along `dim` and returns a * sigmoid(b)."""
    def __init__(self, id, dim=None):
        super(_GLUOp, self).__init__()
        self.id = id
        self.dim = dim
        self.half = None # the number of output channels if the GLU is applied to the feature dim, else None

    def __repr__(self):
        return "_GLUOp_{}(dim={})".format(self.id, self.dim)

class _ElementWiseOp(nn.Module):
    def __init__(self, id, grad_fn):
        super(_ElementWiseOp, self).__init__()
        self._grad_fn = grad_fn
        self.id = id
    def __repr__(self):
        return "_ElementWiseOp_{}({})".format(self.id, self._grad_fn)

class _ExpandOp(nn.Module):
    def __init__(self, id):
        super(_ExpandOp, self).__init__()
        self.id = id

    def __repr__(self):
        return "_ExpandOp_{}()".format(self.id)


class DummyPruner(object):
    def __call__(self, layer, *args, **kargs):
        return layer

    def prune_out_channels(self, layer, idxs):
        return layer

    prune_in_channels = prune_out_channels

    def get_out_channels(self, layer):
        return None

    def get_in_channels(self, layer):
        return None

    def get_in_channel_groups(self, layer):
        return 1
    
    def get_out_channel_groups(self, layer):
        return 1


class UnbindPruner(DummyPruner):
    pass 

class ExpandPruner(DummyPruner):
    pass

class OutputPruner(DummyPruner):
    def prune_out_channels(self, layer, idxs):
        if layer.shape is None:
            return
        layer.shape[1] -= len(idxs)
    prune_in_channels = prune_out_channels

    def get_in_channels(self, layer):
        if layer.shape is None or len(layer.shape)==0:
            return None
        elif len(layer.shape) == 1:
            return layer.shape[0]
        else:
            return layer.shape[1]
    
    get_out_channels = get_in_channels

class ConcatPruner(DummyPruner):
    def prune_out_channels(self, layer, idxs):
        if layer.concat_sizes is None:
            return
        new_concat_sizes = layer.concat_sizes.copy()
        concat_sizes = layer.concat_sizes
        offsets = [0]
        for i in range(len(concat_sizes)):
            offsets.append(offsets[i] + concat_sizes[i])
        for idx in idxs: # find the ID of the concat
            for i in range(len(offsets)-1):
                if idx >= offsets[i] and idx < offsets[i+1]:
                    concat_sizes[i] -= 1
                    break
            new_concat_sizes[i]-=1
        layer.concat_sizes = new_concat_sizes
        offsets = [0]
        for i in range(len(new_concat_sizes)):
            offsets.append(offsets[i] + new_concat_sizes[i])
        self.offsets = offsets

    prune_in_channels = prune_out_channels


class SlicePruner(DummyPruner):
    def prune_out_channels(self, layer, idxs):
        if layer.grad_fn is None:
            return
        offset_start = 0
        offset_end = 0
        for i in idxs:
            if i < layer.start:
                offset_start += 1
                offset_end += 1
            elif i >= layer.start and i < layer.end:
                offset_end += layer.step
        layer.start -= offset_start
        layer.end -= offset_end        
    
    prune_in_channels = prune_out_channels

class SplitPruner(DummyPruner):
    def prune_out_channels(self, layer, idxs):
        if layer.split_sizes is None:
            return
        new_split_sizes = layer.split_sizes.copy()
        split_sizes = layer.split_sizes
        #offsets = layer.offsets
        # accumulate split_sizes
        offsets = [0]
        for i in range(len(split_sizes)):
            offsets.append(offsets[i] + split_sizes[i])
        for idx in idxs: # find the ID of the split
            for i in range(len(offsets)-1):
                if idx >= offsets[i] and idx < offsets[i+1]:
                    split_sizes[i] -= 1
                    break
            new_split_sizes[i]-=1
        layer.split_sizes = new_split_sizes
        offsets = [0]
        for i in range(len(new_split_sizes)):
            offsets.append(offsets[i] + new_split_sizes[i])
        layer.offsets = offsets

    prune_in_channels = prune_out_channels
        
    
class ReshapePruner(DummyPruner):
    pass

class ElementWisePruner(DummyPruner):
    pass

class GLUPruner(DummyPruner):
    """The channels of a GLU along the feature dim: C inputs, C/2 outputs. Pruning indices are output channels."""
    def prune_out_channels(self, layer, idxs):
        if layer.half is not None:
            layer.half -= len(set(idxs))
        return layer

    prune_in_channels = prune_out_channels

    def get_out_channels(self, layer):
        return layer.half

    def get_in_channels(self, layer):
        return None if layer.half is None else 2 * layer.half

class CustomizedPruner(DummyPruner):
    pass


# Standard Modules
TORCH_CONV = nn.modules.conv._ConvNd
TORCH_BATCHNORM = nn.modules.batchnorm._BatchNorm
TORCH_LAYERNORM = nn.modules.normalization.LayerNorm
TORCH_GROUPNORM = nn.GroupNorm
TORCH_INSTANCENORM = nn.modules.instancenorm._InstanceNorm
TORCH_PRELU = nn.PReLU
TORCH_LINEAR = nn.Linear
TORCH_EMBED = nn.Embedding
TORCH_PARAMETER = nn.Parameter
TORCH_LSTM = nn.LSTM
try:
    TORCH_MHA = nn.MultiheadAttention
except:
    TORCH_MHA = DummyMHA  # for pytorch w/o MultiHeadAttention
TORCH_OTHERS = None


class OPTYPE(IntEnum):
    CONV = 0
    BN = 1
    LINEAR = 2
    PRELU = 3
    DEPTHWISE_CONV = 4
    CONCAT = 5  # torch.cat
    SPLIT = 6  # torch.split
    CUSTOMIZED = 7  # customized module
    ELEMENTWISE = 8  # element-wise add, sub, etc.
    LN = 9  # nn.LayerNorm
    EMBED = 10  # nn.Embedding
    PARAMETER = 11  # nn.Parameter
    MHA = 12
    LSTM = 13
    RESHAPE = 14
    GN = 15  # nn.GroupNorm
    IN = 16  # nn.InstanceNorm
    UNBIND = 17
    EXPAND = 18
    SLICE = 19
    OUTPUT = 20 # output of the model, not a module
    GLU = 21 # nn.GLU / F.glu


def module2type(module):
    if isinstance(module, TORCH_CONV):
        if module.groups == module.out_channels and module.out_channels > 1:
            return OPTYPE.DEPTHWISE_CONV
        else:
            return OPTYPE.CONV
    elif isinstance(module, TORCH_BATCHNORM):
        return OPTYPE.BN
    elif isinstance(module, TORCH_PRELU):
        return OPTYPE.PRELU
    elif isinstance(module, TORCH_LINEAR):
        return OPTYPE.LINEAR
    elif isinstance(module, _ConcatOp):
        return OPTYPE.CONCAT
    elif isinstance(module, _SplitOp):
        return OPTYPE.SPLIT
    elif isinstance(module, TORCH_LAYERNORM):
        return OPTYPE.LN
    elif isinstance(module, TORCH_EMBED):
        return OPTYPE.EMBED
    elif isinstance(module, _CustomizedOp):
        return OPTYPE.CUSTOMIZED
    elif isinstance(module, nn.Parameter):
        return OPTYPE.PARAMETER
    elif isinstance(module, TORCH_MHA):
        return OPTYPE.MHA
    elif isinstance(module, TORCH_LSTM):
        return OPTYPE.LSTM
    elif isinstance(module, TORCH_GROUPNORM):
        return OPTYPE.GN
    elif isinstance(module, TORCH_INSTANCENORM):
        return OPTYPE.IN
    elif isinstance(module, _ReshapeOp):
        return OPTYPE.RESHAPE
    elif isinstance(module, _UnbindOp):
        return OPTYPE.UNBIND
    elif isinstance(module, _ExpandOp):
        return OPTYPE.EXPAND
    elif isinstance(module, _SliceOp):
        return OPTYPE.SLICE
    elif isinstance(module, _OutputOp):
        return OPTYPE.OUTPUT
    elif isinstance(module, _GLUOp):
        return OPTYPE.GLU
    else:
        return OPTYPE.ELEMENTWISE


def type2class(op_type):
    if op_type == OPTYPE.CONV or op_type==OPTYPE.DEPTHWISE_CONV:
        return TORCH_CONV
    elif op_type == OPTYPE.BN:
        return TORCH_BATCHNORM
    elif op_type == OPTYPE.PRELU:
        return TORCH_PRELU
    elif op_type == OPTYPE.LINEAR:
        return TORCH_LINEAR
    elif op_type == OPTYPE.CONCAT:
        return _ConcatOp
    elif op_type == OPTYPE.SPLIT:
        return _SplitOp
    elif op_type == OPTYPE.LN:
        return TORCH_LAYERNORM
    elif op_type == OPTYPE.EMBED:
        return TORCH_EMBED
    elif op_type == OPTYPE.CUSTOMIZED:
        return _CustomizedOp
    elif op_type == OPTYPE.PARAMETER:
        return TORCH_PARAMETER
    elif op_type == OPTYPE.MHA:
        return TORCH_MHA
    elif op_type == OPTYPE.GN:
        return TORCH_GROUPNORM
    elif op_type == OPTYPE.IN:
        return TORCH_INSTANCENORM
    elif op_type == OPTYPE.LSTM:
        return TORCH_LSTM
    elif op_type == OPTYPE.RESHAPE:
        return _ReshapeOp
    elif op_type == OPTYPE.UNBIND:
        return _UnbindOp
    elif op_type == OPTYPE.EXPAND:
        return _ExpandOp
    elif op_type == OPTYPE.SLICE:
        return _SliceOp
    elif op_type == OPTYPE.OUTPUT:
        return _OutputOp
    elif op_type == OPTYPE.GLU:
        return _GLUOp
    else:
        return _ElementWiseOp

