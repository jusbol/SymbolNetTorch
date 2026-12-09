"""SymbolNet in PyTorch.

A PyTorch port of the original TensorFlow implementation of SymbolNet by
Ho Fung Tsoi (https://github.com/hftsoi/symbolnet), described in

    H. F. Tsoi et al., "SymbolNet: neural symbolic regression with adaptive
    dynamic pruning for compression", arXiv:2401.09949.

The model, the pruning gates, the sparsity regulariser and the expression
extraction follow the original notebook; only the framework changes
(TensorFlow/Keras -> PyTorch), plus a vectorised forward pass and a CSE-based
operation count. Port by J. Bollhalder (University of Zurich), written for
arXiv:2611.30896.

DRAFT: the license of this file is to be agreed with the original author
before release.
"""
import numpy as np
import torch
import torch.nn as nn

__all__ = ['step_func', 'OPERATORS', 'op_torch', 'default_sympy_operators',
           'InputSparsity', 'SymbolicLayer', 'SymbolNet',
           'sparsity_regularisation', 'extract_expression']

F64 = torch.float64


# ---------------------------------------------------------------------------
# Step function
# ---------------------------------------------------------------------------
class _StepFunc(torch.autograd.Function):
    """Hard 0/1 gate in the forward pass; smooth sigmoid-derivative surrogate in the
    backward pass, so the pruning thresholds receive gradients."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0.).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        a = 5.0
        e = torch.exp(-a * x)
        return g * a * e / (1.0 + e) ** 2


step_func = _StepFunc.apply


# ---------------------------------------------------------------------------
# Operators (same names and guards as `math_operation` in the original)
# Entries can be replaced or added by the user, e.g.
#     OPERATORS['square'] = lambda x: torch.clamp(x, -10., 10.) ** 2
# ---------------------------------------------------------------------------
OPERATORS = {
    # unary
    'identity': lambda x: x,
    'sin':      torch.sin,
    'cos':      torch.cos,
    'exp':      torch.exp,
    'gauss':    lambda x: torch.exp(-x ** 2),
    'sinh':     torch.sinh,
    'cosh':     torch.cosh,
    'tanh':     torch.tanh,
    'square':   lambda x: x ** 2,
    'cube':     lambda x: x ** 3,
    'log':      lambda x: torch.log(0.001 + torch.abs(x)),
    # binary
    '+':        lambda x, y: x + y,
    '*':        lambda x, y: x * y,
    'pow':      lambda x, y: x ** y,
    '/':        lambda x, y: x / (0.001 + torch.abs(y)),
}


def op_torch(operator, x, y=None):
    """Apply a unary (y is None) or binary operator from OPERATORS."""
    if operator not in OPERATORS:
        raise ValueError(operator)
    f = OPERATORS[operator]
    return f(x) if y is None else f(x, y)


def default_sympy_operators():
    """The sympy counterparts of OPERATORS, used by extract_expression."""
    import sympy
    return {
        'identity': lambda x: x,
        'sin':      sympy.sin,
        'cos':      sympy.cos,
        'exp':      sympy.exp,
        'gauss':    lambda x: sympy.exp(-x ** 2),
        'sinh':     sympy.sinh,
        'cosh':     sympy.cosh,
        'tanh':     sympy.tanh,
        'square':   lambda x: x ** 2,
        'cube':     lambda x: x ** 3,
        'log':      lambda x: sympy.log(0.001 + sympy.Abs(x)),
        '+':        lambda x, y: x + y,
        '*':        lambda x, y: x * y,
        'pow':      lambda x, y: x ** y,
        '/':        lambda x, y: x / (0.001 + sympy.Abs(y)),
    }


# ---------------------------------------------------------------------------
# Layers and model
# ---------------------------------------------------------------------------
class InputSparsity(nn.Module):
    """One learnable gate per input feature: the feature passes iff aux_w_t < 1."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('aux_w', torch.ones(dim))
        self.aux_w_t = nn.Parameter(torch.zeros(dim))          # clamped to [0, 1]

    def forward(self, x):
        return x * step_func(self.aux_w - self.aux_w_t)


class SymbolicLayer(nn.Module):
    """Masked affine map into `nu` unary slots + `nb` operand pairs. Each unary slot
    applies its operator (assigned cyclically from the menu) when its gate is open,
    identity otherwise; each pair applies its binary operator when its gate is open,
    adds otherwise. Every weight/bias has its own pruning threshold: active iff
    |w| > aux_w_t."""
    def __init__(self, in_dim, operators, num_operators):
        super().__init__()
        self.operators = operators
        self.nu, self.nb = num_operators
        self.units = self.nu + 2 * self.nb
        self.in_dim = in_dim
        # N(0, 0.05) as Keras' 'random_normal' default in the original
        self.w = nn.Parameter(torch.randn(in_dim, self.units) * 0.05)
        self.b = nn.Parameter(torch.randn(self.units) * 0.05)
        self.register_buffer('aux_unary', torch.ones(self.nu))
        self.aux_w_t = nn.Parameter(torch.zeros(in_dim, self.units))   # abs-constrained
        self.aux_b_t = nn.Parameter(torch.zeros(self.units))           # abs-constrained
        self.aux_unary_t = nn.Parameter(torch.zeros(self.nu))          # [0, 1]
        if self.nb > 0:
            self.register_buffer('aux_binary', torch.ones(self.nb))
            self.aux_binary_t = nn.Parameter(torch.zeros(self.nb))     # [0, 1]

        # precompute which columns each operator owns (slot i -> menu[i % len(menu)]),
        # so the forward pass is vectorised instead of a per-slot Python loop
        ops_u, ops_b = self.operators
        u_names = [ops_u[i % len(ops_u)] for i in range(self.nu)]
        self._u_apply = []
        for k, nm in enumerate(sorted({o for o in u_names if o != 'identity'})):
            bn = f'_ucol{k}'
            self.register_buffer(bn, torch.tensor(
                [1.0 if u_names[i] == nm else 0.0 for i in range(self.nu)]).bool())
            self._u_apply.append((nm, bn))
        if self.nb > 0:
            b_names = [ops_b[j % len(ops_b)] for j in range(self.nb)]
            self._b_apply = []
            for k, nm in enumerate(sorted({o for o in b_names if o != '+'})):
                bn = f'_bcol{k}'
                self.register_buffer(bn, torch.tensor(
                    [1.0 if b_names[j] == nm else 0.0 for j in range(self.nb)]).bool())
                self._b_apply.append((nm, bn))

    def forward(self, x):
        w_mask = step_func(torch.abs(self.w) - self.aux_w_t)
        b_mask = step_func(torch.abs(self.b) - self.aux_b_t)
        lin = x @ (self.w * w_mask) + self.b * b_mask

        lu = lin[:, :self.nu]
        applied = lu
        for nm, bn in self._u_apply:
            applied = torch.where(getattr(self, bn).unsqueeze(0), op_torch(nm, lu), applied)
        umask = step_func(self.aux_unary - self.aux_unary_t).unsqueeze(0)
        u_out = umask * applied + (1.0 - umask) * lu

        if self.nb > 0:
            lb = lin[:, self.nu:self.nu + 2 * self.nb].reshape(lin.shape[0], self.nb, 2)
            a_, b_ = lb[:, :, 0], lb[:, :, 1]
            applied_b = a_ + b_
            for nm, bn in self._b_apply:
                applied_b = torch.where(getattr(self, bn).unsqueeze(0),
                                        op_torch(nm, a_, b_), applied_b)
            bmask = step_func(self.aux_binary - self.aux_binary_t).unsqueeze(0)
            b_out = bmask * applied_b + (1.0 - bmask) * (a_ + b_)
            return torch.cat([u_out, b_out], dim=1)
        return u_out


class SymbolNet(nn.Module):
    """Input gates -> hidden symbolic layers -> linear (identity) output layer.

    model_dim     = [input_dim, num_hidden_layers, output_dim]
    operators     = per hidden layer [[unary ops], [binary ops]]
    num_operators = per hidden layer [num_unary, num_binary]
    """
    def __init__(self, model_dim, operators, num_operators):
        super().__init__()
        in_dim, n_hidden, out_dim = model_dim
        self.model_dim = list(model_dim)
        self.operators = operators
        self.num_operators = num_operators
        self.input_sparsity = InputSparsity(in_dim)
        self.hidden = nn.ModuleList()
        d = in_dim
        for i in range(n_hidden):
            L = SymbolicLayer(d, operators[i], num_operators[i])
            self.hidden.append(L)
            d = L.nu + L.nb
        self.out = SymbolicLayer(d, [['identity'], [None]], [out_dim, 0])

    def forward(self, x):
        x = self.input_sparsity(x)
        for L in self.hidden:
            x = L(x)
        return self.out(x)

    @torch.no_grad()
    def apply_constraints(self):
        """Keras applies the weight constraints after every update; call this after
        each optimiser step to do the same."""
        self.input_sparsity.aux_w_t.clamp_(0., 1.)
        for L in list(self.hidden) + [self.out]:
            L.aux_w_t.abs_()
            L.aux_b_t.abs_()
            L.aux_unary_t.clamp_(0., 1.)
            if L.nb > 0:
                L.aux_binary_t.clamp_(0., 1.)


# ---------------------------------------------------------------------------
# Sparsity regularisation
# ---------------------------------------------------------------------------
def _barrier(s, s_t, d, eps=0.0):
    """exp(-(s_t / (s_t - min(s, s_t)))^d + 1): close to 1 while the sparsity s is far
    below its target s_t, going to 0 as the target is reached (with eps = 0).
    A small eps > 0 avoids the division by zero at s >= s_t (and the NaN at s_t = 0),
    but then the factor stays finite at the target instead of reaching 0."""
    s_t = torch.as_tensor(float(s_t), dtype=F64, device=s.device)
    return torch.exp(-(s_t / (s_t - torch.minimum(s, s_t) + eps)) ** d + 1.)


def sparsity_regularisation(model, base_loss, alphas, decay_rate=0.01,
                            include_binary=True, eps=0.0):
    """The SymbolNet sparsity regularisers, each scaled by the base (regression) loss
    so that the pruning pressure tracks the quality of the fit.

    alphas: target sparsities, dict with keys 'input', 'model', 'unary' and,
            if include_binary, 'binary'.
    include_binary: set to False to leave the binary-operator gates out of the
            regulariser (e.g. to protect them; their gradients must then also be
            zeroed by the caller).
    Returns (regularisation term, dict of current sparsity levels).
    """
    dev = base_loss.device
    layers = list(model.hidden) + [model.out]
    d = decay_rate

    # input gates
    w_in = model.input_sparsity.aux_w.double()
    t_in = model.input_sparsity.aux_w_t.double()
    n_in = torch.tensor(float(w_in.numel()), dtype=F64, device=dev)
    s_input = (w_in - t_in <= 0.).double().sum() / n_in
    th_input = t_in.sum() / n_in

    # weights and biases of all symbolic layers
    n_masks = torch.zeros((), dtype=F64, device=dev)
    n_weights = 0.0
    sum_exp_t = torch.zeros((), dtype=F64, device=dev)
    for L in layers:
        wt = L.aux_w_t.double(); bt = L.aux_b_t.double()
        sum_exp_t = sum_exp_t + torch.exp(-wt).sum() + torch.exp(-bt).sum()
        n_masks = n_masks + (torch.abs(L.w.double()) - wt <= 0.).double().sum() \
                          + (torch.abs(L.b.double()) - bt <= 0.).double().sum()
        n_weights += L.w.numel() + L.b.numel()
    s_model = n_masks / n_weights

    # unary operators of the hidden layers
    n_u_masks = torch.zeros((), dtype=F64, device=dev); n_u = 0.0
    t_u_sum = torch.zeros((), dtype=F64, device=dev); t_u_dim = 0.0
    for L in model.hidden:
        u = L.aux_unary.double(); ut = L.aux_unary_t.double()
        n_u_masks = n_u_masks + (u - ut <= 0.).double().sum()
        n_u += u.numel(); t_u_dim += ut.numel(); t_u_sum = t_u_sum + ut.sum()
    s_unary = n_u_masks / max(n_u, 1.0)
    th_unary = t_u_sum / max(t_u_dim, 1.0)

    reg = base_loss * torch.exp(-th_input) * _barrier(s_input, alphas['input'], d, eps) \
        + base_loss * (sum_exp_t / n_weights) * _barrier(s_model, alphas['model'], d, eps) \
        + base_loss * torch.exp(-th_unary) * _barrier(s_unary, alphas['unary'], d, eps)
    sparsity = {'input': float(s_input), 'model': float(s_model), 'unary': float(s_unary)}

    # binary operators of the hidden layers
    if include_binary:
        n_b_masks = torch.zeros((), dtype=F64, device=dev); n_b = 0.0
        t_b_sum = torch.zeros((), dtype=F64, device=dev); t_b_dim = 0.0
        for L in model.hidden:
            if L.nb == 0:
                continue
            bb = L.aux_binary.double(); bbt = L.aux_binary_t.double()
            n_b_masks = n_b_masks + (bb - bbt <= 0.).double().sum()
            n_b += bb.numel(); t_b_dim += bbt.numel(); t_b_sum = t_b_sum + bbt.sum()
        if n_b > 0:
            s_binary = n_b_masks / n_b
            th_binary = t_b_sum / t_b_dim
            reg = reg + base_loss * torch.exp(-th_binary) * _barrier(s_binary, alphas['binary'], d, eps)
            sparsity['binary'] = float(s_binary)

    return reg, sparsity


# ---------------------------------------------------------------------------
# Expression extraction
# ---------------------------------------------------------------------------
def extract_expression(model, sig=3, sympy_ops=None):
    """Unroll the trained (pruned) network into closed-form sympy expression(s).

    sig:       significant digits of the coefficients.
    sympy_ops: mapping operator name -> sympy callable; default
               default_sympy_operators(). Use opaque sympy.Function objects to
               count e.g. tanh as a single operation.
    Returns (expression, CSE-reduced operation count); for several outputs the
    first element is a list of expressions.
    """
    import sympy
    sops = default_sympy_operators() if sympy_ops is None else sympy_ops

    in_dim, n_hidden, out_dim = model.model_dim
    xs = sympy.Matrix([[sympy.Symbol(f'x{i}') for i in range(in_dim)]])
    wi = model.input_sparsity.aux_w.detach().cpu().numpy()
    ti = model.input_sparsity.aux_w_t.detach().cpu().numpy()
    xm = np.multiply(sympy.Transpose(sympy.Matrix(np.where(wi - ti > 0., wi, 0.))), xs)
    layers = list(model.hidden) + [model.out]
    ops = [list(o) for o in model.operators] + [[['identity'], [None]]]
    nops = [list(nb) for nb in model.num_operators] + [[out_dim, 0]]
    for i, L in enumerate(layers):
        w = L.w.detach().cpu().numpy(); b = L.b.detach().cpu().numpy()
        wt = L.aux_w_t.detach().cpu().numpy(); bt = L.aux_b_t.detach().cpu().numpy()
        xm = (xm * sympy.Matrix(np.where(np.abs(w) - wt > 0., w, 0.))
              + sympy.Transpose(sympy.Matrix(np.where(np.abs(b) - bt > 0., b, 0.)))).evalf(sig)
        if i < n_hidden:
            u = L.aux_unary.detach().cpu().numpy(); ut = L.aux_unary_t.detach().cpu().numpy()
            um = np.where(u - ut > 0., 1., 0.)
            if L.nb > 0:
                bb = L.aux_binary.detach().cpu().numpy(); bbt = L.aux_binary_t.detach().cpu().numpy()
                bm = np.where(bb - bbt > 0., 1., 0.)
            else:
                bm = np.zeros(0)
        else:
            um = np.ones(out_dim)
            bm = np.zeros(0)
        ym = sympy.zeros(1, nops[i][0] + nops[i][1])
        for j in range(nops[i][0]):
            o = ops[i][0][j % len(ops[i][0])]
            ym[0, j] = (um[j] * sops[o](xm[0, j]) + (1. - um[j]) * xm[0, j]) \
                if i < n_hidden else xm[0, j]
        for j in range(nops[i][1]):
            o = ops[i][1][j % len(ops[i][1])]
            a_ = xm[0, nops[i][0] + 2 * j]; b_ = xm[0, nops[i][0] + 2 * j + 1]
            ym[0, nops[i][0] + j] = bm[j] * sops[o](a_, b_) + (1. - bm[j]) * (a_ + b_)
        xm = ym.evalf(sig)
    exprs = [xm[0, k] for k in range(out_dim)]
    temps, red = sympy.cse(exprs)
    cse = sum(int(sympy.count_ops(p)) for _, p in temps) \
        + sum(int(sympy.count_ops(p)) for p in red)
    return (exprs[0] if out_dim == 1 else exprs), cse
