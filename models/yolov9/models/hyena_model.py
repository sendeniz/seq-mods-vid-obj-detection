"""
Hyena-2D neck module for YOLOv9.

Hyena (Poli et al. 2023) parameterizes convolution kernels implicitly via an FFN
applied to positional encodings, instead of deriving them from an SSM state matrix
like S4ND does. The key advantages over S4ND for detection:

  1. Full-rank 2D kernel -- S4ND uses K_2D = K_h x K_w (rank-1 outer product).
     Hyena learns K(i,j) directly via FFN(pos(i,j)), capturing cross-axis patterns
     that S4ND cannot represent with a single rank-1 term.

  2. Explicit 2D positional encoding -- the kernel knows its spatial coordinates
     (i/H, j/W) directly, which is well motivated for detection where spatial
     location matters for anchor priors and object localization.

  3. FFT-based -- the kernel is fixed (LTI), so the long-range convolution is
     computed efficiently via 2D FFT. When gating is disabled this is identical
     to S4ND's FFT path, just with a full-rank kernel instead of a rank-1 one.

  4. Optional multiplicative gating -- following the original Hyena paper, we can
     add input-dependent gating around the FFT conv. When bidirectional is also
     enabled we use per-direction gates so each kernel gets its own input mask.

  5. Much more parameter efficient -- the implicit FFN parameterization decouples
     parameter count from kernel size, so a small FFN generates a full H x W kernel.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Conv, RepNCSP

# Temporary diagnostic instrumentation for the AMP/n_kernels NaN investigation.
# Zero effect unless HYENA_NAN_HUNT=1 is set in the environment -- no-op check,
# no behavior change, for every existing config. When enabled, the FIRST
# non-finite tensor seen at any instrumented checkpoint (across the whole
# model, any layer) gets reported with exactly which step produced it, the
# input that fed it, and that same input replayed through the same op forced
# to fp32 -- then raises to stop training immediately. Safe to delete once the
# investigation concludes.
_NAN_HUNT = os.environ.get('HYENA_NAN_HUNT', '0') == '1'
_NAN_HUNT_CAUGHT = [False]  # module-level, shared across all HyenaBlock instances


def _nan_hunt_check(tensor, name, op=None, op_input=None):
    if not _NAN_HUNT or _NAN_HUNT_CAUGHT[0]:
        return tensor
    if torch.isfinite(tensor).all():
        return tensor
    _NAN_HUNT_CAUGHT[0] = True
    n_bad = (~torch.isfinite(tensor)).sum().item()
    print(f'[NAN HUNT] first non-finite tensor at step="{name}" '
          f'shape={tuple(tensor.shape)} dtype={tensor.dtype} n_bad={n_bad}/{tensor.numel()}', flush=True)
    if op is not None and op_input is not None:
        try:
            torch.save(op_input.detach().float().cpu(), f'/tmp/nan_hunt_input_{name.replace(" ", "_")}.pt')
            with torch.autocast(device_type=tensor.device.type, enabled=False):
                fp32_out = op(op_input.detach().float())
            is_finite_fp32 = torch.isfinite(fp32_out).all().item()
            print(f'[NAN HUNT] same input replayed through same op forced to fp32 -> '
                  f'finite={is_finite_fp32}, max_abs={fp32_out.abs().max().item():.4e}', flush=True)
        except Exception as e:
            print(f'[NAN HUNT] fp32 replay failed: {e!r}', flush=True)
    raise RuntimeError(f'[NAN HUNT] stopping at first non-finite step: {name}')


class SineActivation(nn.Module):
    # sine activation with learnable frequency -- same trick as Hyena paper
    # forces the FFN to learn high-frequency spatial patterns in the kernel
    #
    # freq_init='uniform' (default): every unit starts at the same frequency w --
    # base behavior, unchanged. Once trainable (see smart_optimizer fix), units DO
    # drift apart on their own -- confirmed on a trained checkpoint: freq spread
    # 0.81-2.09 across units -- but they all start from an identical point.
    # freq_init='log_spaced': spreads the dim units log-uniformly from w*0.8 to
    # w*2.1 at init instead of all starting identical -- same structured-init
    # principle as S4D's own dt initialization, calibrated directly from the
    # spread observed once freq was allowed to train.
    def __init__(self, dim, w=10, train_freq=True, freq_init='uniform'):
        super().__init__()
        assert freq_init in ('uniform', 'log_spaced'), \
            f"freq_init must be 'uniform' or 'log_spaced', got '{freq_init}'"
        if freq_init == 'log_spaced':
            init_vals = w * torch.exp(torch.linspace(math.log(0.8), math.log(2.1), dim)).unsqueeze(0)
        else:
            init_vals = w * torch.ones(1, dim)
        self.freq = nn.Parameter(init_vals) if train_freq else init_vals

    def forward(self, x):
        return torch.sin(self.freq * x)


class DampedSineActivation(nn.Module):
    # g(x) = exp(-scale * |x|) * sin(freq * x) -- sine with a per-unit
    # learnable local decay, giving each hidden unit its own effective range
    # instead of SineActivation's global (unbounded) oscillation.
    #
    # Deliberately an EXPONENTIAL window, not Gabor/WIRE's Gaussian one --
    # exp(-scale*|x|) is the actual functional form of a damped SSM
    # eigenmode's impulse response (exp(lambda*t), complex lambda =
    # -rate + i*freq, has real part exp(-rate*t): linear-in-t inside the
    # exponent, not quadratic). log_decay already uses this same exponential
    # shape, globally, for the whole kernel -- this applies the same idea
    # per hidden unit instead, letting the final linear combination compose
    # multiple differently-localized-and-oscillating pieces rather than one
    # global window. log_decay itself is untouched and independent of this.
    #
    # scale is parameterized as exp(log_scale) (same convention as log_decay
    # elsewhere in this file) so it can't go negative -- a negative scale
    # would make the term grow without bound instead of decay.
    #
    # scale_init=0.1 (not 1.0): calibrated via diagnostic on a fresh instance
    # of our own model (measuring the actual pre-activation range the FFN
    # produces) so the envelope starts close to identity (mean ~0.96-0.97,
    # min ~0.87-0.91 at the tails) rather than meaningfully attenuating
    # signal from step 0 -- same "start gentle, let training decide"
    # principle validated elsewhere in this project (D's zero-init working,
    # use_residual_concat's non-identity init hurting).
    def __init__(self, dim, w=10, train_freq=True, freq_init='uniform', scale_init=0.1):
        super().__init__()
        assert freq_init in ('uniform', 'log_spaced'), \
            f"freq_init must be 'uniform' or 'log_spaced', got '{freq_init}'"
        if freq_init == 'log_spaced':
            freq_vals = w * torch.exp(torch.linspace(math.log(0.8), math.log(2.1), dim)).unsqueeze(0)
        else:
            freq_vals = w * torch.ones(1, dim)
        log_scale_vals = math.log(scale_init) * torch.ones(1, dim)
        self.freq = nn.Parameter(freq_vals) if train_freq else freq_vals
        self.log_scale = nn.Parameter(log_scale_vals) if train_freq else log_scale_vals

    def forward(self, x):
        scale = self.log_scale.exp()
        return torch.exp(-scale * x.abs()) * torch.sin(self.freq * x)


def fftconv2d(u, h, D=None, causal=True):
    """
    Public entry point: runs _fftconv2d_impl (see its docstring for the padding / causal / D semantics) in float32.

    Under fp16/bf16 autocast the FFT cannot run in half precision (cuFFT only supports power-of-two sizes there and
    the 2x zero-padding makes them non-powers of two; complex-half ops are also unsupported), and the frequency-domain
    product has a large dynamic range. So u, h and D are cast to float32 and the convolution is done in float32.

    Deliberately does NOT cast the result back down to u's dtype (unlike Wessels et al.'s nvSubquadratic, which
    does cast back). Root-caused via direct live instrumentation (HYENA_NAN_HUNT): a handful of this op's output
    values are legitimately large but finite in fp32 -- exceeding fp16's +-65504 range -- for an independently-
    initialized kernel (confirmed at n_kernels=1 and n_kernels=3, never observed at the long-trained default
    n_kernels=2, apparently just luck of which kernel's learned filter happens to peak that high). Forcing an
    immediate fp16 downcast here turns that legitimate value into inf, which then poisons everything downstream.
    Every call site in HyenaBlock.forward feeds this output into a LayerNorm (fuse_norm/post_fft_norm/
    inter_gate_norm_*) before anything that actually needs fp16 touches it, and LayerNorm already promotes to
    fp32 under autocast regardless of its input dtype -- so there is nothing to protect by downcasting early.
    Letting the value stay in fp32 until that LayerNorm has safely rescaled it, then letting ambient autocast
    downcast it lazily at the next fp16-covered op (always a Conv2d, always after the LayerNorm), fixes the
    overflow at its source instead of clamping the symptom after the fact.
    With float32 inputs (fp32 training, evaluation) this was already a no-op (u.dtype is already float32), so
    fp32 training is bit-identical to before this change either way.
    """
    with torch.autocast(device_type=u.device.type, enabled=False):
        y = _fftconv2d_impl(u.float(), h.float(), None if D is None else D.float(), causal)
    return y


def _fftconv2d_impl(u, h, D=None, causal=True):
    """
    2D FFT convolution -- same idea as S4ND's FFT convolution but in 2D directly.
    Zero-pads to 2x size to avoid circular convolution artifacts at the edges.

    u: (B, C, H, W)         input feature map
    h: (C, H, W)            convolution kernel (one per channel), shared across the whole
                             batch -- base behavior, unchanged.
       or (B, C, H, W)       a per-example kernel instead (e.g. Hyena2DFilter with
                             use_input_conditioning=True) -- same op, just no batch
                             broadcast needed since h already has its own batch dim.
    D: (C,) or None  optional learnable skip -- same as SSM's D term: y = conv(u,h) + D*u
                     both S4ND and Hyena have this, they just call it different things
                     if None (default) behavior is identical to before, nothing breaks
    causal: bool     which HxW window of the full 2Hx2W linear convolution to keep.

        causal=True (default): crops [:H, :W], giving
            y[a,b] = sum_{p,q >= 0} h[p,q] * u[a-p, b-q]
        i.e. output (a,b) only reads inputs UP AND TO THE LEFT of it -- a 2D
        generalization of 1D Hyena's autoregressive causality. That constraint is
        required for language modeling but has no motivation for images: each pixel
        is structurally blind to ~3/4 of the feature map, and how much context it
        gets depends on where it sits (pixel (0,0) sees only itself). Kept as the
        default only so existing configs/checkpoints stay bit-for-bit reproducible.

        causal=False: crops the window centred on zero shift, giving support on
        BOTH sides in both axes -- a genuine full-2D convolution in a single pass.
        Kernel index (H//2, W//2) becomes the "self" tap, so the positional grid and
        decay must be centred to match (see Hyena2DFilter's causal_kernel arg) or
        the kernel's peak lands off-target.

        Note the FFT already computes every shift either way; this only chooses which
        slice to keep, so the two modes cost exactly the same.
    returns: (B, C, H, W)
    """
    B, C, H, W = u.shape
    # pad to 2x to make it a linear convolution not circular
    fft_h, fft_w = 2 * H, 2 * W

    U_f = torch.fft.rfft2(u, s=(fft_h, fft_w))           # (B, C, fft_h, fft_w//2+1)
    H_f = torch.fft.rfft2(h, s=(fft_h, fft_w))           # (C, fft_h, fft_w//2+1) or (B, C, fft_h, fft_w//2+1)

    # h.dim()==3 (default): one kernel shared across the whole batch, as always -- broadcast
    # over batch dim, byte-identical to before this branch existed.
    # h.dim()==4: a per-example kernel (B, C, H, W), e.g. from Hyena2DFilter's
    # use_input_conditioning=True -- already has its own batch dim, so multiply directly
    # instead of broadcasting (unsqueeze(0) here would add a spurious 5th dim).
    if h.dim() == 3:
        Y_f = U_f * H_f.unsqueeze(0)                      # (B, C, fft_h, fft_w//2+1)
    else:
        Y_f = U_f * H_f                                   # (B, C, fft_h, fft_w//2+1)
    y = torch.fft.irfft2(Y_f, s=(fft_h, fft_w))          # (B, C, fft_h, fft_w)

    # crop back to original spatial size
    if causal:
        y = y[..., :H, :W]
    else:
        y = y[..., H // 2:H // 2 + H, W // 2:W // 2 + W]

    # D skip: direct feedthrough from input to output, same as SSM y = Cx + Du
    # zero-init means this contributes nothing at the start of training
    # to disable: just don't pass D (or pass None)
    if D is not None:
        y = y + D.view(1, C, 1, 1) * u

    return y


def _solve_head_filter_order(emb_dim, filter_order, kernel_layers, filter_head_dim, d_model, n_heads):
    """
    Exact per-head hidden width so that n_heads independent FFNs have the same total
    param count as the single shared FFN (filter_order wide, d_model output) they replace.

    Kernel-FFN param count as a function of hidden width x, for one head:
        emb_dim*x + x  (input layer + bias)
      + kernel_layers*(x*x + x)  (hidden layers + bias)
      + x*filter_head_dim  (output layer, no bias)
      = kernel_layers*x^2 + x*(emb_dim + 1 + kernel_layers + filter_head_dim)

    Summed over n_heads and set equal to the single-FFN total gives a quadratic in x
    (the 1/sqrt(n_heads) heuristic only matches the hidden-layer term exactly; the
    input/output terms scale differently, which is why it drifts at deeper stages).
    """
    single_total = ((emb_dim * filter_order + filter_order)
                    + kernel_layers * (filter_order ** 2 + filter_order)
                    + filter_order * d_model)
    a = n_heads * kernel_layers
    b = n_heads * (emb_dim + 1 + kernel_layers + filter_head_dim)
    c = -single_total
    x = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return max(1, round(x))


class Hyena2DFilter(nn.Module):
    """
    Generates a full-rank 2D convolution kernel via FFN on 2D positional encodings.

    The kernel h(i,j) is computed as:
        z(i,j) = [i/H, j/W, cos(f1*i), sin(f1*i), cos(f1*j), sin(f1*j), ...]
        h(i,j) = FFN(z(i,j)) * exp(-decay * dist(i,j))

    where FFN uses sine activations to capture high-frequency spatial patterns,
    and the exponential decay forces the kernel to have compact support.

    This gives a full-rank kernel -- no outer product factorization needed.
    """
    def __init__(self, d_model, img_size, bands=1, filter_order=16, kernel_layers=2, w=1, learnable_pe=False,
                 use_multi_head_filter=False, filter_head_dim=32, drop_raw_coords=False,
                 decay_type='isotropic', kernel_activation='sine', decay_init='zero', freq_init='uniform',
                 scale_init=0.1, share_kernel_activation=True, causal_kernel=True, learnable_offset=False,
                 learnable_offset_per_channel=False, siren_kernel=False,
                 use_input_conditioning=False, context_dim=None):
        super().__init__()
        # use_input_conditioning=False (default): kernel depends only on position, exactly as
        # before -- base behavior, byte-identical. True: at forward time, a per-example context
        # vector (e.g. a global-average-pool of the block's own input) is concatenated onto the
        # positional encoding z before the FFN, so the kernel becomes a function of (position,
        # content) instead of position alone -- "concatenation conditioning", the same mechanism
        # conditional implicit neural representations (DeepSDF, conditional NeRF) use, chosen
        # over FiLM/modulation specifically to avoid importing that mechanism (see the design
        # discussion this was added from). Only wired up for the plain shared-FFN path (not
        # use_multi_head_filter, not siren_kernel) -- asserted below rather than silently
        # ignored, same convention as learnable_offset_per_channel's own decay_type assert.
        self.use_input_conditioning = use_input_conditioning
        if use_input_conditioning:
            assert context_dim is not None, "use_input_conditioning=True requires context_dim"
            assert not use_multi_head_filter and not siren_kernel, (
                "use_input_conditioning is only implemented for the plain shared-FFN path "
                "(use_multi_head_filter=False, siren_kernel=False)"
            )
        self.context_dim = context_dim
        # siren_kernel=False (default): kernel generated by our own Fourier-feature FFN (self.ffn
        # or self.filter_heads below) -- base behavior, unchanged. siren_kernel=True: kernel
        # generated by Wessel et al.'s real SIRENKernelND instead (vendored unmodified, their own
        # real settings: hidden=32, 3 layers, embedding=32, omega_0=10 -- matching NVHyenaBlock's
        # own defaults exactly, since this is specifically testing "their kernel generator vs
        # ours" and shouldn't become a new tunable design space). Everything else in this filter
        # (decay envelope, learnable_offset, causal_kernel) and everything in HyenaBlock around it
        # (gating, short_conv/local_skip, channel_mix_ffn, fftconv2d, D-skip) stays exactly ours --
        # isolates the kernel generator as the single changed variable. SIRENKernelND computes its
        # own positional embedding internally from just the grid size, so it needs none of this
        # filter's own z/grid_i/grid_j -- only the decay envelope still uses those, unchanged.
        self.use_siren_kernel = siren_kernel
        # learnable_offset=False (default): decay's reference point ("self tap") stays fixed
        # at the grid's own centre/origin -- base behavior, unchanged, byte-identical.
        # learnable_offset=True: adds two learnable scalars (one pair per filter instance, shared
        # across all d_model channels) that shift WHERE the decay is strongest, instead of it
        # always being the kernel's own pixel. Bounded via tanh so it can't drift outside the
        # kernel's own represented grid. Initialized to 0 (tanh(0)=0), so training starts
        # identical to learnable_offset=False and the optimizer decides whether to move it.
        # Motivation: the FFN alone can already learn directionally-asymmetric weighting (confirmed
        # via kernel spectral analysis -- real cross-shaped anisotropy in trained kernels), but its
        # gradient at a given position is scaled by that position's own decay value (chain rule
        # through h=FFN*decay), so positions far from centre get a systematically weaker training
        # signal regardless of true usefulness -- the FFN can bias which nearby directions matter
        # more, but can't easily overcome a decay that's still strongest at the kernel's own pixel
        # the whole way out. A learnable offset instead shifts WHERE the decay is weakest, letting a
        # kernel robustly specialize in one direction without fighting its own decay to get there.
        self.learnable_offset = learnable_offset
        self.max_offset = 0.5  # same coordinate scale as the centered grid's own half-span
        # learnable_offset_per_channel=False (default): one shared (offset_i, offset_j) pair
        # across all d_model channels, as above. True: one pair PER CHANNEL instead --
        # untested sanity-check flag added to isolate whether the shared-offset version's
        # gradient is getting cancelled out across channels that want to move in different
        # directions (a shared scalar can only converge to a compromise/average direction,
        # not any individual channel's true preference). Only implemented for
        # decay_type='isotropic': the anisotropic/multiscale branches read `dist` or
        # `grid_i`/`grid_j` assuming no channel dim yet and would silently broadcast wrong
        # if dist already carries one, so that combination is asserted against below rather
        # than silently mishandled.
        self.learnable_offset_per_channel = learnable_offset_per_channel
        if learnable_offset_per_channel:
            assert learnable_offset, "learnable_offset_per_channel requires learnable_offset=True"
            assert decay_type == 'isotropic', (
                "learnable_offset_per_channel is only implemented for decay_type='isotropic' "
                f"(the anisotropic/multiscale decay branches aren't generalized for a per-channel "
                f"dist yet). Got decay_type='{decay_type}'."
            )
        if learnable_offset:
            n_offset = d_model if learnable_offset_per_channel else 1
            self.offset_i_raw = nn.Parameter(torch.zeros(n_offset))
            self.offset_j_raw = nn.Parameter(torch.zeros(n_offset))
        assert kernel_activation in ('sine', 'gelu', 'damped_sine'), \
            f"kernel_activation must be 'sine', 'gelu', or 'damped_sine', got '{kernel_activation}'"
        self.kernel_activation = kernel_activation
        self.d_model = d_model
        self.img_size = img_size
        self.learnable_pe = learnable_pe
        self.use_multi_head_filter = use_multi_head_filter
        assert decay_type in ('isotropic', 'anisotropic', 'multiscale', 'none'), \
            f"decay_type must be 'isotropic', 'anisotropic', 'multiscale', or 'none', got '{decay_type}'"
        self.decay_type = decay_type
        assert decay_init in ('zero', 'log_spaced'), \
            f"decay_init must be 'zero' or 'log_spaced', got '{decay_init}'"
        self.decay_init = decay_init
        self.freq_init = freq_init
        # causal_kernel=True (default): kernel offsets run 0..H-1, so the "self" tap is
        # index (0,0) and the kernel only reaches up/left -- see fftconv2d's docstring.
        # causal_kernel=False: offsets are centred on zero, self tap at (H//2, W//2),
        # kernel reaches in all four directions. Must be set consistently with the
        # `causal` arg passed to fftconv2d, or the decay peak lands off-target.
        #
        # Coordinate scale is deliberately preserved between the two modes: causal uses
        # linspace(0, 1) and centred uses linspace(-0.5, 0.5), both spanning exactly 1.0
        # across H pixels. Using linspace(-1, 1) instead would span 2.0 over the same
        # pixels, silently halving every kernel's reach in real terms and invalidating
        # decay_init='log_spaced''s empirically calibrated 0.4-3.0 range -- which would
        # confound the causality change with an unintended reach change.
        self.causal_kernel = causal_kernel
        self.bands = bands
        self.drop_raw_coords = drop_raw_coords
        # resample='bilinear' (default): off-build sizes bilinearly resize the stored positional grid.
        # resample='analytic': recompute the features on the new grid (see _analytic_features). Only affects
        # resample='fixed_pitch': like 'analytic' but the coordinate pitch stays the build-size one, 1/(img_size-1), so every
        # pixel offset keeps the kernel weight it had in training (larger maps extend the grid, smaller ones use its centre) --
        # the scheme of Wessels et al.'s continuous kernel. Only affects
        # sizes != img_size, i.e. never training at the build size. Toggle with set_hyena_resample().
        self.resample = 'bilinear'

        # positional encoding: [i, j] + [cos, sin] for each frequency band, per axis
        # emb_dim = 2 (coords) + 4*bands (sin/cos per axis per band)
        #
        # drop_raw_coords=False (default): includes raw grid_i/grid_j -- base behavior unchanged.
        # drop_raw_coords=True: omits them. Measured correlation between grid_i and its own axis's
        # lowest-frequency sine term is -0.77 (matches the classical Fourier/sawtooth decomposition
        # of a linear ramp, dominated by low-frequency sine harmonics with 1/k-decaying weight) --
        # the FFN's own first layer can already reconstruct an approximation of the raw coordinate
        # from the (already mutually orthogonal) sine/cosine harmonics, so keeping both is largely
        # redundant. Everything else in z (cross-axis, cross-frequency, coord-vs-cosine) is already
        # close to orthogonal, verified numerically -- this is the one identified exception.
        emb_dim = (0 if drop_raw_coords else 2) + 4 * bands

        # build the 2D positional encoding grid
        H = W = img_size
        if causal_kernel:
            i_coord = torch.linspace(0, 1, H)
            j_coord = torch.linspace(0, 1, W)
        else:
            # centred on the self tap at (H//2, W//2); same 1.0 total span as above
            i_coord = torch.linspace(-0.5, 0.5, H)
            j_coord = torch.linspace(-0.5, 0.5, W)
        grid_i, grid_j = torch.meshgrid(i_coord, j_coord, indexing='ij')  # (H, W)

        freqs = torch.linspace(1, bands, bands) * 2 * math.pi  # frequency bands

        parts = [] if drop_raw_coords else [grid_i.unsqueeze(-1), grid_j.unsqueeze(-1)]   # raw position coords
        for f in freqs.tolist():
            parts += [
                torch.cos(f * grid_i).unsqueeze(-1),
                torch.sin(f * grid_i).unsqueeze(-1),
                torch.cos(f * grid_j).unsqueeze(-1),
                torch.sin(f * grid_j).unsqueeze(-1),
            ]
        z = torch.cat(parts, dim=-1)   # (H, W, emb_dim)

        if learnable_pe:
            # same trick as original Hyena -- z is an nn.Parameter with a very small lr
            # (1e-5) so it barely drifts from the theoretically motivated sin/cos init
            # allows small per-dataset corrections without throwing away the prior
            # to revert: just set learnable_pe=False, behavior is identical to before
            self.z = nn.Parameter(z)
            self.z._optim = {'lr': 1e-5}  # slow this parameter way down
        else:
            # default: completely fixed buffer, no gradient, base behavior unchanged
            self.register_buffer('z', z)

        # distance from the "self" tap, for the exponential decay window
        # forces kernel to be compact -- same role as Hyena's ExponentialModulation
        # this needs no causal/centred branch of its own: grid_i/grid_j are already zero
        # at the self tap in both modes (index (0,0) when causal, (H//2, W//2) when
        # centred), so the decay peak automatically follows the grid
        dist = torch.sqrt(grid_i ** 2 + grid_j ** 2)   # (H, W)
        self.register_buffer('dist', dist)
        # grid_i/grid_j registered as buffers only when something actually needs them later
        # (decay_type='anisotropic', or learnable_offset -- which needs to recompute dist from
        # a shifted grid rather than read the fixed buffer above). Everything else (every
        # isotropic, learnable_offset=False config -- every model actually trained so far)
        # never gets these buffers at all, exactly matching pre-learnable_offset behavior.
        # persistent=False on top: these are purely deterministic (derived only from
        # img_size/w at construction, never trained), so even when registered they shouldn't
        # be saved/loaded as part of a checkpoint.
        # Root-caused via a real resume crash this session (RuntimeError: missing key(s)
        # ...grid_i/grid_j) after an earlier version of this change registered them
        # unconditionally for every filter -- that broke resuming every already-trained
        # isotropic checkpoint, which never had these keys, and slipped past this session's
        # own param-count-only regression check (buffers don't count toward
        # sum(p.numel() for p in model.parameters())).
        if decay_type == 'anisotropic' or learnable_offset:
            self.register_buffer('grid_i', grid_i, persistent=False)   # (H, W)
            self.register_buffer('grid_j', grid_j, persistent=False)   # (H, W)

        # decay_type='isotropic' (default): one learnable decay rate per channel, applied to
        # the radially-symmetric dist above -- base behavior, unchanged.
        # decay_type='anisotropic': two learnable rates per channel (i-axis, j-axis) instead of
        # one, decay = exp(-sqrt((exp(log_decay_i)*i)^2 + (exp(log_decay_j)*j)^2)) -- a strict
        # generalization, reduces to the isotropic case exactly when the two rates are equal.
        # Motivated by images/detection having genuinely anisotropic statistics (aspect ratios,
        # object orientation) that a radially-symmetric envelope can't represent.
        # decay_type='multiscale': learned mixture of two exponentials at different rates per
        # channel, decay = sigmoid(mix_logit)*exp(-exp(log_decay_short)*dist)
        #                 + (1-sigmoid(mix_logit))*exp(-exp(log_decay_long)*dist)
        # -- reduces to the isotropic case when the two rates are equal (mix weight then
        # irrelevant). Still radially symmetric (uses dist, not grid_i/grid_j) -- this is
        # about scale, not direction, orthogonal to the anisotropic variant above. Motivated
        # by a single channel wanting to represent both short- and long-range structure at
        # once (e.g. small vs. large instances of the same object class) rather than being
        # forced to one characteristic decay length. mix_logit init 0 (sigmoid=0.5, equal
        # blend) so training starts from a neutral mixture, not favoring either scale.
        # decay_type='none': no decay window at all (decay=1 everywhere) -- no params created.
        # Tests whether the compactness constraint itself helps, rather than which shape it
        # takes. The decay window's whole purpose is forcing the kernel toward local/compact
        # support, which works against this architecture's own "global receptive field" premise
        # -- this checks whether that constraint is earning its keep or just an artificial
        # restriction, independent of the shape questions the other variants test.
        if decay_type == 'anisotropic':
            self.log_decay_i = nn.Parameter(torch.zeros(d_model))
            self.log_decay_j = nn.Parameter(torch.zeros(d_model))
        elif decay_type == 'multiscale':
            self.log_decay_short = nn.Parameter(torch.zeros(d_model))
            self.log_decay_long = nn.Parameter(torch.zeros(d_model))
            self.mix_logit = nn.Parameter(torch.zeros(d_model))
        elif decay_type == 'none':
            pass   # no decay parameters at all
        else:
            # learnable decay rate per output channel
            #
            # decay_init='zero' (default): every channel starts at rate=1 (log_decay=0) --
            # base behavior, unchanged. Once trainable (see smart_optimizer fix), channels DO
            # drift apart on their own -- confirmed on a trained checkpoint: rate spread
            # 0.41-3.24 across channels -- but they all start from an identical point and
            # have to find that spread from scratch.
            # decay_init='log_spaced': spreads the d_model channels log-uniformly from
            # rate=0.4 to rate=3.0 at init instead of all starting at rate=1 -- same
            # structured-init principle as S4D's own dt initialization (verified directly in
            # the vendored S4D code: dt is drawn log-uniformly per channel, not identically
            # -- see src/models/sequence/kernels/ssm.py init_dt). Range calibrated directly
            # from the spread already observed empirically once log_decay was allowed to
            # train.
            if decay_init == 'log_spaced':
                init_vals = torch.linspace(math.log(0.4), math.log(3.0), d_model)
            else:
                init_vals = torch.zeros(d_model)
            self.log_decay = nn.Parameter(init_vals)

        # FFN mapping positional encoding to kernel values.
        #
        # kernel_activation='sine' (default): SIREN-style -- a learnable-frequency sine
        # nonlinearity at every layer, which lets the FFN represent high-frequency spatial
        # patterns that a fixed nonlinearity would struggle with. This is what the whole
        # model has used so far (see SineActivation above).
        # kernel_activation='gelu': drops the sine nonlinearity for a standard GELU, relying
        # instead on the Fourier-feature positional encoding (z's cos/sin bands, already
        # built above) to supply the high-frequency content -- same idea as Tancik et al.
        # 2020 ("Fourier Features Let Networks Learn High-Frequency Functions in
        # Low-Dimensional Domains"), which found the encoding does most of the work and a
        # plain MLP on top is enough. Motivated by SIREN's own well-known sensitivity to its
        # frequency parameter's scale/init -- exactly what we found empirically for `freq`
        # (large gradients, likely needs a tuned LR we don't currently have). GELU has no
        # such frequency parameter, so this sidesteps that sensitivity entirely rather than
        # needing to tune around it.
        #
        # use_multi_head_filter=False (default): one shared FFN produces all d_model channels --
        # every channel's spatial kernel is a linear recombination of the same hidden basis
        # (rank <= filter_order). Base behavior, unchanged.
        #
        # use_multi_head_filter=True: d_model // filter_head_dim independent FFNs (same head_dim
        # convention as multi-head attention -- fixed channels-per-head, heads scale with width),
        # each generating filter_head_dim channels from its own basis instead of everyone sharing
        # one. Per-head hidden width is solved exactly (_solve_head_filter_order) so total
        # kernel-FFN params match the single-FFN version's total, not just approximately (the
        # earlier 1/sqrt(n_heads) heuristic only matched the hidden-layer term exactly and drifted
        # at deeper/wider stages, down to 60% of the single-FFN param count at P5) -- this isolates
        # "diversity of basis" from "more/less capacity", which was already tested via filter_order
        # 16->32 and didn't help on its own. Each head also gets a different SineActivation
        # frequency init so heads start from different spectral basins instead of co-adapting into
        # near-duplicates (verified via cosine similarity on trained P2 heads: ~0, i.e. heads do
        # diversify -- the open question this exact matching is meant to isolate is whether that
        # diversity helps once the capacity confound is removed).
        if siren_kernel:
            assert not use_multi_head_filter, "siren_kernel and use_multi_head_filter are mutually exclusive"
            import sys as _siren_sys
            from pathlib import Path as _SirenPath
            _nvsubq_dir = _SirenPath(__file__).parent / 'nvsubquadratic'
            if str(_nvsubq_dir) not in _siren_sys.path:
                _siren_sys.path.insert(0, str(_nvsubq_dir))
            from nvsubquadratic.modules.kernels_nd import SIRENKernelND
            self.siren_kernel = SIRENKernelND(
                data_dim=2, out_dim=d_model, mlp_hidden_dim=32, num_layers=3,
                embedding_dim=32, omega_0=10.0, L_cache=img_size, use_bias=True, hidden_omega_0=1.0,
            )
        elif use_multi_head_filter:
            assert d_model % filter_head_dim == 0, \
                f"d_model ({d_model}) must be divisible by filter_head_dim ({filter_head_dim})"
            n_heads = d_model // filter_head_dim
            head_filter_order = _solve_head_filter_order(
                emb_dim, filter_order, kernel_layers, filter_head_dim, d_model, n_heads)
            self.filter_heads = nn.ModuleList()

            def make_head_act(head_idx):
                if kernel_activation == 'sine':
                    return SineActivation(dim=head_filter_order, w=w * (head_idx + 1), freq_init=freq_init)
                elif kernel_activation == 'damped_sine':
                    return DampedSineActivation(dim=head_filter_order, w=w * (head_idx + 1),
                                                 freq_init=freq_init, scale_init=scale_init)
                else:
                    return nn.GELU()

            for head_idx in range(n_heads):
                # share_kernel_activation=True (default): one activation instance per head,
                # reused at every layer of that head's FFN -- base behavior, unchanged.
                # share_kernel_activation=False: independent instance per layer (same class,
                # identical init) -- isolates "does untying help" from "does a different init
                # help", see HyenaBlock/HyenaRepNCSPELAN4 docstring for the full rationale.
                n_act_calls = kernel_layers + 1
                if share_kernel_activation:
                    head_act = make_head_act(head_idx)
                    head_acts = [head_act] * n_act_calls
                else:
                    head_acts = [make_head_act(head_idx) for _ in range(n_act_calls)]
                head_layers = [nn.Linear(emb_dim, head_filter_order), head_acts[0]]
                for k in range(kernel_layers):
                    head_layers += [nn.Linear(head_filter_order, head_filter_order), head_acts[k + 1]]
                head_layers.append(nn.Linear(head_filter_order, filter_head_dim, bias=False))
                self.filter_heads.append(nn.Sequential(*head_layers))
        else:
            def make_act():
                if kernel_activation == 'sine':
                    return SineActivation(dim=filter_order, w=w, freq_init=freq_init)
                elif kernel_activation == 'damped_sine':
                    return DampedSineActivation(dim=filter_order, w=w, freq_init=freq_init, scale_init=scale_init)
                else:
                    return nn.GELU()

            n_act_calls = kernel_layers + 1
            if share_kernel_activation:
                act = make_act()
                acts = [act] * n_act_calls
            else:
                acts = [make_act() for _ in range(n_act_calls)]
            # first layer's input widens by context_dim when conditioned -- the rest of the FFN
            # (hidden layers, output layer) is untouched, so this is the only param-count change
            # use_input_conditioning introduces.
            ffn_in_dim = emb_dim + context_dim if use_input_conditioning else emb_dim
            layers = [nn.Linear(ffn_in_dim, filter_order), acts[0]]
            for k in range(kernel_layers):
                layers += [nn.Linear(filter_order, filter_order), acts[k + 1]]
            layers.append(nn.Linear(filter_order, d_model, bias=False))
            self.ffn = nn.Sequential(*layers)

    def _analytic_features(self, H, W):
        # Positional features recomputed exactly on the (H, W) grid instead of bilinearly resizing the stored
        # ones. One isotropic coordinate pitch, 1/(max(H,W)-1), is used on both axes: a square map reproduces the
        # stored linspace grid exactly, and a non-square map keeps a circular kernel circular (the per-axis
        # normalisation of the bilinear path squashes the kernel along the shorter axis).
        dev, dt = self.z.device, self.z.dtype
        # 'analytic': pitch tied to the map's longer side; 'fixed_pitch': pitch of the build size, independent of H, W
        L = self.img_size if self.resample == 'fixed_pitch' else max(H, W)
        ii = torch.arange(H, device=dev, dtype=dt)
        jj = torch.arange(W, device=dev, dtype=dt)
        if self.causal_kernel:
            i_coord, j_coord = ii / (L - 1), jj / (L - 1)
        else:
            i_coord, j_coord = (ii - (H - 1) / 2) / (L - 1), (jj - (W - 1) / 2) / (L - 1)
        grid_i, grid_j = torch.meshgrid(i_coord, j_coord, indexing='ij')
        freqs = torch.linspace(1, self.bands, self.bands) * 2 * math.pi
        parts = [] if self.drop_raw_coords else [grid_i.unsqueeze(-1), grid_j.unsqueeze(-1)]
        for f in freqs.tolist():
            parts += [
                torch.cos(f * grid_i).unsqueeze(-1),
                torch.sin(f * grid_i).unsqueeze(-1),
                torch.cos(f * grid_j).unsqueeze(-1),
                torch.sin(f * grid_j).unsqueeze(-1),
            ]
        z = torch.cat(parts, dim=-1)
        dist = torch.sqrt(grid_i ** 2 + grid_j ** 2)
        return z, grid_i, grid_j, dist

    def forward(self, H, W, context=None):
        # Always float32: under fp16/bf16 autocast the sine-MLP's high-frequency phase and the exponential decay would be
        # quantised (Wessels et al.'s kernel generator guards its SIREN the same way). With autocast off (fp32 training,
        # evaluation) this is a no-op, so the kernel is bit-identical to calling _forward directly.
        # context: (B, context_dim) or None. Only used when use_input_conditioning=True -- every
        # existing call site omits it and gets exactly the old behavior.
        with torch.autocast(device_type=self.z.device.type, enabled=False):
            return self._forward(H, W, context)

    def _forward(self, H, W, context=None):
        # resize positional encoding if the feature map size changed (e.g. rectangular input)
        if (H != self.img_size or W != self.img_size) and self.resample in ('analytic', 'fixed_pitch') and not self.learnable_pe:
            z, grid_i, grid_j, dist = self._analytic_features(H, W)
        elif H != self.img_size or W != self.img_size:
            z = F.interpolate(
                self.z.permute(2, 0, 1).unsqueeze(0),    # (1, emb_dim, H0, W0)
                size=(H, W), mode='bilinear', align_corners=False
            ).squeeze(0).permute(1, 2, 0)                # (H, W, emb_dim)
            if self.decay_type == 'anisotropic' or self.learnable_offset:
                grid_i = F.interpolate(
                    self.grid_i.unsqueeze(0).unsqueeze(0), size=(H, W),
                    mode='bilinear', align_corners=False
                ).squeeze()                               # (H, W)
                grid_j = F.interpolate(
                    self.grid_j.unsqueeze(0).unsqueeze(0), size=(H, W),
                    mode='bilinear', align_corners=False
                ).squeeze()                               # (H, W)
            if not self.learnable_offset and self.decay_type != 'anisotropic':
                dist = F.interpolate(
                    self.dist.unsqueeze(0).unsqueeze(0),      # (1, 1, H0, W0)
                    size=(H, W), mode='bilinear', align_corners=False
                ).squeeze()                                   # (H, W)
        else:
            z = self.z
            if self.decay_type == 'anisotropic' or self.learnable_offset:
                grid_i, grid_j = self.grid_i, self.grid_j
            if not self.learnable_offset and self.decay_type != 'anisotropic':
                dist = self.dist

        if self.learnable_offset:
            # shift WHERE the decay is strongest instead of it always being the kernel's own
            # pixel -- bounded via tanh so it can't drift outside the kernel's own grid.
            # Recomputed every forward call (cheap: two scalars, one sqrt over the grid) rather
            # than cached, since the offset is a trained parameter that moves during training.
            offset_i = self.max_offset * torch.tanh(self.offset_i_raw)
            offset_j = self.max_offset * torch.tanh(self.offset_j_raw)
            # eps under the sqrt: sqrt's gradient (x/sqrt(x^2+y^2)) is 0/0 at the exact
            # point grid_i=grid_j=0 -- which the grid always passes through exactly at its
            # own centre pixel before any offset is applied -- so without this the backward
            # pass through dist produces NaN whenever offset_i_raw/offset_j_raw require grad.
            if self.learnable_offset_per_channel:
                # offset_i/offset_j: (d_model,). Broadcast against grid_i/grid_j: (H,W) ->
                # (H,W,1) so each channel gets its own shifted grid -- dist ends up
                # (H,W,d_model) instead of (H,W), carrying the channel dim already baked in
                # (the isotropic decay branch below skips its usual unsqueeze(-1) for this).
                gi = grid_i.unsqueeze(-1) - offset_i
                gj = grid_j.unsqueeze(-1) - offset_j
                dist = torch.sqrt(gi ** 2 + gj ** 2 + 1e-12)   # (H, W, d_model)
            else:
                grid_i = grid_i - offset_i
                grid_j = grid_j - offset_j
                dist = torch.sqrt(grid_i ** 2 + grid_j ** 2 + 1e-12)   # (H, W)

        # generate full-rank 2D kernel from positional encodings
        if self.use_siren_kernel:
            # SIRENKernelND builds its own positional embedding internally from just the grid
            # size -- doesn't use z at all. Returns (kernel, grid); kernel is
            # (1, 2*H-1, 2*W-1, d_model) -- their own deliberate "double-sided, reaches the full
            # extent in each direction" convention (confirmed from SIRENPositionalEmbeddingND's
            # own docstring), NOT (1, H, W, d_model) the way a seq_lens=(H,W) call might suggest.
            # Our own fftconv2d already does its own 2x zero-padding internally and expects a
            # kernel the same (H, W) size as the feature map, so center-crop their wider output
            # down to that size -- the centered crop of a "reaches the full extent both ways"
            # kernel, same centered-kernel convention our own causal_kernel=False grid already
            # uses (batch dim of 1 since no FiLM conditioning is passed; we deliberately don't
            # use it).
            siren_out, _ = self.siren_kernel((H, W))   # (1, 2H-1, 2W-1, d_model)
            start_h, start_w = (H - 1) // 2, (W - 1) // 2
            siren_out = siren_out[:, start_h:start_h + H, start_w:start_w + W, :]
            h = siren_out.squeeze(0)   # (H, W, d_model)
        elif self.use_multi_head_filter:
            h = torch.cat([head(z) for head in self.filter_heads], dim=-1)   # (H, W, d_model)
        elif self.use_input_conditioning:
            # concatenate the per-example context onto z before the FFN -- the kernel becomes
            # a joint function of (position, content) instead of position alone. z is expanded
            # to every example in the batch; context is expanded to every position. nn.Linear
            # (and everything else in self.ffn) operates on the last dim regardless of how many
            # leading dims there are, so no other code in the FFN itself needs to change.
            Bc = context.shape[0]
            z_cond = torch.cat([
                z.unsqueeze(0).expand(Bc, -1, -1, -1),                                   # (B, H, W, emb_dim)
                context.view(Bc, 1, 1, -1).expand(-1, z.shape[0], z.shape[1], -1),        # (B, H, W, context_dim)
            ], dim=-1)   # (B, H, W, emb_dim + context_dim)
            h = self.ffn(z_cond)    # (B, H, W, d_model)
        else:
            h = self.ffn(z)    # (H, W, d_model)

        # exponential decay: kernel values far from (0,0) are suppressed
        if self.decay_type == 'anisotropic':
            # separate learnable rate per axis per channel -- reduces exactly to the
            # isotropic case when log_decay_i == log_decay_j
            # eps inside sqrt: d(sqrt(x))/dx = 1/(2*sqrt(x)) is infinite at x=0, which is
            # hit at the origin (0,0) every forward pass since both terms are exactly zero
            # there regardless of the learned rates -- caused immediate NaN gradients on
            # the very first backward pass. The isotropic version never hits this because
            # its dist is a fixed buffer (no learnable params inside the sqrt to
            # differentiate). eps=1e-8 is small enough not to meaningfully change values.
            dist_aniso = torch.sqrt(
                (self.log_decay_i.exp() * grid_i.unsqueeze(-1)) ** 2
                + (self.log_decay_j.exp() * grid_j.unsqueeze(-1)) ** 2
                + 1e-8
            )   # (H, W, d_model)
            decay = torch.exp(-dist_aniso)
        elif self.decay_type == 'multiscale':
            # learned mixture of two exponentials at different rates -- reduces to isotropic
            # when log_decay_short == log_decay_long
            d = dist.unsqueeze(-1)   # (H, W, 1)
            decay_short = torch.exp(-self.log_decay_short.exp() * d)
            decay_long = torch.exp(-self.log_decay_long.exp() * d)
            mix = torch.sigmoid(self.mix_logit)   # (d_model,)
            decay = mix * decay_short + (1 - mix) * decay_long   # (H, W, d_model)
        elif self.decay_type == 'none':
            # no decay window -- kernel keeps full global support, unmodified by distance
            decay = None
        else:
            # each channel can learn its own decay rate via log_decay
            if self.learnable_offset_per_channel:
                decay = torch.exp(-self.log_decay.exp() * dist)   # dist already (H, W, d_model)
            else:
                decay = torch.exp(-self.log_decay.exp() * dist.unsqueeze(-1))   # (H, W, d_model)
        if decay is not None:
            h = h * decay   # decay (H,W,d_model) broadcasts fine against h (B,H,W,d_model) too

        if self.use_input_conditioning:
            return h.permute(0, 3, 1, 2)   # (B, d_model, H, W) -- per-example kernel
        return h.permute(2, 0, 1)   # (d_model, H, W) -- unchanged, shared across the batch


def set_hyena_resample(model, mode):
    """Set the off-build-size positional resampling mode ('bilinear', 'analytic' or 'fixed_pitch') on every
    Hyena2DFilter in `model`. Returns how many filters were switched. Only affects sizes != the build size."""
    assert mode in ('bilinear', 'analytic', 'fixed_pitch'), mode
    n = 0
    for m in model.modules():
        if isinstance(m, Hyena2DFilter):
            m.resample = mode
            n += 1
    return n


class HyenaBlock(nn.Module):
    """
    Single Hyena-2D block: prenorm -> short_conv -> fftconv -> residual add.

    This is the reusable building block -- no fuse, no skip concat with original
    input. Those belong in the outer wrapper (HyenaNeckConcatPE) so multiple
    blocks can be stacked before the final fuse, same as how S4ND stacks
    SequenceResidualBlocks before the detection head.

    Input and output are both (B, C, H, W) -- channel dim unchanged.
    """
    def __init__(self, c1, img_size=20, filter_order=16, bands=1, kernel_layers=2,
                 bidirectional=True, w=1, use_pe=False, use_gate=False, bi_fusion='add',
                 use_d_skip=False, learnable_pe=False, use_channel_mix_ffn=False,
                 kernel_order=1, gate_order=2, use_multi_head_filter=False, filter_head_dim=32,
                 drop_raw_coords=False, decay_type='isotropic', use_residual_concat=False,
                 kernel_activation='sine', decay_init='zero', freq_init='uniform', scale_init=0.1,
                 share_kernel_activation=True, causal_kernel=True, n_kernels=2, learnable_offset=False,
                 learnable_offset_per_channel=False, local_skip=False, glu_ffn=False, siren_kernel=False,
                 use_input_conditioning=False):
        super().__init__()
        # use_input_conditioning=False (default): every Hyena2DFilter in this block depends
        # only on position, exactly as before -- base behavior, byte-identical. True: this
        # block's own input x is global-average-pooled to a (B, c1) context vector once per
        # forward call and passed to every filter (fwd, bwd, extras alike), so each one's
        # kernel becomes input-dependent -- see Hyena2DFilter's own use_input_conditioning for
        # the actual mechanism. Orthogonal to bidirectional/bi_fusion/gating -- conditioning
        # the kernel generator doesn't care how its output is later fused.
        self.use_input_conditioning = use_input_conditioning
        # local_skip=False (default): short_conv's output directly replaces y, no residual of
        # its own -- base behavior, unchanged. local_skip=True: wraps short_conv in its own
        # residual (y = y + LayerNorm(short_conv(y))), matching Mamba-YOLO's LSBlock having an
        # inner residual around its own local-conv stage that our short_conv lacked (see the
        # HyenaBlock-vs-VSSBlock comparison). short_conv itself keeps its normal (default) init --
        # the "starts as identity" property comes from zero-initing local_norm's own affine
        # weight (gamma) instead, same convention as zero-initing a trailing BatchNorm's gamma
        # in a standard ResNet residual branch, just using LayerNorm (consistent with every other
        # norm in this block; no running-stat buffers, no train/eval mismatch, unlike BatchNorm).
        # LayerNorm's size has to match short_conv's actual channel width, which differs between
        # the gated (n_splits*c1) and ungated (c1) paths below -- set once short_conv exists.
        self.local_skip = local_skip
        # n_kernels: total number of parallel kernels (fwd + bwd + any beyond those two).
        # default 2 reproduces existing behavior byte-for-byte (every formula below reduces
        # to today's exact expression when n_kernels=2). Only meaningful with use_gate=True
        # and bidirectional=True; asserted below rather than silently ignored.
        self.n_kernels = n_kernels
        if n_kernels > 2:
            assert use_gate and bidirectional, (
                "n_kernels>2 requires use_gate=True and bidirectional=True "
                "(the ungated/non-bidirectional paths aren't generalized for it)"
            )
        # causal_kernel=True (default) reproduces existing behaviour exactly; False makes
        # the FFT conv two-sided in both axes. Threaded to BOTH the filters (which centre
        # their positional grid/decay) and every fftconv2d call (which centres its crop) --
        # these must agree or the kernel's decay peak is misaligned with its self tap.
        self.causal_kernel = causal_kernel
        self.bidirectional = bidirectional
        self.use_pe = use_pe
        self.use_gate = use_gate
        self.kernel_order = kernel_order  # FFT conv passes (ungated path)
        self.gate_order = gate_order      # Hyena-style: gate_order-1 gate→FFT pairs + 1 final gate

        assert bi_fusion in ('add', 'concat', 'gated', 'gated_prenorm', 'bilinear'), \
            f"bi_fusion must be 'add', 'concat', 'gated', 'gated_prenorm' or 'bilinear', got '{bi_fusion}'"
        if bi_fusion in ('gated', 'gated_prenorm'):
            assert n_kernels == 2, (
                "bi_fusion='gated'/'gated_prenorm' is only implemented for the fwd/bwd pair "
                "(n_kernels=2) -- a sigmoid gate expresses a convex combination between exactly "
                "two branches (gate*fwd + (1-gate)*bwd), generalizing to n_kernels>2 would need "
                "a softmax over N branches instead, a different mechanism, not yet built."
            )
        if bi_fusion == 'bilinear':
            assert n_kernels == 2, (
                "bi_fusion='bilinear' is only implemented for the fwd/bwd pair (n_kernels=2) -- "
                "the Hadamard term y_fwd*y_bwd is a pairwise product, generalizing to n_kernels>2 "
                "would need all pairwise products (or an outer product), not yet built."
            )
        self.bi_fusion = bi_fusion
        self.use_d_skip = use_d_skip

        # residual concat: same upgrade bi_fusion='concat' already validated for combining
        # fwd/bwd directions (learned, per-channel-adaptive mix beats a fixed 1:1 sum) -- here
        # applied to the block's own residual (processed output vs. pre-block input) instead.
        # use_residual_concat=False (default): plain y = y + residual, base behavior unchanged
        self.use_residual_concat = use_residual_concat
        if use_residual_concat:
            self.fuse_residual = nn.Conv2d(2 * c1, c1, kernel_size=1)
            self.residual_norm = nn.LayerNorm(2 * c1)

        # D skip: learnable per-channel direct feedthrough, same as SSM's D matrix
        # zero-init so at the start of training it contributes nothing -- base behavior preserved
        # both S4ND and Hyena have this (S4ND calls it self.D, Hyena calls it bias)
        if use_d_skip:
            self.D = nn.Parameter(torch.zeros(c1))

        # channel mixing FFN: LayerNorm -> Conv1x1(C->4C) -> GELU -> Conv1x1(4C->C)
        # same as transformer FFN / S4ND output_linear / MambND feedforward_channels
        # mixes channels at each spatial position after the global conv -- orthogonal to
        # our spatial mixing (the full-rank kernel handles positions, this handles channels)
        # use_channel_mix_ffn=False (default): disabled, base neck behavior unchanged
        # use_channel_mix_ffn=True: needed for backbone use where no prior channel mixing exists
        self.use_channel_mix_ffn = use_channel_mix_ffn
        # glu_ffn=False (default): plain 2-layer MLP (Conv1x1->GELU->Conv1x1), unchanged.
        # glu_ffn=True: pure SwiGLU (Shazeer 2020, "GLU Variants Improve Transformer") -- fc1
        # produces 2*hidden channels, split into (a, v); SiLU(a)*v gates v multiplicatively;
        # fc2 projects back to c1. hidden = round(2 * (4*c1) / 3), the standard SwiGLU
        # param-compensation ratio that keeps the two linear layers' total params equal to the
        # plain 4x MLP above (both reduce to exactly 8*c1^2). Deliberately NO depthwise conv --
        # Mamba-YOLO's own RGBlock bundles one in (dwconv(a)+a before gating), but that's a
        # separate ingredient on top of GLU, not part of what GLU itself is; bundling it in
        # here would confound two variables in one flag, the same mistake avoided for
        # local_skip. If the dwconv addition is still worth testing, it should be its own
        # separate flag on top of this, not folded into glu_ffn. No zero-init gating here,
        # unlike local_skip: channel_mix_ffn's own plain version has never needed one
        # (unconditionally present, normal init, trained successfully since early in this
        # project) -- glu_ffn follows that same established precedent rather than local_skip's.
        self.glu_ffn = glu_ffn
        if use_channel_mix_ffn:
            self.channel_mix_norm = nn.LayerNorm(c1)
            if glu_ffn:
                hidden = round(2 * (4 * c1) / 3)
                self.ffn_fc1 = nn.Conv2d(c1, 2 * hidden, kernel_size=1)
                self.ffn_fc2 = nn.Conv2d(hidden, c1, kernel_size=1)
            else:
                self.channel_mix_ffn = nn.Sequential(
                    nn.Conv2d(c1, 4 * c1, kernel_size=1),   # expand channels 4x
                    nn.GELU(),
                    nn.Conv2d(4 * c1, c1, kernel_size=1),   # contract back to c1
                )

        # when bi_fusion='concat' we need a 1x1 conv to project N*C -> C after combining
        # all kernel outputs -- only created when bidirectional=True. N = n_kernels
        # (fwd + bwd + any beyond those two); n_kernels=2 gives N=2, identical to before.
        # fuse_norm stabilizes FFT output scale before the learned fusion to prevent collapse
        n_bi_kernels = n_kernels
        if bidirectional and bi_fusion == 'concat':
            self.fuse_bi = nn.Conv2d(n_bi_kernels * c1, c1, kernel_size=1)
            self.fuse_norm = nn.LayerNorm(n_bi_kernels * c1)
        elif bidirectional and bi_fusion in ('gated', 'gated_prenorm'):
            # 'concat' always applies the SAME learned N*C->C weight matrix at every spatial
            # position -- a fixed, content-independent linear recombination of fwd+bwd. 'gated'
            # instead lets the recombination itself be content-dependent: a per-position,
            # per-channel sigmoid gate decides how much of fwd vs. bwd to use right here, rather
            # than mixing fwd and bwd across channels with one global weight matrix. This is a
            # Mixture-of-Experts-style combination (Jacobs et al. 1991; Shazeer et al. 2017) of
            # two already content-independent kernels, not kernel-level conditioning (that's
            # use_input_conditioning, a different and empirically worse mechanism -- see the
            # design discussion this was separated from) -- fwd/bwd stay pure functions of
            # position only; only their combination weight varies by position and content.
            # fuse_gate is the same shape as fuse_bi (same param count, so this isolates the
            # fusion RULE as the single changed variable, not capacity) but zero-initialized
            # (weight=0, bias=0) so sigmoid(0)=0.5 everywhere at step 0 -- training starts at the
            # plain unweighted average of fwd and bwd, same zero-init-to-no-op discipline as
            # learnable_offset, and lets training move away from that only if a content-dependent
            # blend actually helps. Reuses fuse_norm for the same FFT-output-scale stabilization
            # the concat path already needs (see the post_fft_norm comment below for why) -- this
            # is only for computing the gate itself, identical for both variants below.
            self.fuse_gate = nn.Conv2d(n_bi_kernels * c1, c1, kernel_size=1)
            nn.init.zeros_(self.fuse_gate.weight)
            nn.init.zeros_(self.fuse_gate.bias)
            self.fuse_norm = nn.LayerNorm(n_bi_kernels * c1)
            if bi_fusion == 'gated':
                # Found via HYENA_NAN_HUNT on a real training run (gelan-ts-hyena-backbone-
                # cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion, job 27094639): loss went
                # permanently NaN at epoch 0 batch 114. Root cause -- unlike 'concat' (normalizes
                # y_fwd/y_bwd BEFORE the learned fuse_bi projection) and 'add' (normalizes the
                # raw sum via post_fft_norm immediately AFTER combining, added after an earlier,
                # separate real incident -- see the post_fft_norm comment below), the gated
                # combination used the RAW y_fwd/y_bwd directly as the block's output with no
                # normalization at all. fftconv2d's own docstring already documents that its
                # output "can be legitimately large but finite in fp32 -- exceeding fp16's
                # +-65504 range" -- confirmed by the nan hunt: out_proj's output had 8/26,214,400
                # non-finite values, and replaying the same input through the same op forced to
                # fp32 came back fully finite (max_abs=1.7e4), i.e. an fp16-range overflow, not a
                # genuine NaN already present in fp32. gate_out_norm normalizes the gated
                # combination immediately after it's computed -- same principle as post_fft_norm,
                # applied to a gated sum instead of a plain one. This is "Option B" (normalize
                # AFTER combining): keeps each branch's raw relative magnitude available to the
                # gated mix (unlike normalizing each branch individually beforehand, which would
                # throw that information away before the gate ever sees it), then bounds the
                # result once, immediately, before it reaches anything fp16-sensitive downstream.
                self.gate_out_norm = nn.LayerNorm(c1)
            else:
                # bi_fusion == 'gated_prenorm': "Option A" -- normalize each branch
                # INDEPENDENTLY before combining, so the gated mix itself is a convex combination
                # (gate + (1-gate) = 1, both in [0,1]) of two already-bounded quantities. This is
                # provably bounded (a convex combination can never exceed the larger of its two
                # inputs) rather than only empirically so like 'gated'/'concat' are -- but it
                # also discards each branch's raw magnitude before the gate ever uses it, unlike
                # 'gated', which keeps that information through the combination and only bounds
                # the result afterward. Separate per-branch norms (not a shared one) since fwd
                # and bwd are independently-initialized, independently-learned kernels with no
                # reason to share the same normalization statistics.
                self.branch_norm_fwd = nn.LayerNorm(c1)
                self.branch_norm_bwd = nn.LayerNorm(c1)
        elif bidirectional and bi_fusion == 'bilinear':
            # Motivation (follows the closed, negative gated-bi_fusion ablation -- see memory
            # project_gatedbifusion_ablation_result.md): that MoE-style sigmoid gate is still an
            # AFFINE/convex combination of fwd and bwd (gate*fwd + (1-gate)*bwd) -- a strict
            # superset of 'concat's fixed linear combination, and it didn't help, suggesting more
            # affine expressivity isn't the bottleneck. 'bilinear' instead adds a genuinely
            # different primitive: the elementwise (Hadamard) product y_fwd*y_bwd, concatenated
            # alongside y_fwd/y_bwd themselves before the learned projection. This is the
            # diagonal of a full bilinear/outer-product pooling (Lin et al. 2015, "Bilinear CNNs
            # for Fine-Grained Visual Recognition"; Gao et al. 2016, "Compact Bilinear Pooling")
            # over two independently-learned feature extractors on the same spatial region --
            # captures joint fwd/bwd feature co-occurrence that no affine combination of fwd and
            # bwd alone can express, regardless of how that combination is weighted.
            # (H3's forward/backward Hadamard product was considered as a precedent and rejected
            # as the wrong analogy: H3 multiplies complementary causal contexts of the SAME scan
            # (t'<=t vs t'>=t), whereas here fwd/bwd share identical spatial context and differ
            # only in independently-initialized kernel weights -- bilinear pooling's "two
            # different feature extractors over the same region" framing is the correct fit.)
            self.fuse_bi_bilinear = nn.Conv2d(3 * c1, c1, kernel_size=1)
            # Zero-init (weight AND bias) so this new path starts as a true no-op: y=0 here, then
            # y*x0 (gated variant) or the plain residual add (ungated variant) both reduce to
            # output=residual, i.e. the whole block starts as identity -- same zero-init-to-no-op
            # discipline used elsewhere in this block (D skip, pos_embed, fuse_gate, local_skip's
            # local_norm gamma). Training can only move away from identity if this mechanism
            # earns its keep, same discipline as those.
            nn.init.zeros_(self.fuse_bi_bilinear.weight)
            nn.init.zeros_(self.fuse_bi_bilinear.bias)
            self.fuse_norm = nn.LayerNorm(3 * c1)
        else:
            # concat+fuse_norm is skipped here (single kernel, or bi_fusion='add'), so without this
            # there is NO normalization anywhere between the raw FFT-conv output and the rest of the
            # fp16-autocast graph. A real training run (gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir,
            # AMP, batch=64, real COCO) hit exactly this gap: one unnormalized overflow event corrupted
            # a BatchNorm running-stat buffer (GradScaler only guards against bad *gradients*, not a
            # NaN-producing forward pass poisoning BN buffers), and the whole model went permanently
            # NaN by epoch 23. post_fft_norm restores the same implicit stabilization checkpoint that
            # fuse_norm already provides for the concat path.
            #
            # post_fft_proj: concat's fuse_bi (N*C->C) is a learned transformation required by
            # necessity (concat doubles channel width, something has to project back to C). add/
            # bidirectional=False have no such width mismatch, so nothing structurally requires a
            # conv here -- but without one, these paths get strictly less learned capacity at this
            # step than concat does (LayerNorm only vs LayerNorm+learned mixing), confounding any
            # comparison between kernel counts with "does the extra conv's capacity help" instead.
            # A plain C->C 1x1 conv closes that gap so all three arms share the same post-fusion
            # structure and only kernel count differs.
            self.post_fft_norm = nn.LayerNorm(c1)
            self.post_fft_proj = nn.Conv2d(c1, c1, kernel_size=1)

        # learnable 2D positional embedding -- zero-init so training starts identical to no-PE
        if use_pe:
            self.pos_embed = nn.Parameter(torch.zeros(1, c1, img_size, img_size))

        # prenorm: LayerNorm over channel dim per spatial position (same as S4ND's prenorm=True)
        self.norm = nn.LayerNorm(c1)

        if use_gate:
            # gated path: gate_order-1 gate→FFT pairs + 1 final gate (Hyena convention)
            # gate_order=2 (default): gate→FFT→final_gate       (1 pair)
            # gate_order=3:           gate→FFT→gate→FFT→final_gate (2 pairs)
            # gate_order < 2 means 0 FFT convs — degenerate, not useful
            assert gate_order >= 2, f"gate_order must be >= 2 when use_gate=True (got {gate_order})"
            n_gate_pairs = gate_order - 1
            # n_bi_kernels (= n_kernels, computed above) replaces the old hardcoded
            # 2x -- n_kernels=2 gives n_bi_kernels=2, so this reduces to exactly
            # 2 + 2*n_gate_pairs, identical to before.
            n_splits = (2 + n_bi_kernels * n_gate_pairs) if bidirectional else (2 + n_gate_pairs)
            self.in_proj = nn.Conv2d(c1, n_splits * c1, kernel_size=1)
            self.out_proj = nn.Conv2d(c1, c1, kernel_size=1)
            self.short_conv = nn.Conv2d(n_splits * c1, n_splits * c1,
                                        kernel_size=3, padding=1, groups=n_splits * c1)
            if local_skip:
                self.local_norm = nn.LayerNorm(n_splits * c1)
                nn.init.zeros_(self.local_norm.weight)   # bias already 0 by default
            # scaffolding for gate_order>2: LayerNorm between successive gate->FFT cycles,
            # giving each extra cycle the fresh normalization context that stacked Transformer
            # layers get but sequential depth within one block otherwise lacks. No-op at the
            # default gate_order=2 (n_gate_pairs=1 -> 0 inter-cycle norms needed).
            n_inter_norms = max(0, n_gate_pairs - 1)
            self.inter_gate_norm_fwd = nn.ModuleList([nn.LayerNorm(c1) for _ in range(n_inter_norms)])
            if bidirectional:
                self.inter_gate_norm_bwd = nn.ModuleList([nn.LayerNorm(c1) for _ in range(n_inter_norms)])
                # one inter-norm group per extra kernel, same structure as fwd/bwd's own.
                # n_kernels=2 -> empty ModuleList, no-op.
                self.inter_gate_norm_extra = nn.ModuleList([
                    nn.ModuleList([nn.LayerNorm(c1) for _ in range(n_inter_norms)])
                    for _ in range(n_kernels - 2)
                ])
        else:
            # no gating: short conv only processes c1 channels
            self.short_conv = nn.Conv2d(c1, c1, kernel_size=3, padding=1, groups=c1)
            if local_skip:
                self.local_norm = nn.LayerNorm(c1)
                nn.init.zeros_(self.local_norm.weight)

        # filters: gate_order-1 for gated path (one per gate→FFT pair), kernel_order for ungated
        # defaults (gate_order=2, kernel_order=1): 1 filter each — identical to previous behavior
        n_filters = (gate_order - 1) if use_gate else kernel_order
        self.hyena_filters_fwd = nn.ModuleList([
            Hyena2DFilter(
                d_model=c1, img_size=img_size, bands=bands,
                filter_order=filter_order, kernel_layers=kernel_layers,
                w=w, learnable_pe=learnable_pe,
                use_multi_head_filter=use_multi_head_filter, filter_head_dim=filter_head_dim,
                drop_raw_coords=drop_raw_coords, decay_type=decay_type,
                kernel_activation=kernel_activation, decay_init=decay_init, freq_init=freq_init,
                scale_init=scale_init, share_kernel_activation=share_kernel_activation,
                causal_kernel=causal_kernel, learnable_offset=learnable_offset,
                learnable_offset_per_channel=learnable_offset_per_channel,
                siren_kernel=siren_kernel,
                use_input_conditioning=use_input_conditioning, context_dim=2 * c1,
            ) for _ in range(n_filters)
        ])
        if bidirectional:
            self.hyena_filters_bwd = nn.ModuleList([
                Hyena2DFilter(
                    d_model=c1, img_size=img_size, bands=bands,
                    filter_order=filter_order, kernel_layers=kernel_layers,
                    w=w, learnable_pe=learnable_pe,
                    use_multi_head_filter=use_multi_head_filter, filter_head_dim=filter_head_dim,
                    drop_raw_coords=drop_raw_coords, decay_type=decay_type,
                    kernel_activation=kernel_activation, decay_init=decay_init, freq_init=freq_init,
                    scale_init=scale_init, share_kernel_activation=share_kernel_activation,
                    causal_kernel=causal_kernel, learnable_offset=learnable_offset,
                    learnable_offset_per_channel=learnable_offset_per_channel,
                    siren_kernel=siren_kernel,
                    use_input_conditioning=use_input_conditioning, context_dim=2 * c1,
                ) for _ in range(n_filters)
            ])
            # n_kernels-2 additional kernel-groups beyond fwd/bwd, same construction as
            # both -- each is its own independently-initialized Hyena2DFilter set, same as
            # how fwd and bwd already differ only by independent random init (not by any
            # genuine directionality, per the earlier discussion). n_kernels=2 ->
            # empty ModuleList, no-op, identical to before.
            self.hyena_filters_extra = nn.ModuleList([
                nn.ModuleList([
                    Hyena2DFilter(
                        d_model=c1, img_size=img_size, bands=bands,
                        filter_order=filter_order, kernel_layers=kernel_layers,
                        w=w, learnable_pe=learnable_pe,
                        use_multi_head_filter=use_multi_head_filter, filter_head_dim=filter_head_dim,
                        drop_raw_coords=drop_raw_coords, decay_type=decay_type,
                        kernel_activation=kernel_activation, decay_init=decay_init, freq_init=freq_init,
                        scale_init=scale_init, share_kernel_activation=share_kernel_activation,
                        causal_kernel=causal_kernel, learnable_offset=learnable_offset,
                        learnable_offset_per_channel=learnable_offset_per_channel,
                        siren_kernel=siren_kernel,
                        use_input_conditioning=use_input_conditioning, context_dim=2 * c1,
                    ) for _ in range(n_filters)
                ]) for _ in range(n_kernels - 2)
            ])


    def forward(self, x):
        B, C, H, W = x.shape

        # use_input_conditioning=False (default): context stays None, every filter call below
        # gets context=None exactly as before -- byte-identical. True: pool this block's own
        # (pre-PE, pre-norm) input once per forward call, reused by every filter (fwd, bwd,
        # extras) so they all see the same content summary. mean+max (not mean alone): mean
        # discards contrast/peak info that a same-mean-different-variance feature map would
        # still carry; concatenating max recovers that at zero extra params. mean-only is a
        # reachable special case of mean+max (the FFN's first layer can learn to zero the max
        # half), so this is the strictly more informative experiment to run first -- see the
        # design discussion this was added from.
        context = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1) if self.use_input_conditioning else None   # (B, 2*C) or None

        # add learnable 2D PE -- skip concat below uses original x (no PE)
        if self.use_pe:
            pos = F.interpolate(self.pos_embed, size=(H, W), mode='bilinear', align_corners=False)
            x_in = x + pos
        else:
            x_in = x

        residual = x_in

        # prenorm: permute to (B, H, W, C) for LayerNorm then back
        y = self.norm(x_in.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        if self.use_gate:
            in_proj_input = y
            y = self.in_proj(y)       # (B, n_splits*C, H, W)
            y = _nan_hunt_check(y, 'in_proj', self.in_proj, in_proj_input)
            short_conv_input = y
            if self.local_skip:
                conv_out = self.short_conv(short_conv_input)
                y = short_conv_input + self.local_norm(conv_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                y = self.short_conv(y)    # (B, n_splits*C, H, W)
            y = _nan_hunt_check(y, 'short_conv', self.short_conv, short_conv_input)

            D = self.D if self.use_d_skip else None
            n_gate_pairs = self.gate_order - 1
            if self.bidirectional:
                # split: x0 | (gate_order-1) fwd gates | (gate_order-1) bwd gates |
                #        (gate_order-1) gates per extra kernel (n_kernels=2: none) | v
                # gate_order=2, n_kernels=2 (default): (x0, x_fwd1, x_bwd1, v) -- identical to before
                n_bi_kernels = self.n_kernels
                chunks = y.chunk(2 + n_bi_kernels * n_gate_pairs, dim=1)
                x0     = F.silu(chunks[0])
                x_fwds = [F.silu(chunks[1 + o]) for o in range(n_gate_pairs)]
                x_bwds = [F.silu(chunks[1 + n_gate_pairs + o]) for o in range(n_gate_pairs)]
                # n_kernels=2 -> x_extras=[] and the loops below never run, identical to before
                x_extras = [
                    [F.silu(chunks[1 + (2 + k) * n_gate_pairs + o]) for o in range(n_gate_pairs)]
                    for k in range(self.n_kernels - 2)
                ]
                v      = chunks[-1]

                y_fwd = v
                for o in range(n_gate_pairs):
                    y_fwd = fftconv2d(y_fwd * x_fwds[o], self.hyena_filters_fwd[o](H, W, context=context), D, causal=self.causal_kernel)
                    if o < n_gate_pairs - 1:
                        y_fwd = self.inter_gate_norm_fwd[o](y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                y_bwd = v
                for o in range(n_gate_pairs):
                    y_bwd = fftconv2d(y_bwd * x_bwds[o], self.hyena_filters_bwd[o](H, W, context=context), D, causal=self.causal_kernel)
                    if o < n_gate_pairs - 1:
                        y_bwd = self.inter_gate_norm_bwd[o](y_bwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                y_extras = []
                for k in range(self.n_kernels - 2):
                    y_extra = v
                    for o in range(n_gate_pairs):
                        y_extra = fftconv2d(y_extra * x_extras[k][o], self.hyena_filters_extra[k][o](H, W, context=context), D, causal=self.causal_kernel)
                        if o < n_gate_pairs - 1:
                            y_extra = self.inter_gate_norm_extra[k][o](y_extra.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y_extras.append(y_extra)

                y_fwd = _nan_hunt_check(y_fwd, 'y_fwd (post-fftconv2d)')
                y_bwd = _nan_hunt_check(y_bwd, 'y_bwd (post-fftconv2d)')
                for ki, y_extra in enumerate(y_extras):
                    y_extras[ki] = _nan_hunt_check(y_extra, f'y_extra[{ki}] (post-fftconv2d)')

                if self.bi_fusion == 'concat':
                    cat_feat = torch.cat([y_fwd, y_bwd] + y_extras, dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    cat_feat = _nan_hunt_check(cat_feat, 'fuse_norm')
                    fuse_bi_input = cat_feat
                    y = self.fuse_bi(cat_feat)
                    y = _nan_hunt_check(y, 'fuse_bi', self.fuse_bi, fuse_bi_input)
                elif self.bi_fusion == 'gated':
                    # n_kernels==2 asserted in __init__, so y_extras is always empty here
                    cat_feat = torch.cat([y_fwd, y_bwd], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    cat_feat = _nan_hunt_check(cat_feat, 'fuse_norm')
                    gate = torch.sigmoid(self.fuse_gate(cat_feat))
                    y = gate * y_fwd + (1 - gate) * y_bwd
                    y = _nan_hunt_check(y, 'fuse_gate', self.fuse_gate, cat_feat)
                    # Option B fix (see gate_out_norm comment in __init__): bound the gated
                    # combination's magnitude immediately, same principle as post_fft_norm for
                    # 'add', before it reaches out_proj.
                    y = self.gate_out_norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y = _nan_hunt_check(y, 'gate_out_norm')
                elif self.bi_fusion == 'gated_prenorm':
                    # n_kernels==2 asserted in __init__, so y_extras is always empty here
                    cat_feat = torch.cat([y_fwd, y_bwd], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    cat_feat = _nan_hunt_check(cat_feat, 'fuse_norm')
                    gate = torch.sigmoid(self.fuse_gate(cat_feat))
                    # Option A: normalize each branch independently BEFORE combining, so the
                    # gated mix is a convex combination of two already-bounded quantities.
                    y_fwd_n = self.branch_norm_fwd(y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y_bwd_n = self.branch_norm_bwd(y_bwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y = gate * y_fwd_n + (1 - gate) * y_bwd_n
                    y = _nan_hunt_check(y, 'gated_prenorm_combine')
                elif self.bi_fusion == 'bilinear':
                    # n_kernels==2 asserted in __init__, so y_extras is always empty here
                    mult_feat = y_fwd * y_bwd
                    cat_feat = torch.cat([y_fwd, y_bwd, mult_feat], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    cat_feat = _nan_hunt_check(cat_feat, 'fuse_norm')
                    fuse_bi_input = cat_feat
                    y = self.fuse_bi_bilinear(cat_feat)
                    y = _nan_hunt_check(y, 'fuse_bi_bilinear', self.fuse_bi_bilinear, fuse_bi_input)
                else:
                    y = y_fwd + y_bwd
                    for y_extra in y_extras:
                        y = y + y_extra
                    y_normed = self.post_fft_norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y_normed = _nan_hunt_check(y_normed, 'post_fft_norm')
                    y = self.post_fft_proj(y_normed)
                    y = _nan_hunt_check(y, 'post_fft_proj', self.post_fft_proj, y_normed)
            else:
                # split: x0 | (gate_order-1) gates | v
                # gate_order=2 (default): (x0, x1, v) -- identical to before
                chunks = y.chunk(2 + n_gate_pairs, dim=1)
                x0      = F.silu(chunks[0])
                x_gates = [F.silu(chunks[1 + o]) for o in range(n_gate_pairs)]
                v       = chunks[-1]

                y_fwd = v
                for o in range(n_gate_pairs):
                    y_fwd = fftconv2d(y_fwd * x_gates[o], self.hyena_filters_fwd[o](H, W, context=context), D, causal=self.causal_kernel)
                    if o < n_gate_pairs - 1:
                        y_fwd = self.inter_gate_norm_fwd[o](y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                y = self.post_fft_proj(self.post_fft_norm(y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

            # x0 is the final gate -- gives the operator its non-linear character
            y = y * x0
            y = _nan_hunt_check(y, 'y*x0 (final gate)')
            # y = F.gelu(y)  # optional GELU after gating (commented out, marginal difference)
            out_proj_input = y
            y = self.out_proj(y)
            y = _nan_hunt_check(y, 'out_proj', self.out_proj, out_proj_input)

        else:
            if self.local_skip:
                short_conv_input = y
                conv_out = self.short_conv(short_conv_input)
                y = short_conv_input + self.local_norm(conv_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                y = self.short_conv(y)
            D = self.D if self.use_d_skip else None

            # kernel_order FFT conv passes chained without gates -- kernel_order=1 identical to before
            y_fwd = y
            for o in range(self.kernel_order):
                y_fwd = fftconv2d(y_fwd, self.hyena_filters_fwd[o](H, W, context=context), D, causal=self.causal_kernel)

            if self.bidirectional:
                y_bwd = y
                for o in range(self.kernel_order):
                    y_bwd = fftconv2d(y_bwd, self.hyena_filters_bwd[o](H, W, context=context), D, causal=self.causal_kernel)
                if self.bi_fusion == 'concat':
                    cat_feat = torch.cat([y_fwd, y_bwd], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y = self.fuse_bi(cat_feat)
                elif self.bi_fusion == 'gated':
                    cat_feat = torch.cat([y_fwd, y_bwd], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    gate = torch.sigmoid(self.fuse_gate(cat_feat))
                    y = gate * y_fwd + (1 - gate) * y_bwd
                    y = self.gate_out_norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                elif self.bi_fusion == 'gated_prenorm':
                    cat_feat = torch.cat([y_fwd, y_bwd], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    gate = torch.sigmoid(self.fuse_gate(cat_feat))
                    y_fwd_n = self.branch_norm_fwd(y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y_bwd_n = self.branch_norm_bwd(y_bwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y = gate * y_fwd_n + (1 - gate) * y_bwd_n
                elif self.bi_fusion == 'bilinear':
                    mult_feat = y_fwd * y_bwd
                    cat_feat = torch.cat([y_fwd, y_bwd, mult_feat], dim=1)
                    cat_feat = self.fuse_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                    y = self.fuse_bi_bilinear(cat_feat)
                else:
                    y = y_fwd + y_bwd
                    y = self.post_fft_proj(self.post_fft_norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
            else:
                y = self.post_fft_proj(self.post_fft_norm(y_fwd.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

            # y = F.gelu(y)  # optional GELU (commented out, marginal difference)

        if self.use_residual_concat:
            # learned, per-channel-adaptive combination instead of a fixed 1:1 sum
            cat_feat = torch.cat([y, residual], dim=1)
            cat_feat = self.residual_norm(cat_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            y = self.fuse_residual(cat_feat)
        else:
            # additive residual: x = x + block(norm(x)), same as ViT wrapper
            y = y + residual
        y = _nan_hunt_check(y, 'residual_add')

        # channel mixing FFN -- applied after residual, same pattern as S4ND/MambND/Hyena
        # prenorm -> expand -> GELU -> contract -> residual add
        # if use_channel_mix_ffn=False (default) this is skipped entirely, base behavior preserved
        if self.use_channel_mix_ffn:
            ffn_input = self.channel_mix_norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            ffn_input = _nan_hunt_check(ffn_input, 'channel_mix_norm')
            if self.glu_ffn:
                a, v = self.ffn_fc1(ffn_input).chunk(2, dim=1)
                gated = F.silu(a) * v
                ffn_out = self.ffn_fc2(gated)
                ffn_out = _nan_hunt_check(ffn_out, 'channel_mix_ffn', self.ffn_fc2, gated)
            else:
                ffn_out = self.channel_mix_ffn(ffn_input)
                ffn_out = _nan_hunt_check(ffn_out, 'channel_mix_ffn', self.channel_mix_ffn, ffn_input)
            y = y + ffn_out

        return y


class HyenaNeckConcatPE(nn.Module):
    """
    Hyena-2D neck module -- drop-in replacement for S4NDNeckConcatPE.

    Wraps n_blocks HyenaBlocks (default 1) followed by a single skip concat
    with the original FPN features and a 1x1 fuse conv. With n_blocks=1 the
    behavior is identical to the original single-block design.

    Stacking multiple blocks (n_blocks > 1) follows S4ND's SequenceResidualBlock
    pattern -- each block does prenorm -> conv -> residual, and the fuse only
    happens once at the very end after all blocks have processed the features.

    Args match S4NDNeckConcatPE style so it works as a YAML drop-in:
      c1, c2, img_size, filter_order, bands, kernel_layers, bidirectional, w,
      use_pe, use_gate, bi_fusion, use_d_skip, learnable_pe, n_blocks
    """
    def __init__(self, c1, c2, img_size=20, filter_order=16, bands=1, kernel_layers=2,
                 bidirectional=True, w=1, use_pe=False, use_gate=False, bi_fusion='add',
                 use_d_skip=False, learnable_pe=False, n_blocks=1, use_channel_mix_ffn=False,
                 kernel_order=1, gate_order=2):
        super().__init__()

        # stack n_blocks independent HyenaBlocks -- each has its own parameters
        # with n_blocks=1 (default) this is identical to the old single-block design
        self.blocks = nn.ModuleList([
            HyenaBlock(
                c1=c1, img_size=img_size, filter_order=filter_order, bands=bands,
                kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
                use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
                use_d_skip=use_d_skip, learnable_pe=learnable_pe,
                use_channel_mix_ffn=use_channel_mix_ffn,
                kernel_order=kernel_order, gate_order=gate_order,
            )
            for _ in range(n_blocks)
        ])

        # fuse happens once at the end -- gives detection head access to both
        # global-context-enriched features and the raw FPN features separately
        self.fuse = nn.Conv2d(c1 + c1, c2, kernel_size=1)

    def forward(self, x):
        # keep original FPN features for the skip concat at the end
        x_orig = x

        # pass through all blocks sequentially -- each block does its own
        # prenorm + conv + residual, output feeds into the next block
        y = x
        for block in self.blocks:
            y = block(y)

        # concat enriched features with original FPN features and fuse
        return self.fuse(torch.cat([y, x_orig], dim=1))


class HyenaRepNCSPELAN4(nn.Module):
    """
    RepNCSPELAN4 with an added parallel HyenaBlock branch -- for placing Hyena
    inside the FPN/PAN neck without losing RepNCSPELAN4's own local-refinement
    capacity, unlike a flat Conv+HyenaBlock swap.

    Motivation: a flat swap (Conv(1x1) + single HyenaBlock replacing the whole
    RepNCSPELAN4) was measured at -2.1pt mAP@0.5:0.95 vs the Hyena-backbone-alone
    baseline -- the worst result in the whole backbone/neck ablation series.
    Comparing RepNCSPELAN4 (local CSP cascade, concat+fuse aggregation) against
    Mamba-YOLO's VSSBlock/XSSBlock (local LSBlock + global SS2D, residual-add
    aggregation) shows the flat swap is missing something both reference designs
    share: combining more than one processed view of the input, not just
    replacing local conv with a global op outright.

    cv1/cv2/cv3/cv4 here are BYTE-IDENTICAL to RepNCSPELAN4 -- nothing removed.
    cv_hyena is a new parallel branch reading y[1], the same raw split cv2
    starts from, so the CNN cascade and the Hyena branch are two independent
    views of identical information, not views built from different amounts of
    it. use_channel_mix_ffn=True inside cv_hyena because the FFT long-conv is
    per-channel/depthwise, same reason Mamba-YOLO needs RGBlock after SS2D.
    Aggregation is concat + learned 1x1 fuse (cv4, widened) -- RepNCSPELAN4's
    own native combination style, not Mamba's residual-add, since this extends
    GELAN's existing architecture rather than introducing a new block family.

    No LSBlock analog: HyenaBlock's kernel is generated jointly over (i,j), so
    it never loses 2D locality the way flatten-based SS2D does -- nothing to
    compensate for there.

    To ablate: drop cv_hyena, remove it from the forward's concat list, and
    shrink cv4 back to Conv(c3+2*c4, c2, 1, 1) to recover exact RepNCSPELAN4.

    use_fuse_gate=False (default): cv4 is a single linear 1x1 conv over the
    concat -- one static, content-independent recombination of all 5 streams,
    same as RepNCSPELAN4's own cv4. use_fuse_gate=True adds a lightweight
    content-adaptive gate (squeeze 1x1 conv -> SiLU -> excite 1x1 conv ->
    sigmoid) applied to the concat before cv4, so the network can learn to
    weight local-vs-global information per-channel instead of with one fixed
    matrix. Deliberately NOT SE-style (no global-avg-pool): pooling would
    collapse all spatial structure into one scalar per channel, applying the
    same gate value at every position -- in tension with both HyenaBlock's own
    internal gates (computed per-position via conv, never pooled) and the
    native-2D premise itself (where local-vs-global should matter differs by
    spatial position, e.g. edges vs. uniform regions -- a pooled gate can't
    express that). This gate is a 1x1 conv, so it varies per spatial position,
    computed from each position's own channel content. Cheap: ~2*C^2/16
    params for C concat channels (~3.8% of the block's total), reduction 16.

    hyena_sequential=False (default): cv_hyena reads y[1], the same raw split
    cv2 starts from -- independent parallel view, as described above.
    hyena_sequential=True: cv_hyena instead reads y[3] (cv3's output, after
    BOTH local-refinement stages), so global mixing operates on already
    locally-refined features rather than the raw split. Motivated directly by
    Mamba-YOLO's own XSSBlock/VSSBlock, which is genuinely sequential --
    confirmed from its forward(): `X1 = self.lsblock(input); ... self.ss2d(
    self.norm(X1))` -- SS2D's input IS LSBlock's output, not the original
    input. Note LSBlock itself is a single lightweight depthwise-conv+MLP
    layer, much shallower than our cv2/cv3 cascade (up to 6 dense residual
    blocks) -- the borrowed principle is the local-then-global ORDERING, not
    equivalence in depth/design between LSBlock and cv2/cv3. When True,
    cv_hyena is built at c4 width (matching y[3], not y[1] -- self.c and c4
    happen to be equal in every config used so far, but are not guaranteed
    equal in general, so the width is chosen explicitly, not assumed).
    """
    def __init__(self, c1, c2, c3, c4, c5=1, img_size=20, filter_order=16, bands=1,
                 kernel_layers=3, bidirectional=True, w=1, use_pe=False, use_gate=True,
                 bi_fusion='concat', use_d_skip=True, learnable_pe=False,
                 kernel_order=1, gate_order=2, use_fuse_gate=False, gate_reduction=16,
                 hyena_sequential=False, decay_type='isotropic', kernel_activation='sine',
                 decay_init='zero', freq_init='uniform', scale_init=0.1, share_kernel_activation=True,
                 use_dual_hyena=False, causal_kernel=True, hyena_residual='concat', hyena_depth=1,
                 n_kernels=2, learnable_offset=False, learnable_offset_per_channel=False,
                 local_skip=False, glu_ffn=False, siren_kernel=False, use_input_conditioning=False):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c

        def _make_hyena_block():
            return HyenaBlock(
                c1=hyena_c1, img_size=img_size, filter_order=filter_order, bands=bands,
                kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
                use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
                use_d_skip=use_d_skip, learnable_pe=learnable_pe,
                use_channel_mix_ffn=True, kernel_order=kernel_order, gate_order=gate_order,
                decay_type=decay_type, kernel_activation=kernel_activation,
                decay_init=decay_init, freq_init=freq_init, scale_init=scale_init,
                share_kernel_activation=share_kernel_activation,
                causal_kernel=causal_kernel, n_kernels=n_kernels, learnable_offset=learnable_offset,
                learnable_offset_per_channel=learnable_offset_per_channel,
                local_skip=local_skip, glu_ffn=glu_ffn, siren_kernel=siren_kernel,
                use_input_conditioning=use_input_conditioning,
            )

        # hyena_depth=1 (default): cv_hyena is a single HyenaBlock, byte-identical to
        # previous behavior. hyena_depth>1: cv_hyena becomes hyena_depth INDEPENDENT
        # HyenaBlock instances chained via plain nn.Sequential -- same mechanism already
        # validated for backbone depth (gelan-s-hyena-structinit-noncausal-stack1131.yaml),
        # each block keeping its own internal residual. Unlike bumping the yaml's own
        # repeat count `n` at this module's position (which would repeat cv1-cv4, the CNN
        # cascade, right along with cv_hyena), this only adds depth to the Hyena branch --
        # the CNN cascade stays a single instance, isolating Hyena depth as the one
        # variable under test.
        self.hyena_depth = hyena_depth
        self.cv_hyena = (_make_hyena_block() if hyena_depth == 1
                          else nn.Sequential(*(_make_hyena_block() for _ in range(hyena_depth))))
        # use_dual_hyena=False (default): Hyena branch contributes ONE depth (cv_hyena) to
        # the final concat, base behavior unchanged.
        # use_dual_hyena=True: a second, independent HyenaBlock (cv_hyena2) processes
        # cv_hyena's own output, contributing a SECOND depth -- mirrors how the CNN branch
        # already runs cv3 on top of cv2's output (two depths, not one), addressing the
        # structural depth-asymmetry between the two branches. cv_hyena2 shares the same
        # c1 (HyenaBlock is channel-preserving, (B,C,H,W)->(B,C,H,W)) and the same
        # hyperparameters as cv_hyena, so this isolates "does a second depth help" without
        # also changing any other setting for the second block.
        self.use_dual_hyena = use_dual_hyena
        if use_dual_hyena:
            self.cv_hyena2 = HyenaBlock(
                c1=hyena_c1, img_size=img_size, filter_order=filter_order, bands=bands,
                kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
                use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
                use_d_skip=use_d_skip, learnable_pe=learnable_pe,
                use_channel_mix_ffn=True, kernel_order=kernel_order, gate_order=gate_order,
                decay_type=decay_type, kernel_activation=kernel_activation,
                decay_init=decay_init, freq_init=freq_init, scale_init=scale_init,
                share_kernel_activation=share_kernel_activation,
                causal_kernel=causal_kernel,
            )
        # 'concat' (ELAN convention): Hyena output is appended as an extra stream and cv4
        # widens to absorb it. 'add' (Mamba VSSBlock convention): the Hyena output REPLACES
        # the stream it read, so the concat keeps stock RepNCSPELAN4's width c3+2*c4.
        # Replacement, not `y[i] + h`, is what makes 'add' the additive residual: HyenaBlock
        # already ends in `y = y + residual`, so its output IS input + op(norm(input)) --
        # exactly VSSBlock's `x = input + drop_path(op(norm(X1)))`. Adding again would
        # double the identity path (2*input + op(...)) and rescale the branch.
        if hyena_residual == 'add':
            concat_ch = c3 + 2 * c4
        else:
            concat_ch = c3 + 2 * c4 + hyena_c1 + (hyena_c1 if use_dual_hyena else 0)
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.use_dual_hyena:
            h2 = self.cv_hyena2(h)
        if self.hyena_residual == 'add':
            # in-place replacement == additive residual (see concat_ch comment above)
            y[idx] = h2 if self.use_dual_hyena else h
        else:
            y.append(h)
            if self.use_dual_hyena:
                y.append(h2)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class HyenaELAN1(nn.Module):
    """
    ELAN1 with an added parallel HyenaBlock branch -- the exact analogue of
    HyenaRepNCSPELAN4, applied to ELAN1 instead of RepNCSPELAN4.

    ELAN1 and RepNCSPELAN4 share an identical aggregation topology (cv1 1x1 ->
    chunk in 2 -> cv2 -> cv3 -> concat all four streams -> cv4 1x1); they differ
    only in what sits in the cv2/cv3 branches -- plain 3x3 Convs here vs. RepNCSP
    bottleneck cascades there (2 spatial convs vs. 14). So the Hyena integration
    is identical: cv_hyena reads y[1], the same raw split cv2 starts from, and is
    appended as a fifth stream into the concat, with cv4 widened to match.

    Exists so the backbone can be hybridised position-for-position against stock
    gelan-s (which uses ELAN1 at P2 and RepNCSPELAN4 at P3/P4/P5) while keeping
    Hyena present at EVERY stage it currently occupies. Without it, hybridising
    the backbone would bundle two changes at once -- restoring the CNN branch AND
    removing Hyena from P2 -- instead of the single intended change.

    cv1/cv2/cv3/cv4 are byte-identical to ELAN1 apart from cv4's widened input.
    To ablate: drop cv_hyena, remove it from the concat, shrink cv4 back to
    Conv(c3 + 2*c4, c2, 1, 1) to recover exact ELAN1.
    """
    def __init__(self, c1, c2, c3, c4, img_size=20, filter_order=16, bands=1,
                 kernel_layers=3, bidirectional=True, w=1, use_pe=False, use_gate=True,
                 bi_fusion='concat', use_d_skip=True, learnable_pe=False,
                 kernel_order=1, gate_order=2, use_fuse_gate=False, gate_reduction=16,
                 hyena_sequential=False, decay_type='isotropic', kernel_activation='sine',
                 decay_init='zero', freq_init='uniform', scale_init=0.1,
                 share_kernel_activation=True, causal_kernel=True, hyena_residual='concat',
                 n_kernels=2, learnable_offset=False, learnable_offset_per_channel=False,
                 local_skip=False, glu_ffn=False, siren_kernel=False, use_input_conditioning=False):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = HyenaBlock(
            c1=hyena_c1, img_size=img_size, filter_order=filter_order, bands=bands,
            kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
            use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
            use_d_skip=use_d_skip, learnable_pe=learnable_pe,
            use_channel_mix_ffn=True, kernel_order=kernel_order, gate_order=gate_order,
            decay_type=decay_type, kernel_activation=kernel_activation,
            decay_init=decay_init, freq_init=freq_init, scale_init=scale_init,
            share_kernel_activation=share_kernel_activation,
            causal_kernel=causal_kernel, n_kernels=n_kernels, learnable_offset=learnable_offset,
            learnable_offset_per_channel=learnable_offset_per_channel,
            local_skip=local_skip, glu_ffn=glu_ffn, siren_kernel=siren_kernel,
            use_input_conditioning=use_input_conditioning,
        )
        # see HyenaRepNCSPELAN4 for why 'add' replaces the stream rather than summing onto it
        concat_ch = (c3 + 2 * c4) if hyena_residual == 'add' else (c3 + 2 * c4 + hyena_c1)
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class CNNRepNCSPELAN4(nn.Module):
    """
    Passenger-check control for HyenaRepNCSPELAN4 (hyena_residual='add' only).

    cv1/cv2/cv3/cv4 are BYTE-IDENTICAL to stock RepNCSPELAN4 -- nothing
    widened, nothing removed. cv_hyena's exact slot is instead filled by
    cv_replace = RepNCSP(c, c, n=1, e, shortcut=False), a plain local-conv
    block, wrapped in exactly ONE outer residual (y[1] + cv_replace(y[1])) --
    shortcut=False disables RepNBottleneck's own internal skips so this is
    the ONLY residual in the branch, matching HyenaBlock's residual COUNT
    (one), not just its presence. n is fixed at 1 across every site (P2-P5),
    matching HyenaBlock's own kernel_order=1 uniformity -- capacity varies by
    width (e) alone at both, not by composition depth, so cv_replace is one
    consistent recipe scaled per site rather than a different recipe at each.

    No prenorm, deliberately, not by omission: HyenaBlock's prenorm exists
    because fftconv2d has zero internal normalization of its own and needs
    explicit renormalization to stay well-behaved. RepNCSP's Convs already
    normalize (BatchNorm) at every layer -- the native GELAN convention, used
    identically in ELAN1/RepNCSPELAN4/SPPELAN, none of which prenorm before
    their branches either. Both cv_hyena and cv_replace receive the exact
    same y[1], itself already BN+SiLU'd via cv1 one step earlier, so input
    normalization state is identical going in; adding a prenorm here would
    import a Transformer/SSM convention this architecture never otherwise
    uses, to fix a need cv_replace's own dense, BN-saturated convs don't have.

    No second FFN sublayer: HyenaBlock needs channel_mix_ffn because its core
    op (fftconv2d) is per-channel/depthwise -- it cannot cross-mix channels on
    its own, so channel_mix_ffn is what lets the block combine channels after
    the spatial pass (same reason Mamba-YOLO's SS2D needs RGBlock right
    after it). RepNCSP has no such gap -- dense throughout, already
    channel-mixes at every layer, same as cv2/cv3 (the ORIGINAL CNN branch,
    untouched here) which never got a separate FFN sublayer either.

    fuse_gate (if enabled) is unchanged from HyenaRepNCSPELAN4 -- it gates the
    merged concat regardless of what produced each stream, so it isn't
    Hyena-specific and stays identical across both arms.

    e_replace (RepNCSP's hidden-width ratio) is the only lever used to hit
    each site's matched param budget -- solved per-shape (P2/P3/P4/P5)
    against that site's own cv_hyena cost (NOT cv_hyena+fuse_gate -- fuse_gate
    is a real, separate, identically-constructed module in both arms, so its
    cost is already matched by construction and must not also be folded into
    cv_replace's own target).
    """
    def __init__(self, c1, c2, c3, c4, c5=1, n_replace=1, e_replace=0.5,
                 use_fuse_gate=False, gate_reduction=16, residual='replace', native_skip=False):
        super().__init__()
        # residual='replace' (default, original behavior): the branch replaces y[1] in place.
        # residual='concat': the branch output is appended as an EXTRA stream and cv4 widens by
        # self.c, i.e. the same topology as HyenaRepNCSPELAN4(hyena_residual='concat').
        assert residual in ('replace', 'concat'), residual
        self.residual = residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        # native_skip=False (default, original behaviour): inner bottleneck skip OFF + one outer skip around
        # the whole branch. native_skip=True: GELAN's own convention -- inner bottleneck skips ON, no outer skip.
        self.native_skip = native_skip
        self.cv_replace = RepNCSP(self.c, self.c, n_replace, shortcut=native_skip, e=e_replace)
        concat_ch = c3 + 2 * c4 + (self.c if residual == 'concat' else 0)
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        h = self.cv_replace(y[1]) if self.native_skip else y[1] + self.cv_replace(y[1])
        if self.residual == 'concat':
            y.append(h)
        else:
            y[1] = h
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class CNNELAN1(nn.Module):
    """ELAN1 analogue of CNNRepNCSPELAN4 -- see that class's docstring for the
    full rationale (residual convention, no second FFN, fuse_gate unchanged)."""
    def __init__(self, c1, c2, c3, c4, n_replace=1, e_replace=0.5,
                 use_fuse_gate=False, gate_reduction=16, residual='replace', native_skip=False):
        super().__init__()
        assert residual in ('replace', 'concat'), residual
        self.residual = residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        # native_skip=False (default, original behaviour): inner bottleneck skip OFF + one outer skip around
        # the whole branch. native_skip=True: GELAN's own convention -- inner bottleneck skips ON, no outer skip.
        self.native_skip = native_skip
        self.cv_replace = RepNCSP(self.c, self.c, n_replace, shortcut=native_skip, e=e_replace)
        concat_ch = c3 + 2 * c4 + (self.c if residual == 'concat' else 0)
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        h = self.cv_replace(y[1]) if self.native_skip else y[1] + self.cv_replace(y[1])
        if self.residual == 'concat':
            y.append(h)
        else:
            y[1] = h
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class HyenaNeckBlock(nn.Module):
    """
    Single-path neck block: channel projection + bare HyenaBlock, no CNN branch,
    no ELAN chunk/cascade/concat topology at all -- the neck analogue of the
    already-validated single-path Hyena backbone (bare HyenaBlock per stage).

    Mirrors Mamba-YOLO's XSSBlock.in_proj + core pattern: XSSBlock projects
    (1x1 Conv + BN + SiLU, or Identity if channels already match) before its
    SS2D core, since SS2D itself has no channel-changing capability. HyenaBlock
    is the same -- c1-in, c1-out, no c2 -- so the same projection is needed here
    once the ELAN CNN cascade (which used to absorb this job for free via cv1)
    is removed.

    use_channel_mix_ffn=True always: with no CNN cascade left to mix channels
    at this site at all, the FFT long-conv's own per-channel/depthwise nature
    needs the block's internal channel-mix FFN even more than in the dual-path
    neck (HyenaRepNCSPELAN4), which sets this for the same reason.
    """
    def __init__(self, c1, c2, img_size=20, filter_order=16, bands=1, kernel_layers=1,
                 bidirectional=True, w=1, use_pe=False, use_gate=True, bi_fusion='concat',
                 use_d_skip=False, learnable_pe=False, kernel_order=1, gate_order=2,
                 decay_type='isotropic', kernel_activation='sine', decay_init='zero',
                 freq_init='uniform', scale_init=0.1, share_kernel_activation=True,
                 causal_kernel=True):
        super().__init__()
        self.proj = nn.Identity() if c1 == c2 else nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.hyena = HyenaBlock(
            c1=c2, img_size=img_size, filter_order=filter_order, bands=bands,
            kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
            use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
            use_d_skip=use_d_skip, learnable_pe=learnable_pe,
            use_channel_mix_ffn=True, kernel_order=kernel_order, gate_order=gate_order,
            decay_type=decay_type, kernel_activation=kernel_activation,
            decay_init=decay_init, freq_init=freq_init, scale_init=scale_init,
            share_kernel_activation=share_kernel_activation, causal_kernel=causal_kernel,
        )

    def forward(self, x):
        return self.hyena(self.proj(x))


class LocalMix(nn.Module):
    """
    Depthwise 3x3 -> BN -> 1x1 -> GELU -> 1x1, own residual. Direct port of
    Mamba-YOLO's LSBlock (mamba_yolo.py), used the same way here: a cheap local
    conv pre-mixer placed before the global operator (HyenaBlock here, SS2D
    there), giving it a locally-refined view instead of the raw projected input.
    """
    def __init__(self, c, drop=0.):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c)
        self.norm = nn.BatchNorm2d(c)
        self.fc2 = nn.Conv2d(c, c, kernel_size=1)
        self.act = nn.GELU()
        self.fc3 = nn.Conv2d(c, c, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        y = self.fc1(x)
        y = self.norm(y)
        y = self.fc2(y)
        y = self.act(y)
        y = self.fc3(y)
        return x + self.drop(y)


class HyenaNeckBlockV2(nn.Module):
    """
    HyenaNeckBlock + a LocalMix pre-mixer in front of HyenaBlock -- closer to
    Mamba-YOLO's XSSBlock (proj -> LSBlock -> SS2D) than the plain HyenaNeckBlock
    (proj -> HyenaBlock, no local-conv stage at all).

    Residual topology deliberately differs from XSSBlock's, by choice, not
    oversight: XSSBlock wraps LSBlock+SS2D in ONE shared outer residual (SS2D's
    skip returns to the pre-LSBlock tensor, so LSBlock's own residual only
    shapes SS2D's input, it has no separate additive path of its own to the
    output). Here, LocalMix and HyenaBlock each keep their OWN independent
    residual, stacked in series. Chosen because a shared/nested residual scope
    is exactly the failure mode already found in this project's gate_order=4
    experiment (cycles inside one shared residual scope, no per-cycle residual,
    measured to collapse one block's branch/residual ratio from 0.209 to 0.086)
    -- two independent residuals avoids that, at no cost to HyenaBlock, which
    stays completely unmodified either way.
    """
    def __init__(self, c1, c2, img_size=20, filter_order=16, bands=1, kernel_layers=1,
                 bidirectional=True, w=1, use_pe=False, use_gate=True, bi_fusion='concat',
                 use_d_skip=False, learnable_pe=False, kernel_order=1, gate_order=2,
                 decay_type='isotropic', kernel_activation='sine', decay_init='zero',
                 freq_init='uniform', scale_init=0.1, share_kernel_activation=True,
                 causal_kernel=True):
        super().__init__()
        self.proj = nn.Identity() if c1 == c2 else nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.local_mix = LocalMix(c2)
        self.hyena = HyenaBlock(
            c1=c2, img_size=img_size, filter_order=filter_order, bands=bands,
            kernel_layers=kernel_layers, bidirectional=bidirectional, w=w,
            use_pe=use_pe, use_gate=use_gate, bi_fusion=bi_fusion,
            use_d_skip=use_d_skip, learnable_pe=learnable_pe,
            use_channel_mix_ffn=True, kernel_order=kernel_order, gate_order=gate_order,
            decay_type=decay_type, kernel_activation=kernel_activation,
            decay_init=decay_init, freq_init=freq_init, scale_init=scale_init,
            share_kernel_activation=share_kernel_activation, causal_kernel=causal_kernel,
        )

    def forward(self, x):
        x = self.proj(x)
        x = self.local_mix(x)
        return self.hyena(x)


import sys as _sys
from pathlib import Path as _Path
_HYENAND_DIR = _Path(__file__).parent / 'hyenand' / 'pytorch-image-models'
if str(_HYENAND_DIR) not in _sys.path:
    _sys.path.insert(0, str(_HYENAND_DIR))
from timm.models.layers import HyenaOperator2d, Mlp as _TimmMlp
from timm.models.layers.hyena2d import HyenaFilter2d as _RefHyenaFilter2d


def _protect_reference_kernel_fp32(cls):
    """Run the reference HyenaND kernel generator (HyenaFilter2d.filter2d: positional features -> sine-MLP -> exponential
    decay) with autocast disabled, i.e. in float32, exactly as Hyena2DFilter.forward does for our own operator. The
    reference operator's FFT convolution already casts to float32 by itself; this covers the other half. Applied from
    here (class level, idempotent) so the reference code itself is not edited, and only the reference operator is
    affected. With autocast off (fp32 training, evaluation) it is a no-op: bit-identical output."""
    if getattr(cls.filter2d, '_fp32_wrapped', False):
        return
    _orig = cls.filter2d

    def filter2d(self, L, *args, **kwargs):
        with torch.autocast(device_type=next(self.parameters()).device.type, enabled=False):
            return _orig(self, L, *args, **kwargs)

    filter2d._fp32_wrapped = True
    filter2d._orig = _orig
    cls.filter2d = filter2d


_protect_reference_kernel_fp32(_RefHyenaFilter2d)


class HyenaNDBlock(nn.Module):
    """
    Drop-in replacement for HyenaBlock using the REFERENCE HyenaOperator2d
    (models/hyenand/.../timm/models/layers/hyena2d.py) as-is, not our own
    modified operator -- for a single-variable "same architecture, swap the
    operator" comparison against HyenaND's own reference implementation.

    Defaults (order=2, filter_order=64) are HyenaND's own real run defaults,
    confirmed directly from main.py's argparse (--hyena_order default=2,
    --hyena_filter_order default=64), not guessed -- they happen to already
    match HyenaOperator2d's own __init__ defaults too. window_mode and
    direct_paramtrization left at their class (and main.py argparse)
    defaults: 'standard' and False -- neither is overridden in HyenaND's own
    README example commands, so the bare default genuinely is their real
    usage for these two.

    directional_mode and hyena2d_filter are NOT left at their bare code
    defaults ('standard' and False). HyenaND's own README has two real
    example commands, and BOTH explicitly pass --directional_mode seq
    --hyena2d_filter -- so the bare defaults are code fallbacks, not how they
    actually document running their model:
      - directional_mode='standard' is genuinely single-directional
        (confirmed directly from HyenaOperator2d.forward: none of its
        directional branches fire for 'standard'). 'seq' flips the tensor
        along both spatial axes between the first and second pass of the
        gated recurrence loop (engages when order > 1, which order=2
        satisfies).
      - hyena2d_filter=False uses a single 1D-style decay-rate array
        (ExponentialModulation) applied against a scalar distance -- the
        same "1D convention inherited into 2D" issue this project's own
        causal_kernel bug was. hyena2d_filter=True uses separate per-axis
        Xdeltas/Ydeltas decay rates combined via outer product into a
        genuinely 2D decay window (confirmed directly from
        ExponentialModulation.forward).
    Both defaulted here to match their own documented usage exactly
    (directional_mode='seq', hyena2d_filter=True); the bare code defaults
    remain available for anyone who wants that comparison point instead.

    Wrapped exactly the way HyenaND's own reference Block class deploys this
    operator (vision_transformer.py, confirmed directly from Block.forward):
        x = x_skip + drop_path(attn(norm1(x)))
        x = x + drop_path(mlp(norm2(x)))
    i.e. prenorm -> operator -> residual, THEN a second prenorm -> MLP ->
    residual sublayer using their own timm Mlp class at mlp_ratio=4 (Block's
    own default) -- not something we invented, this is how they always use it.

    HyenaOperator2d's native convention is channels-last ("B, H, W, C" per its
    own forward docstring) -- permuted in/out at the boundary since the rest of
    this architecture is channels-first throughout.

    img_size (passed as their l_max) must exactly equal the real feature-map
    size at this position -- HyenaOperator2d asserts l1 == l2 == self.l_max
    internally, no tolerance for mismatch.
    """
    def __init__(self, c1, img_size, order=2, filter_order=64, mlp_ratio=4.0,
                 directional_mode='seq', hyena2d_filter=True):
        super().__init__()
        self.img_size = img_size
        self.norm1 = nn.LayerNorm(c1)
        self.op = HyenaOperator2d(d_model=c1, l_max=img_size, order=order, filter_order=filter_order,
                                   directional_mode=directional_mode, hyena2d_filter=hyena2d_filter)
        self.norm2 = nn.LayerNorm(c1)
        self.mlp = _TimmMlp(in_features=c1, hidden_features=int(c1 * mlp_ratio))

    def forward(self, x):
        # HyenaOperator2d asserts H == W == img_size exactly (unlike our own HyenaBlock,
        # which tolerates any size). Real training inputs (640x640) hit the correct size
        # at every site by construction -- this only guards yolo.py's internal stride-probe
        # forward pass, which uses a synthetic 256x256 dummy input regardless of the real
        # training resolution, so e.g. P2 sees 64x64 there instead of the real 160x160.
        # Interpolate to img_size and back so that probe survives; a no-op whenever the
        # input already matches (i.e. always, during real training).
        H, W = x.shape[-2], x.shape[-1]
        resize = (H != self.img_size) or (W != self.img_size)
        if resize:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        u = x.permute(0, 2, 3, 1)          # (B,C,H,W) -> (B,H,W,C)
        u = u + self.op(self.norm1(u))
        u = u + self.mlp(self.norm2(u))
        y = u.permute(0, 3, 1, 2)          # back to (B,C,H,W)
        if resize:
            y = F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)
        return y


class HyenaNDRepNCSPELAN4(nn.Module):
    """
    HyenaRepNCSPELAN4 with cv_hyena replaced by HyenaNDBlock (the reference
    HyenaOperator2d, as-is) instead of our own HyenaBlock. cv1-cv4 (the CNN
    cascade), the concat+fuse aggregation, hyena_sequential and hyena_residual
    are all byte-identical to HyenaRepNCSPELAN4 -- the operator inside
    cv_hyena is the ONLY thing that changes, isolating it as a single variable.
    """
    def __init__(self, c1, c2, c3, c4, c5=1, img_size=20, order=2, filter_order=64,
                 mlp_ratio=4.0, hyena_sequential=False, use_fuse_gate=False,
                 gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = HyenaNDBlock(c1=hyena_c1, img_size=img_size, order=order,
                                      filter_order=filter_order, mlp_ratio=mlp_ratio)
        if hyena_residual == 'add':
            concat_ch = c3 + 2 * c4
        else:
            concat_ch = c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class HyenaNDELAN1(nn.Module):
    """ELAN1 analogue of HyenaNDRepNCSPELAN4 -- see that class's docstring.
    cv2/cv3 are plain 3x3 Convs (ELAN1's own branches) instead of RepNCSP
    cascades, matching how HyenaELAN1 relates to HyenaRepNCSPELAN4."""
    def __init__(self, c1, c2, c3, c4, img_size=20, order=2, filter_order=64,
                 mlp_ratio=4.0, hyena_sequential=False, use_fuse_gate=False,
                 gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = HyenaNDBlock(c1=hyena_c1, img_size=img_size, order=order,
                                      filter_order=filter_order, mlp_ratio=mlp_ratio)
        if hyena_residual == 'add':
            concat_ch = c3 + 2 * c4
        else:
            concat_ch = c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


_NVSUBQ_DIR = _Path(__file__).parent / 'nvsubquadratic'


class NVHyenaBlock(nn.Module):
    """
    Drop-in replacement for HyenaBlock using the nvSubquadratic HyenaND operator (Wessels et al., arXiv 2607.19378,
    vendored in models/nvsubquadratic -- see VENDORED.md), not our own operator -- for a single-variable "same
    architecture, swap the operator" comparison, as HyenaNDBlock does for Zimerman & Wolf's operator.

    Static variant: no input-dependent kernel (their FiLM/register conditioning needs a class-token/register layout
    a conv feature map does not have). Operator settings are their own image (ViT-5-Small) settings, read from
    examples/vit5_imagenet/v5 (hyena_gap_gaussian_pretrain.py, the config behind their patch-size sweep): SIREN
    kernel (hidden 32, 3 layers, embedding 32, omega_0 10), learnable Gaussian window (window='gaussian'; their
    identical no-window config is window='identity'), double-grid zero-padded linear convolution, depthwise 3x3 short conv, SiLU/Sigmoid
    gates, L2 norm on Q/K, RMSNorm inside. FFT convs upcast to float32 internally, so AMP is safe.

    Wrapped the way their ViT-5 residual block deploys it (RMSNorm -> QKV mixer -> LayerScale -> residual, then
    RMSNorm -> 4x GELU MLP without bias -> LayerScale -> residual; LayerScale init 1e-4), minus the ViT-only parts
    (class token, registers, stochastic depth). Channels-last inside, permuted at the boundary.

    The vendored package is imported lazily here so no other config depends on it.
    """
    def __init__(self, c1, img_size, mlp_ratio=4.0, layer_scale_init=1e-4, kernel_hidden=32, kernel_layers=3,
                 kernel_emb=32, omega_0=10.0, window='gaussian'):
        super().__init__()
        assert window in ('gaussian', 'identity'), window
        if str(_NVSUBQ_DIR) not in _sys.path:
            _sys.path.insert(0, str(_NVSUBQ_DIR))
        from nvsubquadratic.lazy_config import LazyConfig, instantiate
        from nvsubquadratic.modules.ckconv_nd import CKConvND
        from nvsubquadratic.modules.hyena_nd import Hyena
        from nvsubquadratic.modules.kernels_nd import SIRENKernelND
        from nvsubquadratic.modules.masks_nd import GaussianModulationND
        from nvsubquadratic.modules.layer_scale import LayerScale
        from nvsubquadratic.modules.mlp import MLP
        from nvsubquadratic.modules.rms_norm import RMSNorm
        from nvsubquadratic.modules.sequence_mixer import QKVSequenceMixer
        from nvsubquadratic.utils.init import trunc_normal_init_factory
        from nvsubquadratic.utils.qk_norm import L2Norm
        init = trunc_normal_init_factory(std=0.02)
        mask_cfg = (LazyConfig(GaussianModulationND)(
            data_dim=2, num_channels=c1, min_attenuation_at_step=0.1, max_attenuation_at_limit=0.95,
            init_extent=1.0, parametrization="direct") if window == 'gaussian' else LazyConfig(nn.Identity)())
        norm_cfg = lambda: LazyConfig(RMSNorm)(dim=c1, eps=1e-6, use_quack=False)
        self.norm1 = instantiate(norm_cfg())
        self.mixer = instantiate(LazyConfig(QKVSequenceMixer)(
            hidden_dim=c1,
            mixer_cfg=LazyConfig(Hyena)(
                global_conv_cfg=LazyConfig(CKConvND)(
                    data_dim=2, hidden_dim=c1, fft_padding="zero",
                    kernel_cfg=LazyConfig(SIRENKernelND)(
                        data_dim=2, out_dim=c1, mlp_hidden_dim=kernel_hidden, num_layers=kernel_layers,
                        embedding_dim=kernel_emb, omega_0=omega_0, L_cache=img_size, use_bias=True,
                        hidden_omega_0=1.0),
                    mask_cfg=mask_cfg, grid_type="double"),
                short_conv_cfg=LazyConfig(nn.Conv2d)(
                    in_channels=3 * c1, out_channels=3 * c1, kernel_size=3, groups=3 * c1, padding=1, bias=False),
                gate_nonlinear_cfg=LazyConfig(nn.SiLU)(),
                gate_nonlinear_2_cfg=LazyConfig(nn.Sigmoid)(),
                pixelhyena_norm_cfg=norm_cfg(),
                output_norm_cfg=norm_cfg(),
                qk_norm_cfg=LazyConfig(L2Norm)()),
            qkv_bias=False, out_proj_bias=False, init_method_in=init, init_method_out=init))
        self.ls1 = LayerScale(c1, init_value=layer_scale_init)
        self.norm2 = instantiate(norm_cfg())
        self.mlp = instantiate(LazyConfig(MLP)(
            dim=c1, activation="gelu", expansion_factor=float(mlp_ratio), bias=False,
            dropout_cfg=LazyConfig(nn.Dropout)(p=0.0), init_method_in=init, init_method_out=init))
        self.ls2 = LayerScale(c1, init_value=layer_scale_init)

    def forward(self, x):
        u = x.permute(0, 2, 3, 1)                      # (B,C,H,W) -> (B,H,W,C)
        u = u + self.ls1(self.mixer(self.norm1(u)))
        u = u + self.ls2(self.mlp(self.norm2(u)))
        return u.permute(0, 3, 1, 2)


class NVHyenaRepNCSPELAN4(nn.Module):
    """HyenaRepNCSPELAN4 with cv_hyena replaced by NVHyenaBlock (nvSubquadratic operator). cv1-cv4, the concat+fuse
    aggregation, hyena_sequential and hyena_residual are byte-identical to HyenaNDRepNCSPELAN4."""
    def __init__(self, c1, c2, c3, c4, c5=1, img_size=20, mlp_ratio=4.0, hyena_sequential=False,
                 use_fuse_gate=False, gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = NVHyenaBlock(c1=hyena_c1, img_size=img_size, mlp_ratio=mlp_ratio)
        concat_ch = c3 + 2 * c4 if hyena_residual == 'add' else c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(nn.Conv2d(concat_ch, r, kernel_size=1), nn.SiLU(),
                                           nn.Conv2d(r, concat_ch, kernel_size=1), nn.Sigmoid())
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class NVHyenaELAN1(nn.Module):
    """ELAN1 analogue of NVHyenaRepNCSPELAN4 (cv2/cv3 are plain 3x3 Convs), as HyenaNDELAN1 relates to
    HyenaNDRepNCSPELAN4."""
    def __init__(self, c1, c2, c3, c4, img_size=20, mlp_ratio=4.0, hyena_sequential=False,
                 use_fuse_gate=False, gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = NVHyenaBlock(c1=hyena_c1, img_size=img_size, mlp_ratio=mlp_ratio)
        concat_ch = c3 + 2 * c4 if hyena_residual == 'add' else c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(nn.Conv2d(concat_ch, r, kernel_size=1), nn.SiLU(),
                                           nn.Conv2d(r, concat_ch, kernel_size=1), nn.Sigmoid())
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


_MAMBAYOLO_DIR = _Path(__file__).parent / 'mamba-yolo'
if str(_MAMBAYOLO_DIR) not in _sys.path:
    _sys.path.insert(0, str(_MAMBAYOLO_DIR))
import ultralytics.nn.modules.mamba_yolo as _mamba_yolo_mod
from ultralytics.nn.modules.mamba_yolo import SS2D, LSBlock, RGBlock, LayerNorm2d
from mamba_ssm.ops.selective_scan_interface import (
    selective_scan_fn as _mamba_ssm_selective_scan_fn,
    selective_scan_ref as _mamba_ssm_selective_scan_ref,
)


class _StandardMambaSSMScan:
    """
    Adapter satisfying VMamba's own SelectiveScan.apply(u, delta, A, B, C, D,
    delta_bias, delta_softplus, nrows, backnrows, oflex) calling convention
    (confirmed directly from cross_selective_scan's own `selective_scan`
    closure in common_utils_mbyolo.py), backed by the STANDARD mamba_ssm
    package's own working compiled kernel (selective_scan_fn / selective_scan_cuda)
    instead of the VMamba-specific selective_scan_cuda_core build, which is not
    installed and not buildable in this environment (confirmed: NameError at
    call time, no working fallback anywhere in the vendored code).

    Same underlying selective-scan recurrence in both cases -- VMamba's own
    compiled kernel just adds a couple of extra low-level performance
    parameters (oflex, nrows/backnrows row-chunking hints) that the standard
    kernel doesn't need; those are accepted here for signature compatibility
    and otherwise unused, they do not change what gets computed.

    Not a torch.autograd.Function subclass itself -- selective_scan_fn is
    already a complete, self-contained autograd op (it wraps mamba_ssm's own
    SelectiveScanFn.apply internally), so calling it from a plain adapter
    method participates in autograd correctly with no manual ctx/backward
    bookkeeping needed here.

    Dispatches on u.is_cuda: GPU tensors (real training, after the model is
    moved to device) use the fast compiled kernel (selective_scan_fn). CPU
    tensors use the pure-PyTorch reference (selective_scan_ref, same call
    signature, no compilation needed) instead -- required because yolo.py's
    Model.__init__ runs its own internal stride-computation forward pass on a
    plain CPU dummy tensor BEFORE the model is ever moved to a device
    (confirmed: model = Model(cfg, ...).to(device), stride computed inside
    Model.__init__, .to(device) only runs after). That happens on CPU for
    every config, on every node -- not a node/environment problem, so SS2D
    could never build at all without a CPU-compatible path here.

    History on the compiled-kernel side, since this took two attempts: the
    original mamba_ssm install in this environment (an editable install from
    a vendored copy, version 1.1.1) loaded and dispatched correctly on a real
    GPU tensor, but its compiled kernel failed with "CUDA error: no kernel
    image is available for execution on the device" -- that specific build
    simply didn't target this cluster's actual GPU architecture. Fixed by
    installing a proper mamba-ssm release (2.2.4) via pip, which fetches
    Tri Dao's own officially-built wheel from the project's GitHub releases
    (matched to this environment's exact torch/CUDA/Python/ABI combination)
    rather than compiling anything locally -- that wheel's kernel is expected
    to cover standard modern GPU architectures. (Getting even that far
    required installing cuda-nvcc 11.8 first, purely so mamba-ssm's own
    install script could run `nvcc --version` to pick the right wheel URL --
    it was hitting a NameError before that on a version-detection variable it
    never got to set.)
    """
    @staticmethod
    def apply(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False,
              nrows=1, backnrows=1, oflex=True):
        scan = _mamba_ssm_selective_scan_fn if u.is_cuda else _mamba_ssm_selective_scan_ref
        return scan(u, delta, A, B, C, D=D, z=None,
                    delta_bias=delta_bias, delta_softplus=delta_softplus)


# Redirect SS2D's own default scan kernel to the adapter above. SS2D.__init__
# does NOT rely on forward_corev2's own default argument -- it explicitly bakes
# in SelectiveScan=SelectiveScanCore via functools.partial at construction
# time, looking up the module-global name SelectiveScanCore fresh from this
# same mamba_yolo module namespace every time an SS2D is built (confirmed
# directly: FORWARD_TYPES = dict(v2=partial(self.forward_corev2, ...,
# SelectiveScan=SelectiveScanCore))). So the fix is a module-global name
# reassignment here, done once at import time, before any SS2D is ever
# constructed -- not a __defaults__ patch on the function object (which
# doesn't affect this path at all, since partial() already captured whatever
# SelectiveScanCore resolved to at __init__-call time going forward). SS2D's
# forward(), the real 4-directional cross-scan (CrossScan/cross_selective_scan),
# and every other line of its vendored implementation are completely
# untouched by this -- only which compiled kernel the scan itself calls.
_mamba_yolo_mod.SelectiveScanCore = _StandardMambaSSMScan


class MambaSSMBlock(nn.Module):
    """
    Drop-in replacement for HyenaBlock using Mamba-YOLO's own SS2D operator
    (unmodified architecture, only the underlying scan kernel redirected as
    described above) -- for a "same architecture, swap the operator" test
    against a real selective-state-space model, the same way HyenaNDBlock
    does for the reference HyenaND operator.

    Wrapped exactly the way Mamba-YOLO's own VSSBlock deploys SS2D (confirmed
    directly from VSSBlock.forward): proj_conv -> LSBlock -> norm -> SS2D ->
    residual (skip returns to the pre-LSBlock tensor, not to LSBlock's own
    output -- VSSBlock's own choice, kept as-is here), then a second norm ->
    RGBlock -> residual sublayer. LSBlock, RGBlock, LayerNorm2d, and SS2D
    itself are all reused directly from the vendored mamba-yolo module, not
    reimplemented -- only the projection is ours, since our GELAN wrapper
    classes already hand cv_hyena a fixed channel count with no separate
    in/out width change needed at this slot (unlike XSSBlock's own in_proj,
    which exists because Mamba-YOLO's neck sites need width changes MambaSSMBlock
    never has to make here).

    d_state/ssm_ratio/ssm_rank_ratio/dt_rank/ssm_conv/forward_type all default
    to Mamba-YOLO's own VSSBlock defaults (16, 2.0, 2.0, 'auto', 3, 'v2'),
    confirmed directly from VSSBlock.__init__ -- used as-is, not tuned.
    """
    def __init__(self, c1, ssm_d_state=16, ssm_ratio=2.0, ssm_rank_ratio=2.0,
                 ssm_dt_rank='auto', ssm_conv=3, ssm_conv_bias=True,
                 forward_type='v2', mlp_ratio=4.0):
        super().__init__()
        self.norm = LayerNorm2d(c1)
        self.ss2d = SS2D(d_model=c1, d_state=ssm_d_state, ssm_ratio=ssm_ratio,
                          ssm_rank_ratio=ssm_rank_ratio, dt_rank=ssm_dt_rank,
                          d_conv=ssm_conv, conv_bias=ssm_conv_bias, forward_type=forward_type)
        self.lsblock = LSBlock(c1, c1)
        self.norm2 = LayerNorm2d(c1)
        self.mlp = RGBlock(in_features=c1, hidden_features=int(c1 * mlp_ratio), channels_first=False)

    def forward(self, x):
        X1 = self.lsblock(x)
        x = x + self.ss2d(self.norm(X1))
        x = x + self.mlp(self.norm2(x))
        return x


class MambaSSMRepNCSPELAN4(nn.Module):
    """
    HyenaRepNCSPELAN4 with cv_hyena replaced by MambaSSMBlock (Mamba-YOLO's own
    SS2D operator) instead of our own HyenaBlock. cv1-cv4 (the CNN cascade),
    the concat+fuse aggregation, hyena_sequential and hyena_residual are all
    byte-identical to HyenaRepNCSPELAN4 -- see HyenaNDRepNCSPELAN4 for the same
    pattern applied to the reference HyenaND operator.
    """
    def __init__(self, c1, c2, c3, c4, c5=1, ssm_d_state=16, ssm_ratio=2.0,
                 ssm_rank_ratio=2.0, ssm_dt_rank='auto', ssm_conv=3, ssm_conv_bias=True,
                 forward_type='v2', mlp_ratio=4.0, hyena_sequential=False,
                 use_fuse_gate=False, gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = MambaSSMBlock(c1=hyena_c1, ssm_d_state=ssm_d_state, ssm_ratio=ssm_ratio,
                                       ssm_rank_ratio=ssm_rank_ratio, ssm_dt_rank=ssm_dt_rank,
                                       ssm_conv=ssm_conv, ssm_conv_bias=ssm_conv_bias,
                                       forward_type=forward_type, mlp_ratio=mlp_ratio)
        if hyena_residual == 'add':
            concat_ch = c3 + 2 * c4
        else:
            concat_ch = c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


class MambaSSMELAN1(nn.Module):
    """ELAN1 analogue of MambaSSMRepNCSPELAN4 -- see that class's docstring.
    cv2/cv3 are plain 3x3 Convs (ELAN1's own branches) instead of RepNCSP
    cascades, matching how HyenaELAN1 relates to HyenaRepNCSPELAN4."""
    def __init__(self, c1, c2, c3, c4, ssm_d_state=16, ssm_ratio=2.0,
                 ssm_rank_ratio=2.0, ssm_dt_rank='auto', ssm_conv=3, ssm_conv_bias=True,
                 forward_type='v2', mlp_ratio=4.0, hyena_sequential=False,
                 use_fuse_gate=False, gate_reduction=16, hyena_residual='concat'):
        super().__init__()
        assert hyena_residual in ('concat', 'add'), hyena_residual
        self.hyena_residual = hyena_residual
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.hyena_sequential = hyena_sequential
        hyena_c1 = c4 if hyena_sequential else self.c
        self.cv_hyena = MambaSSMBlock(c1=hyena_c1, ssm_d_state=ssm_d_state, ssm_ratio=ssm_ratio,
                                       ssm_rank_ratio=ssm_rank_ratio, ssm_dt_rank=ssm_dt_rank,
                                       ssm_conv=ssm_conv, ssm_conv_bias=ssm_conv_bias,
                                       forward_type=forward_type, mlp_ratio=mlp_ratio)
        if hyena_residual == 'add':
            concat_ch = c3 + 2 * c4
        else:
            concat_ch = c3 + 2 * c4 + hyena_c1
        self.use_fuse_gate = use_fuse_gate
        if use_fuse_gate:
            r = max(concat_ch // gate_reduction, 1)
            self.fuse_gate = nn.Sequential(
                nn.Conv2d(concat_ch, r, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(r, concat_ch, kernel_size=1),
                nn.Sigmoid(),
            )
        self.cv4 = Conv(concat_ch, c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        idx = 3 if self.hyena_sequential else 1
        h = self.cv_hyena(y[idx])
        if self.hyena_residual == 'add':
            y[idx] = h
        else:
            y.append(h)
        cat = torch.cat(y, 1)
        if self.use_fuse_gate:
            cat = cat * self.fuse_gate(cat)
        return self.cv4(cat)


# =============================================================================
# IGLO-3D: minimal 3D generalization of the kernel generator / FFT conv above,
# built as a drop-in replacement for U-Mamba's MambaLayer (models/umamba/umamba/
# nnunetv2/nets/UMambaBot_3d.py) at the segmentation-network bottleneck.
#
# Purely additive section appended at the end of this file -- nothing above is
# imported, modified, or referenced by any of the following classes, so no
# existing 2D config (including the validated best config) can be affected by
# anything in this section.
#
# This intentionally does NOT replicate HyenaBlock/Hyena2DFilter's full 2D
# ablation surface (siren_kernel, multi-head filter, input conditioning,
# anisotropic/multiscale decay, learnable offset, drop_raw_coords,
# learnable_pe, gating, bidirectional, bi_fusion, local_skip, glu_ffn). Those
# are either already-answered 2D design questions (isotropic beat anisotropic;
# causal_kernel=False/non-causal matches IGLO's own definition as a "static,
# non-causal kernel" per the paper abstract) or extra machinery around the
# core operator that MambaLayer itself doesn't have either -- MambaLayer is
# just LayerNorm -> mixer, no gating, no residual of its own, no bidirectional
# pass. Matching that same minimal shape keeps this a clean single-operator
# swap (same encoder, same decoder, same bottleneck slot, only the global
# token/spatial-mixing operator changes) rather than confounding the
# Mamba-vs-IGLO comparison with extra machinery on only one side.
# =============================================================================

def _fftconv3d_impl(u, h, D=None, causal=False):
    """
    3D generalization of _fftconv2d_impl (see its docstring for the shared rationale:
    zero-padding to 2x per axis to avoid circular-convolution wraparound, the D-skip
    convention). Same idea, one more spatial axis.

    u: (B, C, Dd, H, W)   input feature map
    h: (C, Dd, H, W)      convolution kernel (one per channel), shared across the batch
    D: (C,) or None       optional learnable skip -- y = conv(u,h) + D*u
    causal: bool          which window of the full 2Ddx2Hx2W linear convolution to keep.
        False (default): centered crop, support on both sides of every axis -- matches
        IGLO's own definition as a "static, non-causal kernel" (see module docstring).
        Unlike _fftconv2d_impl's causal=True default, there is no pre-existing 3D
        checkpoint to stay bit-identical with, so there's no reason to default to the
        causal/one-sided crop here.
        True: crops [:Dd, :H, :W] instead, same one-sided convention as the 2D causal path.
    returns: (B, C, Dd, H, W)
    """
    B, C, Dd, H, W = u.shape
    fft_d, fft_h, fft_w = 2 * Dd, 2 * H, 2 * W

    U_f = torch.fft.rfftn(u, s=(fft_d, fft_h, fft_w), dim=(-3, -2, -1))
    H_f = torch.fft.rfftn(h, s=(fft_d, fft_h, fft_w), dim=(-3, -2, -1))
    Y_f = U_f * H_f.unsqueeze(0)
    y = torch.fft.irfftn(Y_f, s=(fft_d, fft_h, fft_w), dim=(-3, -2, -1))

    if causal:
        y = y[..., :Dd, :H, :W]
    else:
        y = y[..., Dd // 2:Dd // 2 + Dd, H // 2:H // 2 + H, W // 2:W // 2 + W]

    if D is not None:
        y = y + D.view(1, C, 1, 1, 1) * u

    return y


def fftconv3d(u, h, D=None, causal=False):
    """
    Public entry point: runs _fftconv3d_impl in float32, under autocast disabled.

    Same AMP-safety rationale as fftconv2d (see its docstring): cuFFT needs
    power-of-two-friendly sizes under fp16/bf16 (the 2x zero-padding breaks that),
    complex-half ops are unsupported, and the frequency-domain product has a large
    dynamic range. u, h and D are cast to float32; the result is deliberately NOT cast
    back down (same reasoning as fftconv2d -- this op's output should reach the next
    LayerNorm in full precision, which then safely rescales before anything fp16-covered
    touches it).
    """
    with torch.autocast(device_type=u.device.type, enabled=False):
        y = _fftconv3d_impl(u.float(), h.float(), None if D is None else D.float(), causal)
    return y


class IGLOKernel3D(nn.Module):
    """
    Minimal 3D generalization of Hyena2DFilter -- the core IGLO kernel generator only:
    isotropic radial decay, sine kernel activation, fixed sin/cos positional encoding,
    non-causal (centered) kernel. Deliberately excludes the rest of Hyena2DFilter's 2D
    ablation surface (siren_kernel, multi-head filter, input conditioning,
    anisotropic/multiscale decay, learnable offset, drop_raw_coords, learnable_pe,
    causal_kernel) -- see this file's "IGLO-3D" section header for why.

    The kernel h(d,h,w) is computed as:
        z(d,h,w) = [d, h, w, cos(f1*d), sin(f1*d), cos(f1*h), sin(f1*h), cos(f1*w), sin(f1*w), ...]
        h(d,h,w) = FFN(z(d,h,w)) * exp(-decay * dist(d,h,w))
    where dist is the isotropic (radially symmetric) Euclidean distance from the grid's
    own centre -- the straightforward ND generalization of Hyena2DFilter's 2D dist,
    since "radial distance" is dimension-agnostic by construction.
    """
    def __init__(self, d_model, img_size, bands=1, filter_order=16, kernel_layers=1, w=1,
                 decay_init='log_spaced', freq_init='log_spaced'):
        super().__init__()
        self.d_model = d_model
        self.bands = bands
        if isinstance(img_size, int):
            img_size = (img_size, img_size, img_size)
        self.img_size = tuple(img_size)
        Dd, H, W = self.img_size

        # emb_dim = 3 (raw d,h,w coords) + 6*bands (cos/sin per axis per band) -- same
        # construction as Hyena2DFilter's emb_dim = 2 + 4*bands, one more axis.
        emb_dim = 3 + 6 * bands

        # centered grid (non-causal convention, see fftconv3d's docstring): self tap at
        # the grid's own centre, span -0.5..0.5 on every axis, same coordinate scale as
        # Hyena2DFilter's causal_kernel=False path (so decay_init's calibrated 0.4-3.0
        # range transfers directly, unscaled).
        d_coord = torch.linspace(-0.5, 0.5, Dd)
        h_coord = torch.linspace(-0.5, 0.5, H)
        w_coord = torch.linspace(-0.5, 0.5, W)
        grid_d, grid_h, grid_w = torch.meshgrid(d_coord, h_coord, w_coord, indexing='ij')  # (Dd,H,W)

        freqs = torch.linspace(1, bands, bands) * 2 * math.pi
        parts = [grid_d.unsqueeze(-1), grid_h.unsqueeze(-1), grid_w.unsqueeze(-1)]
        for f in freqs.tolist():
            parts += [
                torch.cos(f * grid_d).unsqueeze(-1), torch.sin(f * grid_d).unsqueeze(-1),
                torch.cos(f * grid_h).unsqueeze(-1), torch.sin(f * grid_h).unsqueeze(-1),
                torch.cos(f * grid_w).unsqueeze(-1), torch.sin(f * grid_w).unsqueeze(-1),
            ]
        z = torch.cat(parts, dim=-1)   # (Dd, H, W, emb_dim)
        self.register_buffer('z', z)

        dist = torch.sqrt(grid_d ** 2 + grid_h ** 2 + grid_w ** 2)   # (Dd, H, W)
        self.register_buffer('dist', dist)

        # one learnable decay rate per output channel -- same log_spaced init as
        # Hyena2DFilter's isotropic path (calibrated range, see its own comment)
        if decay_init == 'log_spaced':
            init_vals = torch.linspace(math.log(0.4), math.log(3.0), d_model)
        else:
            init_vals = torch.zeros(d_model)
        self.log_decay = nn.Parameter(init_vals)

        # FFN mapping positional encoding to kernel values -- same SIREN-style sine
        # activation as Hyena2DFilter's default (kernel_activation='sine')
        act = SineActivation(dim=filter_order, w=w, freq_init=freq_init)
        acts = [act] * (kernel_layers + 1)   # share_kernel_activation=True convention
        layers = [nn.Linear(emb_dim, filter_order), acts[0]]
        for k in range(kernel_layers):
            layers += [nn.Linear(filter_order, filter_order), acts[k + 1]]
        layers.append(nn.Linear(filter_order, d_model, bias=False))
        self.ffn = nn.Sequential(*layers)

    def forward(self, Dd, H, W):
        # Always float32 -- same rationale as Hyena2DFilter.forward (sine-MLP phase and
        # exponential decay would be quantised under fp16/bf16 autocast).
        with torch.autocast(device_type=self.z.device.type, enabled=False):
            return self._forward(Dd, H, W)

    def _forward(self, Dd, H, W):
        if (Dd, H, W) != self.img_size:
            # trilinear-resize the stored grid/dist to the new size -- same idea as
            # Hyena2DFilter's default 'bilinear' resample mode, one more axis.
            z = F.interpolate(
                self.z.permute(3, 0, 1, 2).unsqueeze(0),           # (1, emb_dim, Dd0, H0, W0)
                size=(Dd, H, W), mode='trilinear', align_corners=False,
            ).squeeze(0).permute(1, 2, 3, 0)                        # (Dd, H, W, emb_dim)
            dist = F.interpolate(
                self.dist.unsqueeze(0).unsqueeze(0), size=(Dd, H, W),
                mode='trilinear', align_corners=False,
            ).squeeze()
        else:
            z, dist = self.z, self.dist

        h = self.ffn(z)                                            # (Dd, H, W, d_model)
        decay = torch.exp(-self.log_decay.exp() * dist.unsqueeze(-1))   # (Dd, H, W, d_model)
        h = h * decay
        return h.permute(3, 0, 1, 2)                                # (d_model, Dd, H, W)


class IGLOLayer3D(nn.Module):
    """
    Drop-in replacement for U-Mamba's MambaLayer (models/umamba/umamba/nnunetv2/nets/
    UMambaBot_3d.py), matching its exact shape contract:
        forward(x: (B, C, D, H, W)) -> (B, C, D, H, W)

    v2: mirrors the real 2D best config's HyenaBlock recipe (models/detect/gelan-ts-
    hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn.yaml) as closely as the
    bottleneck slot allows, rather than the earlier stripped-down "match MambaLayer's
    own minimalism" version this started as -- per explicit correction, replicating:

      - bidirectional=True (n_kernels=2): two independently-initialized parallel
        kernels (hyena_filters_fwd/bwd), NOT time/space-reversed -- confirmed from
        HyenaBlock's own comment ("not any genuine directionality"), so this is
        compatible with a non-causal kernel.
      - bi_fusion='concat': fwd/bwd outputs concatenated, LayerNorm'd, then a learned
        2C->C projection (fuse_bi).
      - use_gate=True, gate_order=2 (default): the actual Hyena-style data-controlled
        gating -- in_proj splits the (normed) input into (x0, x_fwd, x_bwd, v) via a
        1x1x1 conv, short_conv (depthwise, kernel=3) locally mixes all splits together,
        v is gated by x_fwd/x_bwd (SiLU-activated) BEFORE each FFT conv, and the fused
        FFT output is gated by x0 again at the end. This is what the abstract's
        "introducing input dependence through gating" means concretely: the KERNEL
        itself (IGLOKernel3D) stays a pure function of position (LTI), but the gates
        around it make the block's overall output content-dependent.
      - local_skip=True: short_conv wrapped in its own residual, y = y + LayerNorm(
        short_conv(y)), with the LayerNorm's weight zero-init so this starts as a
        pass-through (short_conv's own normal-init output is masked by gamma=0 at
        step 0) and only grows away from that if training finds it useful -- exact
        same zero-init-to-no-op discipline as the 2D code's local_norm.
      - glu_ffn=True channel-mix FFN: in the 2D code this only has an effect because
        HyenaRepNCSPELAN4/HyenaELAN1 hardcode use_channel_mix_ffn=True internally for
        backbone position (confirmed via grep -- not a yaml-exposed flag at all), since
        there's no CNN cascade left to mix channels afterward -- same reasoning applies
        here: nothing after this layer mixes channels again before the decoder, so it's
        included unconditionally, not gated behind its own flag.
      - use_d_skip=False, use_pe=False, use_residual_concat=False (plain additive
        residual), causal_kernel=False (non-causal, matching both best config and
        IGLO's own definition as a "static, non-causal kernel") -- all exactly the
        resolved best-config values, no knobs exposed for the ones that were always
        False/unused there.

    img_size: the (D, H, W) spatial size this layer is built for -- at this bottleneck
    slot under the real nnU-Net plan (Dataset701_AbdomenCT, 3d_fullres), that's a fixed
    (5, 7, 6) for every patch (nnU-Net always samples exactly `patch_size`-shaped
    patches), so no resize path is exercised in practice -- it exists in
    IGLOKernel3D._forward only so this stays consistent with IGLO's own design
    principle of adapting to arbitrary feature-map sizes, same as the 2D code.

    filter_order=16, gate_order=2, kernel_layers=1 match the 2D best config's own
    values exactly (per-kernel-generator settings -- unrelated to the param-matching
    question against MambaLayer, which the surrounding gate/FFN projections already
    dominate at this width; see the param count reported after construction).
    """
    def __init__(self, dim, img_size, bands=1, filter_order=16, kernel_layers=1, w=1,
                 decay_init='log_spaced', freq_init='log_spaced', gate_order=2, glu_ffn=False):
        super().__init__()
        self.dim = dim
        self.gate_order = gate_order
        n_gate_pairs = gate_order - 1
        # n_kernels=2 (bidirectional) hardcoded, matching best config exactly --
        # n_splits = x0 + n_gate_pairs fwd gates + n_gate_pairs bwd gates + v
        n_splits = 2 + 2 * n_gate_pairs
        self.n_gate_pairs = n_gate_pairs

        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Conv3d(dim, n_splits * dim, kernel_size=1)
        self.short_conv = nn.Conv3d(n_splits * dim, n_splits * dim, kernel_size=3,
                                     padding=1, groups=n_splits * dim)
        self.local_norm = nn.LayerNorm(n_splits * dim)
        nn.init.zeros_(self.local_norm.weight)   # zero-init -> starts as identity, same as 2D

        self.hyena_filters_fwd = nn.ModuleList([
            IGLOKernel3D(d_model=dim, img_size=img_size, bands=bands, filter_order=filter_order,
                         kernel_layers=kernel_layers, w=w, decay_init=decay_init, freq_init=freq_init)
            for _ in range(n_gate_pairs)
        ])
        self.hyena_filters_bwd = nn.ModuleList([
            IGLOKernel3D(d_model=dim, img_size=img_size, bands=bands, filter_order=filter_order,
                         kernel_layers=kernel_layers, w=w, decay_init=decay_init, freq_init=freq_init)
            for _ in range(n_gate_pairs)
        ])
        n_inter_norms = max(0, n_gate_pairs - 1)   # no-op (empty) at gate_order=2
        self.inter_gate_norm_fwd = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_inter_norms)])
        self.inter_gate_norm_bwd = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_inter_norms)])

        self.fuse_norm = nn.LayerNorm(2 * dim)
        self.fuse_bi = nn.Conv3d(2 * dim, dim, kernel_size=1)

        self.out_proj = nn.Conv3d(dim, dim, kernel_size=1)

        # glu_ffn: off by default. BasicResBlock/BasicBlockD right after this layer
        # already mixes channels via real convs, so this is usually redundant here
        # (unlike the 2D backbone slot, which hardcodes it on since nothing else
        # mixes channels there). Kept as an option for param-count/ablation runs.
        self.glu_ffn = glu_ffn
        if glu_ffn:
            self.channel_mix_norm = nn.LayerNorm(dim)
            hidden = round(2 * (4 * dim) / 3)  # SwiGLU param-compensation ratio, Shazeer 2020
            self.ffn_fc1 = nn.Conv3d(dim, 2 * hidden, kernel_size=1)
            self.ffn_fc2 = nn.Conv3d(hidden, dim, kernel_size=1)

    @staticmethod
    def _ln(t, norm):
        # (B, C, D, H, W) -> (B, D, H, W, C), LayerNorm over C, back to (B, C, D, H, W)
        ndim = t.dim()
        perm_in = (0,) + tuple(range(2, ndim)) + (1,)
        perm_out = (0, ndim - 1) + tuple(range(1, ndim - 1))
        return norm(t.permute(*perm_in)).permute(*perm_out)

    def forward(self, x):
        if x.dtype == torch.float16:
            x = x.type(torch.float32)
        B, C = x.shape[:2]
        assert C == self.dim
        img_dims = x.shape[2:]
        assert len(img_dims) == 3, f"IGLOLayer3D expects a 5D input (B,C,D,H,W), got shape {x.shape}"
        Dd, H, W = img_dims
        residual = x

        y = self._ln(x, self.norm)

        y = self.in_proj(y)                                       # (B, n_splits*C, D, H, W)
        short_conv_input = y
        conv_out = self.short_conv(short_conv_input)
        y = short_conv_input + self._ln(conv_out, self.local_norm)   # local_skip=True

        chunks = y.chunk(2 + 2 * self.n_gate_pairs, dim=1)
        x0 = F.silu(chunks[0])
        x_fwds = [F.silu(chunks[1 + o]) for o in range(self.n_gate_pairs)]
        x_bwds = [F.silu(chunks[1 + self.n_gate_pairs + o]) for o in range(self.n_gate_pairs)]
        v = chunks[-1]

        y_fwd = v
        for o in range(self.n_gate_pairs):
            h_fwd = self.hyena_filters_fwd[o](Dd, H, W)
            y_fwd = fftconv3d(y_fwd * x_fwds[o], h_fwd, D=None, causal=False)
            if o < self.n_gate_pairs - 1:
                y_fwd = self._ln(y_fwd, self.inter_gate_norm_fwd[o])
        y_bwd = v
        for o in range(self.n_gate_pairs):
            h_bwd = self.hyena_filters_bwd[o](Dd, H, W)
            y_bwd = fftconv3d(y_bwd * x_bwds[o], h_bwd, D=None, causal=False)
            if o < self.n_gate_pairs - 1:
                y_bwd = self._ln(y_bwd, self.inter_gate_norm_bwd[o])

        cat_feat = torch.cat([y_fwd, y_bwd], dim=1)                # (B, 2*C, D, H, W)
        cat_feat = self._ln(cat_feat, self.fuse_norm)
        y = self.fuse_bi(cat_feat)                                 # (B, C, D, H, W)

        y = y * x0                                                 # final gate
        y = self.out_proj(y)

        y = y + residual                                           # additive residual

        if self.glu_ffn:
            ffn_input = self._ln(y, self.channel_mix_norm)
            a, v = self.ffn_fc1(ffn_input).chunk(2, dim=1)
            gated = F.silu(a) * v
            y = y + self.ffn_fc2(gated)

        return y
