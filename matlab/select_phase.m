function [phiBest, berPhase, bitErrPhase] = select_phase(eqFun, pAll, rAll, x, Q, opts)
% SELECT_PHASE  Best sampling phase for one equalizer, by simulated BER.
%   [phiBest, berPhase, bitErrPhase] = select_phase(eqFun, pAll, rAll, x, Q, opts)
%   eqFun  : equalizer handle with the common interface xHat = eqFun(y, p, sigma2),
%            deciding among the levels unique(x), e.g.
%            @(y, p, s2) mmse_dfe(y, p, s2, levels) or @(y, p, s2) zf_le(y, p, levels)
%   pAll   : 1 x nPhase cell, symbol-spaced channel taps at each sampling phase
%   rAll   : N x nPhase, noiseless received samples at each phase (one period, circular)
%   x      : N x 1 transmitted symbols (Gray PAM4: ascending levels -> 00 01 11 10)
%   Q      : Q at which the phase is chosen, sigma = (1/6)/Q per sample
%   opts   : struct, all fields optional:
%            noisegen     noise generator, n = noisegen(N, Q, seed) (default @awgnnoisegen)
%            nBlocks      noise blocks per phase (default 5)
%            blockPeriods PRBS periods per block (default 20)
%            guard        symbols not counted at each end of a block (default 50)
%            seedOffset   noise seeds are seedOffset + 1..nBlocks (default 1e6)
%   phiBest     : best phase, 0-based (lowest BER; ties -> largest ||p||)
%   berPhase    : 1 x nPhase BER at each phase
%   bitErrPhase : 1 x nPhase bit errors at each phase
% Every phase is scored on the same noise blocks (common random numbers), so
% the comparison is not decided by noise luck.
% Called with no inputs, it runs a demo: MMSE-DFE on the order-3 sim channel at Q = 4.

%% Section 1: inputs
if nargin == 0, [eqFun, pAll, rAll, x, Q] = example_input(); end   % demo at the end of this file
if nargin < 6, opts = struct(); end
defaults = struct('noisegen', @awgnnoisegen, 'nBlocks', 5, 'blockPeriods', 20, ...
    'guard', 50, 'seedOffset', 1e6);
for f = fieldnames(defaults).'
    if ~isfield(opts, f{1}), opts.(f{1}) = defaults.(f{1}); end
end
x      = x(:);
N      = numel(x);
nPhase = numel(pAll);
sigma2 = ((1/6) / Q)^2;
levels = unique(x);
assert(numel(levels) == 4, 'select_phase: x must contain the four PAM4 levels.');

grayBits = [0 0; 0 1; 1 1; 1 0];                     % ascending levels -> Gray bits
% bitErrTable(i, j): bit errors when level j is sent and level i is decided
bitErrTable = sum(abs(permute(grayBits, [1 3 2]) - permute(grayBits, [3 1 2])), 3);
[~, idxX] = ismember(x, levels);
idxBlock  = repmat(idxX, opts.blockPeriods, 1);
counted   = (opts.guard + 1 : opts.blockPeriods * N - opts.guard).';

%% Section 2: Monte Carlo at every phase (same noise for every phase)
noise = cell(1, opts.nBlocks);
for b = 1:opts.nBlocks
    noise{b} = opts.noisegen(opts.blockPeriods * N, Q, opts.seedOffset + b);
end
bitErrPhase = zeros(1, nPhase);
for ph = 1:nPhase
    rBlock = repmat(rAll(:, ph), opts.blockPeriods, 1);
    for b = 1:opts.nBlocks
        xHat = eqFun(rBlock + noise{b}, pAll{ph}, sigma2);
        [found, iDec] = ismember(xHat, levels);
        assert(all(found), 'select_phase: eqFun must decide among the levels unique(x).');
        bitErrPhase(ph) = bitErrPhase(ph) + ...
            sum(bitErrTable(sub2ind([4 4], iDec(counted), idxBlock(counted))));
    end
end
berPhase = bitErrPhase / (2 * opts.nBlocks * numel(counted));

%% Section 3: pick the phase
% Lowest BER; ties (e.g. no errors at several phases) go to the largest ||p||.
normP = cellfun(@norm, pAll);
[~, order] = sortrows([berPhase(:), -normP(:)]);
phiBest = order(1) - 1;

%% Section 4: standalone demo (no inputs): print and plot
if nargin == 0
    fprintf('select_phase demo (MMSE-DFE, order-3 channel, Q = %g, %d x %d symbols per phase):\n', ...
        Q, opts.nBlocks, numel(counted));
    fprintf('  best phase %d: BER %.3e (%d bit errors)\n', phiBest, berPhase(phiBest + 1), ...
        bitErrPhase(phiBest + 1));
    figure;
    semilogy(0:nPhase-1, berPhase, 'o-', 'LineWidth', 1.2);
    hold on;
    semilogy(phiBest, berPhase(phiBest + 1), 'p', 'MarkerSize', 14, 'MarkerFaceColor', 'r');
    grid on; box on;
    xlabel('sampling phase'); ylabel('BER');
    title(sprintf('MMSE-DFE BER vs sampling phase at Q = %g (star: best)', Q));
    clear phiBest
end
end

%% Local functions
function [eqFun, pAll, rAll, x, Q] = example_input()
% Demo used when select_phase is called with no inputs: the sim.m channel
% (PRBS9Q, SerDes shaping, order-3 Butterworth with -6 dB at 100 GHz),
% sampled at all 32 phases, equalized by the MMSE-DFE at Q = 4.
sps = 32;  Q = 4;
[yTx, xZoh, hSer] = datagen('PRBS9Q');
hCh   = channelgen(100, 3);
rxLin = conv(yTx, hCh);
L  = numel(xZoh);
rx = rxLin(1:L);
rx(1:numel(rxLin) - L) = rx(1:numel(rxLin) - L) + rxLin(L+1:end);   % periodic record
x  = xZoh(1:sps:end);
pulse = conv(conv(ones(sps, 1), hSer), hCh);
pAll  = arrayfun(@(phi) pulse(phi + 1 : sps : end), 0:sps-1, 'UniformOutput', false);
rAll  = cell2mat(arrayfun(@(phi) rx(phi + 1 : sps : end), 0:sps-1, 'UniformOutput', false));
levels = unique(x);
eqFun = @(y, p, s2) mmse_dfe(y, p, s2, levels);
end
