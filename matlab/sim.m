% End-to-end simulation: PRBS data (datagen) -> Butterworth channel
% (channelgen) -> sample once per UI at a per-receiver phase -> white or
% colored noise (awgnnoisegen / colorednoisegen) -> ZF-LE, MMSE-LE, ZF-DFE,
% MMSE-DFE, PR-MLSE (zf_le / mmse_le / zf_dfe / mmse_dfe / pr_mlse).
% Each receiver's sampling phase is chosen first by simulated BER at
% phaseSelQ (select_phase); then the measured BER (Q in QsSim) is plotted
% against the matched-filter bound (MFB).
% Run from the matlab/ folder.

close all; clear; clc;

%% Settings
pattern = 'PRBS9Q';                                  % 'PRBS9Q' or 'PRBS13Q'
sps     = 32;                                        % samples per symbol (5/32 ps grid)
f6dBGHz = 100;                                       % Butterworth -6 dB frequency (GHz)
order   = 3;                                         % Butterworth order
Qs      = 1:0.5:7;                                   % Q sweep, sigma = (1/6)/Q per symbol-rate sample (MFB curve)
QsSim   = Qs(Qs <= 6);                               % Q points simulated for the receivers
noiseType = 'colored';                                 % 'white' (awgnnoisegen) or 'colored' (colorednoisegen)

phaseSelQ      = 4;                                  % Q at which each receiver's sampling phase is chosen
phaseSelBlocks = 5;                                  % noise blocks per phase in the phase selection

targetBitErr = 200;                                  % bit errors required for each receiver at each Q
blockPeriods = 20;                                   % PRBS periods per Monte Carlo block
maxSymbols   = 1e8;                                  % cap per Q point; hitting it marks the point incomplete
guard        = 50;                                   % symbols not counted at each end of a block

prLp = 31;                                           % PR-MLSE prefilter P taps
prLq = 5;                                            % PR-MLSE target Q taps (4^(prLq-1) Viterbi states)

%% Data and channel (32 samples per UI)
% datagen: one PRBS period, held for sps samples and shaped by the SerDes
% impulse response (linear convolution). channelgen: order-3 Butterworth taps.
[yTx, xZoh, hSer] = datagen(pattern);
hCh = channelgen(f6dBGHz, order);
rxLin = conv(yTx, hCh);                              % linear: one period plus the filter tails

% Fold the tails back onto the start: the record becomes one period of the
% periodic signal (circular convolution), so FFT-based receivers are exact.
L  = numel(xZoh);                                    % one period, N*sps samples
rx = rxLin(1:L);
tail = rxLin(L+1:end);
rx(1:numel(tail)) = rx(1:numel(tail)) + tail;

x = xZoh(1:sps:end);                                 % transmitted symbols x_k
N = numel(x);

%% Symbol-rate channel and sampling at every phase (1 sample per UI)
% One held UI through the SerDes shaping and the Butterworth channel gives the
% pulse. Sampling it every sps samples at phase phi gives the symbol-spaced
% channel p_k = pulse(phi + k*sps); sampling rx at the same phase gives
% r_k = sum_m p_m x_{k-m} (circular). Built for every phi = 0..sps-1; only the
% phase within the UI matters (a whole-UI delay just shifts p).
pulse = conv(conv(ones(sps, 1), hSer), hCh);
pAll  = cell(1, sps);                                % pAll{phi+1}: channel taps at phase phi
rAll  = zeros(N, sps);                               % rAll(:, phi+1): received samples at phase phi
for phi = 0:sps-1
    pAll{phi + 1}    = pulse(phi + 1 : sps : end);
    rAll(:, phi + 1) = rx(phi + 1 : sps : end);
    rModel = real(ifft(fft(x) .* fft(pAll{phi + 1}, N)));   % circular conv of x with p
    assert(max(abs(rAll(:, phi + 1) - rModel)) < 1e-12 * max(abs(rx)), ...
        'sampled rx does not match x (*) p at phase %d', phi);
end
[~, iPeak] = max(pulse);
phiPeak = mod(iPeak - 1, sps);                       % phase of the pulse peak (reference only)

%% Receivers and noise
% Every receiver has the common interface xHat = eq(y, p, sigma2) (sigma2 is
% unused by the ZF designs), so the phase selection and the sweep call them
% the same way. All are designed for white noise (MMSE uses sigma^2 as if white).
levels  = unique(x);                                 % the file's levels, so decisions compare exactly
rxNames = {'ZF-LE', 'MMSE-LE', 'ZF-DFE', 'MMSE-DFE', 'PR-MLSE'};
eqs     = {@(y, p, s2) zf_le(y, p, levels), ...
           @(y, p, s2) mmse_le(y, p, s2, levels), ...
           @(y, p, s2) zf_dfe(y, p, levels), ...
           @(y, p, s2) mmse_dfe(y, p, s2, levels), ...
           @(y, p, s2) pr_mlse(y, p, s2, prLp, prLq, levels)};
nRx = numel(rxNames);

% Both generators give variance sigma^2 = ((1/6)/Q)^2 per symbol-rate sample;
% colored noise has the spectrum of generate_shaped_noise.m folded to 1 sample/UI.
switch noiseType
    case 'white',   noisegen = @awgnnoisegen;
    case 'colored', noisegen = @colorednoisegen;
    otherwise, error('noiseType must be ''white'' or ''colored''.');
end

%% Sampling phase selection per receiver (simulated BER at phaseSelQ)
% select_phase runs one receiver at every phase on the same phaseSelBlocks noise
% blocks (seeds 1e6 + b, apart from the sweep's seeds) and returns the phase
% with the lowest BER. The phase is then kept for the whole Q sweep.
selOpts = struct('noisegen', noisegen, 'nBlocks', phaseSelBlocks, ...
    'blockPeriods', blockPeriods, 'guard', guard);
phiSel = zeros(1, nRx);
berSel = zeros(sps, nRx);  errSel = zeros(sps, nRx);
fprintf('Sampling phase selection at Q = %g (%s noise; pulse peak at phase %d):\n', ...
    phaseSelQ, noiseType, phiPeak);
for m = 1:nRx
    tSel = tic;
    [phiSel(m), berSel(:, m), errSel(:, m)] = select_phase(eqs{m}, pAll, rAll, x, phaseSelQ, selOpts);
    fprintf('  %-8s phase %2d: BER %.3e (%4d) | at the pulse peak: %.3e | %.1f s\n', rxNames{m}, ...
        phiSel(m), berSel(phiSel(m) + 1, m), errSel(phiSel(m) + 1, m), berSel(phiPeak + 1, m), toc(tSel));
end
pSel = pAll(phiSel + 1);                             % channel taps per receiver
rSel = num2cell(rAll(:, phiSel + 1), 1);             % received samples per receiver

hPhase = figure;
markers = {'^-', 'v-', 's-', 'd-', 'p-'};
for m = 1:nRx
    h = semilogy(0:sps-1, berSel(:, m), markers{m}, 'LineWidth', 1.2, 'MarkerSize', 4, ...
        'DisplayName', sprintf('%s (phase %d)', rxNames{m}, phiSel(m)));
    hold on;
    semilogy(phiSel(m), berSel(phiSel(m) + 1, m), 'o', 'MarkerSize', 10, 'Color', h.Color, ...
        'MarkerFaceColor', h.Color, 'HandleVisibility', 'off');
end
xline(phiPeak, '--', 'pulse peak', 'HandleVisibility', 'off');
grid on; box on;
xlabel(sprintf('sampling phase (of %d per UI)', sps)); ylabel('BER');
title(sprintf('Sampling phase selection at Q = %g, %s noise (filled: chosen phase)', ...
    phaseSelQ, noiseType));
legend('Location', 'best');

%% Monte Carlo BER (all receivers)
% Each block: blockPeriods copies of each receiver's periodic r (so the
% circular FFT filtering is exact for the signal) plus fresh noise with
% sigma = (1/6)/Q. The noise is added after sampling, so every receiver gets
% the same noise samples, whatever its phase.
% Noise seed = block index: fresh noise per block, and the same draws at every
% Q (only scaled). Blocks are added until every receiver has targetBitErr bit
% errors (or maxSymbols). The first and last `guard` symbols of each block are
% not counted (the DFE feedback history starts at the top level, the Viterbi
% has an unknown start and a free end, and the noise wraps around the block edge).
grayBits = [0 0; 0 1; 1 1; 1 0];                     % ascending levels -> Gray bits
% bitErrTable(i, j): bit errors when level j is sent and level i is decided
bitErrTable = sum(abs(permute(grayBits, [1 3 2]) - permute(grayBits, [3 1 2])), 3);
[~, idxX] = ismember(x, levels);
idxBlock  = repmat(idxX, blockPeriods, 1);           % true level index per block symbol
counted   = (guard + 1 : blockPeriods * N - guard).'; % scored positions in a block
nPerBlock = numel(counted);

nSim = numel(QsSim);
ber  = nan(nSim, nRx);                               % ber(iQ, receiver)
bitErrAll  = zeros(nSim, nRx);                       % accumulated bit errors (iQ, receiver)
symbolsSim = zeros(nSim, 1);  complete = false(nSim, 1);
fprintf('\nMonte Carlo, %s noise, >= %d bit errors per receiver, %d symbols per block:\n', ...
    noiseType, targetBitErr, blockPeriods * N);
for iQ = 1:nSim
    Q = QsSim(iQ);
    sigma2 = ((1/6) / Q)^2;
    bitErr = zeros(1, nRx);  nSym = 0;  b = 0;  tStart = tic;
    while min(bitErr) < targetBitErr && nSym < maxSymbols
        b = b + 1;
        n = noisegen(blockPeriods * N, Q, b);        % one noise block, shared by all receivers
        for m = 1:nRx
            xHat = eqs{m}(repmat(rSel{m}, blockPeriods, 1) + n, pSel{m}, sigma2);
            [~, iDec] = ismember(xHat, levels);
            bitErr(m) = bitErr(m) + sum(bitErrTable(sub2ind([4 4], iDec(counted), idxBlock(counted))));
        end
        nSym = nSym + nPerBlock;
    end
    complete(iQ)   = min(bitErr) >= targetBitErr;
    ber(iQ, :)     = bitErr / (2 * nSym);
    bitErrAll(iQ, :) = bitErr;
    symbolsSim(iQ) = nSym;
    fprintf('  Q %.1f: %8d symbols |', Q, nSym);
    row = [rxNames; num2cell(ber(iQ, :)); num2cell(bitErr)];
    fprintf(' %s %.3e (%4d) |', row{:});
    fprintf(' %.1f s\n', toc(tStart));
    if ~complete(iQ)
        warning('Q = %g stopped at maxSymbols before %d bit errors; not plotted.', Q, targetBitErr);
    end
end

%% Matched-filter bound (MFB)
% An isolated symbol through a matched filter: signal ||p||^2 x, noise
% sigma^2 ||p||^2, so the noise relative to the level spacing is
% sigma / ||p||. Half the PAM4 level spacing is 1/6 and sigma = (1/6)/Q, so
% the distance to a threshold in noise standard deviations is a = Q ||p||.
% Exact Gray PAM4 BER for equally likely levels (as src/theory.py):
%   BER_MFB = (3 Qf(a) + 2 Qf(3a) - Qf(5a)) / 4,   Qf(t) = erfc(t/sqrt(2)) / 2
% ||p|| depends on the phase; the bound uses the largest ||p|| over all phases,
% so it bounds every receiver whatever phase it samples at.
% This assumes white noise. With noiseType = 'colored' it is the white-noise
% reference at the same variance, not the true bound for the colored noise.
normAll = cellfun(@norm, pAll);
[normP, iMfb] = max(normAll);
phiMfb = iMfb - 1;
Ex    = mean(x.^2);
Qf    = @(t) erfc(t / sqrt(2)) / 2;
berMfb = @(Q) (3*Qf(Q*normP) + 2*Qf(3*Q*normP) - Qf(5*Q*normP)) / 4;
SNR_MFB_dB = 10*log10(Ex * normP^2 ./ ((1/6) ./ Qs).^2);

QFine = linspace(min(Qs), max(Qs), 400);
hBer = figure;
semilogy(QFine, berMfb(QFine), '-', 'LineWidth', 1.5, 'DisplayName', 'MFB (theory)');
hold on;
semilogy(Qs, berMfb(Qs), 'o', 'HandleVisibility', 'off');
for m = 1:nRx
    semilogy(QsSim(complete), ber(complete, m), markers{m}, 'LineWidth', 1.2, ...
        'DisplayName', sprintf('%s (simulated, phase %d)', rxNames{m}, phiSel(m)));
end
grid on; box on;
xlabel('Q   (\sigma = (1/6)/Q per symbol-rate sample)'); ylabel('BER');
title(sprintf(['%s, Butterworth order %d (-6 dB at %g GHz), %s noise, max ||p|| = %.3f ' ...
    '(phase %d): SNR_{MFB} = %.1f .. %.1f dB (white-noise formula)'], pattern, order, ...
    f6dBGHz, noiseType, normP, phiMfb, SNR_MFB_dB(1), SNR_MFB_dB(end)));
legend('Location', 'southwest');

%% Save the plots and the results tables
% <name>.csv: one row per simulated Q; for each receiver its sampling phase,
% BER and accumulated bit errors; bits = 2 * symbols (counted symbols only).
% <name>_phase.csv: the phase selection at phaseSelQ, one row per phase.
outDir = fullfile('..', 'results', 'sim_matlab');
if ~exist(outDir, 'dir'), mkdir(outDir); end
outName = sprintf('ber_vs_q_%s_bw%d_%s', lower(pattern), order, noiseType);   % e.g. ber_vs_q_prbs9q_bw3_colored
exportgraphics(hBer,   fullfile(outDir, [outName '.png']), 'Resolution', 150);
exportgraphics(hPhase, fullfile(outDir, [outName '_phase.png']), 'Resolution', 150);

results = table(QsSim(:), (1/6) ./ QsSim(:), symbolsSim, 2 * symbolsSim, complete, ...
    berMfb(QsSim(:)), 'VariableNames', {'Q', 'sigma', 'symbols', 'bits', 'complete', 'ber_mfb'});
phaseResults = table((0:sps-1).', normAll(:), 'VariableNames', {'phase', 'norm_p'});
for m = 1:nRx
    key = lower(strrep(rxNames{m}, '-', '_'));       % e.g. 'zf_le', 'pr_mlse'
    results.(['phase_' key])      = repmat(phiSel(m), nSim, 1);
    results.(['ber_' key])        = ber(:, m);
    results.(['bit_errors_' key]) = bitErrAll(:, m);
    phaseResults.(['ber_' key])        = berSel(:, m);
    phaseResults.(['bit_errors_' key]) = errSel(:, m);
end
writetable(results,      fullfile(outDir, [outName '.csv']));
writetable(phaseResults, fullfile(outDir, [outName '_phase.csv']));
fprintf('Saved %s.png/.csv and %s_phase.png/.csv in %s\n', outName, outName, outDir);
disp(results);
