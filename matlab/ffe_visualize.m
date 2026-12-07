% FFE of each sim.m receiver at its chosen sampling phase: magnitude response
% (with the channel at that phase, dashed) and the taps.
%   ZF-LE, MMSE-LE, ZF-DFE, MMSE-DFE : FFE = matched filter * W (two-sided)
%   PR-MLSE                          : FFE = prefilter P (causal, prLp taps)
% The phases are read from the sim.m results table for the chosen
% configuration (results/sim_matlab/ber_vs_q_<pattern>_bw<order>_<noise>.csv).
% Run from the matlab/ folder.

close all; clear; clc;

%% Settings
pattern   = 'PRBS9Q';                                % 'PRBS9Q' or 'PRBS13Q'
order     = 3;                                       % Butterworth order (3 or 10)
noiseType = 'colored';                               % 'white' or 'colored'
f6dBGHz   = 100;                                     % Butterworth -6 dB frequency (GHz), as in sim.m
sps       = 32;                                      % samples per symbol
baudGHz   = 200;                                     % symbol rate (UI = 5 ps)
designQ   = 4;                                       % Q for the MMSE / PR-MLSE designs (sim.m phaseSelQ)
maxLag    = 20;                                      % LE / DFE: taps shown at lags -maxLag..maxLag
tapThresh = 1e-2;                                    % stem plot: show taps with |tap| >= tapThresh * max|tap|
prLp      = 31;                                      % PR-MLSE prefilter P taps (as in sim.m)
prLq      = 5;                                       % PR-MLSE target taps (as in sim.m)

%% Chosen sampling phases (from the sim.m results table)
rxNames = {'ZF-LE', 'MMSE-LE', 'ZF-DFE', 'MMSE-DFE', 'PR-MLSE'};
rxKeys  = {'zf_le', 'mmse_le', 'zf_dfe', 'mmse_dfe', 'pr_mlse'};
nRx     = numel(rxNames);
simName = sprintf('ber_vs_q_%s_bw%d_%s', lower(pattern), order, noiseType);
T = readtable(fullfile('..', 'results', 'sim_matlab', [simName '.csv']));
phiSel = zeros(1, nRx);
for m = 1:nRx
    phiSel(m) = T.(['phase_' rxKeys{m}])(1);         % same phase on every row
end
fprintf('%s: chosen phases %s\n', simName, ...
    strjoin(compose('%s %d', string(rxNames(:)), phiSel(:)), ', '));

%% Symbol-rate channel at each receiver's phase (as in sim.m)
% One held UI through the SerDes shaping and the Butterworth channel gives the
% pulse; sampling it every sps samples from phase phi gives p_k = pulse(phi + k*sps).
% r is the noiseless received period at that phase (x circularly convolved with p),
% the input used in the next section to design each receiver.
[~, xZoh, hSer] = datagen(pattern);
hCh   = channelgen(f6dBGHz, order);
pulse = conv(conv(ones(sps, 1), hSer), hCh);
x     = xZoh(1:sps:end);                             % transmitted symbols x_k
N     = numel(x);
pSel  = cell(1, nRx);                                % pSel{m}: channel taps at receiver m's phase
rSel  = cell(1, nRx);                                % rSel{m}: noiseless samples at that phase
for m = 1:nRx
    pSel{m} = pulse(phiSel(m) + 1 : sps : end);
    rSel{m} = real(ifft(fft(x) .* fft(pSel{m}, N)));
end

%% FFE taps of each receiver
% Each receiver is called once on its noiseless period, only to get the design
% in info. Convention for all FFEs: z_k = sum_lag tap(lag) * r_{k-lag}.
%   LE / DFE : the FFE is MF(D) W(D), a response on the N-point FFT grid
%              (cyclic). Its taps are ifft(MF .* W); index n is lag n, so the
%              negative lags wrap to the end. Kept at lags -maxLag..maxLag.
%   PR-MLSE  : the FFE is the causal prefilter P, lags 0..prLp-1.
% The MMSE designs use sigma^2 at designQ; the ZF designs do not depend on Q.
levels = unique(x);
sigma2 = ((1/6) / designQ)^2;
ffeLag = cell(1, nRx);
ffeTap = cell(1, nRx);
for m = 1:nRx
    y = rSel{m};  p = pSel{m};
    switch rxNames{m}
        case 'ZF-LE',    [~, ~, info] = zf_le(y, p, levels);
        case 'MMSE-LE',  [~, ~, info] = mmse_le(y, p, sigma2, levels);
        case 'ZF-DFE',   [~, ~, info] = zf_dfe(y, p, levels);
        case 'MMSE-DFE', [~, ~, info] = mmse_dfe(y, p, sigma2, levels);
        case 'PR-MLSE',  [~, ~, info] = pr_mlse(y, p, sigma2, prLp, prLq, levels);
    end
    if strcmp(rxNames{m}, 'PR-MLSE')
        ffeLag{m} = (0:prLp-1).';
        ffeTap{m} = info.P;
    else
        wFull = real(ifft(info.MF .* info.W));       % all N taps, cyclic
        ffeLag{m} = (-maxLag:maxLag).';
        ffeTap{m} = wFull(mod(ffeLag{m}, N) + 1);
        lost = 1 - sum(ffeTap{m}.^2) / sum(wFull.^2);   % energy beyond |lag| maxLag
        fprintf('%-8s: %d taps kept, energy beyond |lag| %d: %.1e\n', ...
            rxNames{m}, numel(ffeTap{m}), maxLag, lost);
    end
end

%% Figure 1: magnitude and phase responses, omega = -omegaMax .. omegaMax
% DTFT of the taps, H(omega) = sum_lag tap(lag) exp(-j omega lag), omega in
% rad per symbol (omega = pi is Nyquist, 100 GHz; pi/2 is 50 GHz). Each FFE is
% normalized to 0 dB at DC (taps divided by their sum). The channel at each
% distinct chosen phase is drawn dashed (several receivers may share a phase).
% Phase: unwrapped, shifted by a multiple of 2 pi so it is 0 at DC. A tap delay
% of d UI adds a straight line -d*omega (e.g. LE/DFE main tap at lag -2 -> +2*omega).
omegaMax = pi/2;                                     % plotted range -omegaMax .. omegaMax
nPts  = 2049;                                        % odd, so omega = 0 is on the grid
omega = linspace(-omegaMax, omegaMax, nPts).';
iDC   = (nPts + 1) / 2;                            % index of omega = 0

figure;
tiledlayout(2, 1, 'TileSpacing', 'compact');
axMag = nexttile; hold on;
axPh  = nexttile; hold on;
for m = 1:nRx
    w = ffeTap{m} / sum(ffeTap{m});                  % DC gain 0 dB
    H = exp(-1j * omega * ffeLag{m}.') * w;
    name = sprintf('FFE %s, phase %d', rxNames{m}, phiSel(m));
    plot(axMag, omega/pi, 20*log10(abs(H)), 'LineWidth', 1.5, 'DisplayName', name);
    plot(axPh,  omega/pi, phase_from_dc(H, iDC) / pi, 'LineWidth', 1.5, 'DisplayName', name);
end
phases = unique(phiSel);
grayLevels = linspace(0, 0.6, numel(phases));
for i = 1:numel(phases)
    p  = pSel{find(phiSel == phases(i), 1)};
    Hc = exp(-1j * omega * (0:numel(p)-1)) * p;
    name = sprintf('channel, phase %d', phases(i));
    plot(axMag, omega/pi, 20*log10(abs(Hc)), '--', 'Color', grayLevels(i) * [1 1 1], ...
        'LineWidth', 1.2, 'DisplayName', name);
    plot(axPh,  omega/pi, phase_from_dc(Hc, iDC) / pi, '--', 'Color', grayLevels(i) * [1 1 1], ...
        'LineWidth', 1.2, 'DisplayName', name);
end
grid(axMag, 'on'); box(axMag, 'on');
xlabel(axMag, '\omega / \pi  (rad per symbol / \pi; 1 = 100 GHz)'); ylabel(axMag, 'magnitude (dB)');
title(axMag, sprintf('FFE (0 dB at DC) and channel at the chosen phase: %s, Butterworth order %d, %s noise', ...
    pattern, order, noiseType));
legend(axMag, 'Location', 'south');
grid(axPh, 'on'); box(axPh, 'on');
xlabel(axPh, '\omega / \pi  (rad per symbol / \pi; 1 = 100 GHz)'); ylabel(axPh, 'phase / \pi');
title(axPh, 'Phase (unwrapped, 0 at DC)');

%% Figure 2: FFE taps, one panel per receiver (not normalized)
% Each FFE is shifted so its largest tap is at lag 0 (a pure delay; it does not
% change the filter), and only the span from the first to the last tap with
% |tap| >= tapThresh * max|tap| is drawn. All panels share the same x-axis.
relLag = cell(1, nRx);  relTap = cell(1, nRx);
for m = 1:nRx
    [~, iMain] = max(abs(ffeTap{m}));
    big  = find(abs(ffeTap{m}) >= tapThresh * abs(ffeTap{m}(iMain)));
    keep = big(1) : big(end);
    relLag{m} = ffeLag{m}(keep) - ffeLag{m}(iMain);
    relTap{m} = ffeTap{m}(keep);
end
xMax = max(cellfun(@(l) max(abs(l)), relLag));       % common symmetric x-range
figure;
tiledlayout(nRx, 1, 'TileSpacing', 'compact');
for m = 1:nRx
    nexttile;
    stem(relLag{m}, relTap{m}, 'filled', 'MarkerSize', 3);
    xlim([-xMax - 0.5, xMax + 0.5]);
    grid on; box on;
    ylabel('tap value');
    title(sprintf('FFE %s, phase %d (%d taps shown, sum %.3f)', rxNames{m}, phiSel(m), ...
        numel(relTap{m}), sum(relTap{m})));
end
xlabel(sprintf('tap lag relative to the largest tap (UI); taps >= %g x max shown', tapThresh));

%% Save the shown taps (one CSV per receiver)
% results/ffe_sim_matlab/<simName>/ffe_<rx>_phase<phi>.csv, columns lag, tap:
% lag relative to the largest tap (UI), not normalized,
% z_k = sum_lag tap(lag) * r_{k-lag} up to a delay.
outDir = fullfile('..', 'results', 'ffe_sim_matlab', simName);
if ~exist(outDir, 'dir'), mkdir(outDir); end
for m = 1:nRx
    file = fullfile(outDir, sprintf('ffe_%s_phase%d.csv', rxKeys{m}, phiSel(m)));
    writetable(table(relLag{m}, relTap{m}, 'VariableNames', {'lag', 'tap'}), file);
end
fprintf('Saved %d FFE tap files in %s\n', nRx, outDir);

%% Local functions
function ph = phase_from_dc(H, iDC)
% Unwrapped phase of H, shifted by a multiple of 2 pi so that it is 0 at index
% iDC (omega = 0; H(iDC) is real and positive for the normalized FFE).
ph = unwrap(angle(H));
ph = ph - 2*pi * round(ph(iDC) / (2*pi));
end
