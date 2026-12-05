% Export the FFE weights at the best sampling offset of each receiver in
% eq_all_offsets.m (lowest BER at Q = selectQ in its ber_vs_q.csv):
%   ZF-LE : W = 1/F               (two-sided, lags -20..20)
%   ZF-DFE: W = F* / (c G*)       (two-sided, lags -20..20)
%   MLSE  : 31-tap MMSE shortener P (causal, lags 0..30, designed at selectQ)
% The ZF filters are exact on the 511-point PRBS grid; taps beyond |lag| 20
% are below ~1e-6 of the peak (< 1e-12 of the energy) and are dropped.
% Writes results/ffe_best_offsets/ffe_<receiver>_offset<k>.csv (lag, tap),
% read by ffe_visualize.m. Convention: z[k] = sum_lag tap(lag) * r[k - lag].
% Run from the matlab/ folder.

close all; clear; clc;

sps = 32;  selectQ = 3.5;  prefilterLen = 31;  targetLen = 5;  maxLag = 20;
outDir = fullfile('..', 'results', 'ffe_best_offsets');
if ~exist(outDir, 'dir'), mkdir(outDir); end

symbols = readmatrix(fullfile('../info_bits', 'PRBS9Q_GreyCoded_511.csv'));
symbols = symbols(:);
numSym  = numel(symbols);
chanTable = readtable(fullfile('../info_bits', 'channel_0p15625ps_320taps.csv'));
p = conv(ones(sps, 1), chanTable.tap(:));            % one held UI through the channel

T  = readtable(fullfile('..', 'results', 'eq_all_offsets', 'ber_vs_q.csv'));
Tq = T(abs(T.Q - selectQ) < 1e-9, :);
keys    = {'zf_le', 'zf_dfe', 'mlse'};
berCols = {'zf_ber', 'dfe_ber', 'mlse_ber'};

for m = 1:3
    [~, iBest] = min(Tq.(berCols{m}));
    off = Tq.offset(iBest);  D = floor(off / sps);
    f = p(mod(off, sps)+1 : sps : end);              % symbol-spaced channel taps
    F = fft(f, numSym);
    switch m
        case 1
            [lag, w] = cyclic_taps(1 ./ F, maxLag);
        case 2
            [g, c] = zf_dfe_factor(f);
            [lag, w] = cyclic_taps(conj(F) ./ (c * conj(fft(g, numSym))), maxLag);
        case 3
            aRef = circshift(symbols, -D);
            r = real(ifft(fft(aRef) .* F));          % noiseless samples at this offset
            w = mmse_shortener(f, r, aRef, ((1/6)/selectQ)^2, prefilterLen, targetLen);
            lag = (0:prefilterLen-1).';
    end
    file = fullfile(outDir, sprintf('ffe_%s_offset%d.csv', keys{m}, off));
    writetable(table(lag, w, 'VariableNames', {'lag', 'tap'}), file);
    fprintf('%-6s offset %2d -> %s\n', keys{m}, off, file);
end

%% Local functions (copies of the designs in eq_all_offsets.m)
function [lag, w] = cyclic_taps(W, maxLag)
% Taps of a cyclic frequency response W at lags -maxLag..maxLag.
w = real(ifft(W(:)));
lag = (-maxLag:maxLag).';
w = w(mod(lag, numel(W)) + 1);
end

function [g, c] = zf_dfe_factor(f)
% |F|^2 = c |G|^2 with G monic and minimum phase.
f(abs(f) < 1e-10 * max(abs(f))) = 0;
eff = f(find(f, 1, 'first') : find(f, 1, 'last'));
L = numel(eff);
spectrum = conv(eff, flipud(eff));
rt = roots(spectrum);
g = real(poly(rt(abs(rt) < 1)).');
c = spectrum(L) / (g.' * g);
end

function pBest = mmse_shortener(f, r, aRef, sigma2, L, Lq)
% MMSE shortener, monic target, exact periodic moments, target delay swept.
n = numel(r);
R = zeros(L, n);
for ii = 1:L, R(ii, :) = circshift(r, ii-1).'; end
A = R * R.' / n + sigma2 * eye(L);
best = inf;
for Ds = 0 : numel(f) + L - 1 - Lq
    Am = zeros(Lq, n);
    for jj = 1:Lq, Am(jj, :) = circshift(aRef, Ds + jj - 1).'; end
    H = R * Am.' / n;
    B = A \ H;
    red = Am * Am.' / n - H.' * B;
    e1 = ((red + red.') / 2) \ eye(Lq, 1);
    q = e1 / e1(1);
    pv = B * q;
    zClean  = real(ifft(fft(aRef) .* fft(conv(f, pv), n)));
    desired = circshift(real(ifft(fft(aRef) .* fft(q, n))), Ds);
    mse = mean((zClean - desired).^2) + sigma2 * sum(pv.^2);
    if mse < best, best = mse; pBest = pv; end
end
end
