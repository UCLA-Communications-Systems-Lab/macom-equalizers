function [xHat, z, info] = zf_le(y, p, levels)
% ZF_LE  Ideal (infinite-length) zero-forcing linear equalizer, Cioffi EE379A
% Ch. 3 notation.
%   [xHat, z, info] = zf_le(y, p, levels)
%   y      : received sequence, one sample per symbol, y = p * x + n
%   p      : symbol-spaced channel taps p_k, p(1) at lag 0
%   levels : PAM levels (default stored PAM4 [-0.5 -1/6 1/6 0.5])
%   xHat   : decisions x̂_k, aligned with x (xHat(k) estimates x_k)
%   z      : slicer input z_k = x_k + noise (all ISI removed)
%   info   : design quantities (normP, Ex, Q, MF, W, noiseGain)
% The filters are applied by FFT over the whole record (circular): exact for a
% cyclic (periodic) record; for a linear record, discard a guard of symbols at
% both ends.
% Called with no inputs, it runs a small noiseless example (end of this file),
% prints the symbol errors and plots the equalizer response and the slicer input.

%% Section 1: inputs
if nargin == 0, [y, p, xTrue] = example_input(); end % small example at the end of this file
if nargin < 3, levels = [-0.5; -1/6; 1/6; 0.5]; end
y      = y(:);
p      = p(:);
levels = sort(levels(:));
Ex     = mean(levels.^2);                            % Ēx, energy per dimension
normP  = norm(p);                                    % ‖p‖

%% Section 2: Q(D) on the FFT grid
% The LE needs no spectral factor: it divides by all of Q(D) = P P* / ||p||^2.
% A channel zero on the unit circle (a spectral null) makes 1/Q infinite.
N  = numel(y);
Pf = fft(p, N);                                      % P(D) on the N-point grid
Q  = abs(Pf).^2 / normP^2;                           % Q(D) on the grid
pTrim = p;
pTrim(abs(pTrim) < 1e-10 * max(abs(pTrim))) = 0;
pEff  = pTrim(find(pTrim, 1, 'first') : find(pTrim, 1, 'last'));
if numel(pEff) > 1 && any(abs(abs(roots(pEff)) - 1) < 1e-10)
    error('zf_le: P(D) has zeros on the unit circle; the ZF-LE does not exist.');
end

%% Section 3: matched filter, then feedforward filter W(D)
% 3a. Matched filter P*(D^-*)/||p||: effective channel ||p|| Q(D).
MF  = conj(Pf) / normP;
yMF = real(ifft(fft(y) .* MF));

% 3b. W(D) = 1/(||p|| Q(D)): divides out all of ||p|| Q(D), so the effective
%     channel is 1 (no ISI at all). Together MF * W = 1/P(D).
W = 1 ./ (normP * Q);
z = real(ifft(fft(yMF) .* W));                       % z_k = x_k + noise

%% Section 4: slicer
% No feedback: slice z_k directly to the nearest level (exact midpoint -> lower).
% Noise at the slicer: sigma^2 * mean(1/|P|^2) = sigma^2 * noiseGain, so
% SNR_ZFE = Ex / (sigma^2 * noiseGain) (Cioffi: noise enhancement of the ZFE).
thr  = (levels(1:end-1) + levels(2:end)) / 2;        % slicer thresholds (midpoints)
xHat = levels(1 + sum(z > thr.', 2));
noiseGain = mean(1 ./ (normP^2 * Q));
info = struct('normP', normP, 'Ex', Ex, 'Q', Q, 'MF', MF, 'W', W, 'noiseGain', noiseGain);

%% Section 5: standalone example (no inputs): errors and plots
if nargin == 0
    fprintf('ZF-LE example: noise gain %.2f dB\n', 10*log10(noiseGain));
    fprintf('  symbol errors: %d of %d\n', nnz(xHat ~= xTrue), N);

    nf = 1024;                                       % fine grid for the response plot
    Pfine = fft(p, nf);
    fNorm = (0:nf/2) / nf;                           % frequency / symbol rate
    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    plot(fNorm, 20*log10(abs(1 ./ Pfine(1:nf/2+1))), 'LineWidth', 1.2);
    grid on; box on;
    xlabel('frequency / symbol rate'); ylabel('|MF \cdot W| (dB)');
    title('ZF-LE response MF(D) W(D) = 1/P(D)');
    nexttile; hold on;
    plot(1:N, xTrue, 'x', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'x_k (sent)');
    plot(1:N, z, 'o', 'LineWidth', 1.2, 'DisplayName', 'z_k (slicer input)');
    yline(thr, ':', 'HandleVisibility', 'off');
    grid on; box on;
    xlabel('symbol k'); ylabel('amplitude');
    title('Slicer input vs sent symbols (dotted: slicer thresholds)');
    legend('Location', 'best');
end
if nargout == 0, clear xHat; end
end

%% Local functions
function [y, p, x] = example_input()
% Small noiseless example used when zf_le is called with no inputs (same as
% zf_dfe): 8 PAM4 symbols x through a 3-tap channel with a precursor, cyclically.
x = [0.5; -1/6; 1/6; -0.5; -0.5; 1/6; 0.5; 0.5];
p = [0.3; 1; 0.4];
y = real(ifft(fft(x) .* fft(p, numel(x))));          % y = p (*) x, circular
end
