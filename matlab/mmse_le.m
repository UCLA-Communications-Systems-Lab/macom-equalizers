function [xHat, zU, info] = mmse_le(y, p, sigma2, levels)
% MMSE_LE  Ideal (infinite-length) MMSE linear equalizer, Cioffi EE379A Ch. 3
% notation.
%   [xHat, zU, info] = mmse_le(y, p, sigma2, levels)
%   y      : received sequence, one sample per symbol, y = p * x + n
%   p      : symbol-spaced channel taps p_k, p(1) at lag 0
%   sigma2 : noise variance per sample, sigma^2 = N0/2
%   levels : PAM levels (default stored PAM4 [-0.5 -1/6 1/6 0.5])
%   xHat   : decisions x̂_k, aligned with x (xHat(k) estimates x_k)
%   zU     : unbiased slicer input z_U,k, ~x_k + error
%   info   : design quantities
% The filters are applied by FFT over the whole record (circular): exact for a
% cyclic (periodic) record; for a linear record, discard a guard of symbols at
% both ends.
% Called with no inputs, it runs a small noisy example (end of this file).

%% Section 1: inputs
if nargin == 0, [y, p, sigma2, xTrue] = example_input(); end % small example at the end of this file
if nargin < 4, levels = [-0.5; -1/6; 1/6; 0.5]; end
y      = y(:);
p      = p(:);
levels = sort(levels(:));
Ex     = mean(levels.^2);                            % Ēx, energy per dimension
normP  = norm(p);                                    % ‖p‖
SNR_MFB = Ex * normP^2 / sigma2;                     % matched-filter bound

%% Section 2: Q(D) + 1/SNR_MFB on the FFT grid
% The LE needs no spectral factor. The added 1/SNR_MFB keeps the denominator
% positive, so (unlike the ZF-LE) a spectral null is not a problem.
N  = numel(y);
Pf = fft(p, N);                                      % P(D) on the N-point grid
Q  = abs(Pf).^2 / normP^2;                           % Q(D) on the grid
R  = Q + 1 / SNR_MFB;                                % Q(D) + 1/SNR_MFB

%% Section 3: matched filter, then feedforward filter W(D)
% 3a. Matched filter P*(D^-*)/||p||: effective channel ||p|| Q(D).
MF  = conj(Pf) / normP;
yMF = real(ifft(fft(y) .* MF));

% 3b. W(D) = 1/(||p|| (Q(D) + 1/SNR_MFB)): effective channel Q/(Q + 1/SNR_MFB),
%     close to 1 where Q >> 1/SNR_MFB, smaller where the channel is weak. The
%     output is biased (cursor 1 - 1/SNR_MMSE_LE) with some residual ISI.
W = 1 ./ (normP * R);
z = real(ifft(fft(yMF) .* W));

%% Section 4: bias removal and slicer
% MSE = Ex * mean((1/SNR_MFB) / (Q + 1/SNR_MFB)),  SNR_MMSE_LE = Ex / MSE,
% cursor gain (bias) = 1 - 1/SNR_MMSE_LE. Unbiased: z_U = z / bias, sliced at
% the midpoints (exact midpoint -> lower); SNR_MMSE_LE_U = SNR_MMSE_LE - 1.
MSE           = Ex * mean((1 / SNR_MFB) ./ R);
SNR_MMSE_LE   = Ex / MSE;
SNR_MMSE_LE_U = SNR_MMSE_LE - 1;
bias = 1 - 1 / SNR_MMSE_LE;
zU   = z / bias;
thr  = (levels(1:end-1) + levels(2:end)) / 2;        % slicer thresholds (midpoints)
xHat = levels(1 + sum(zU > thr.', 2));
info = struct('normP', normP, 'Ex', Ex, 'SNR_MFB', SNR_MFB, 'Q', Q, 'MF', MF, 'W', W, ...
    'MSE', MSE, 'bias', bias, 'SNR_MMSE_LE', SNR_MMSE_LE, 'SNR_MMSE_LE_U', SNR_MMSE_LE_U);

%% Section 5: standalone example (no inputs): errors and plots
if nargin == 0
    fprintf('MMSE-LE example: SNR_MFB %.2f dB, SNR_MMSE-LE %.2f dB, unbiased %.2f dB\n', ...
        10*log10(SNR_MFB), 10*log10(SNR_MMSE_LE), 10*log10(SNR_MMSE_LE_U));
    fprintf('  symbol errors: %d of %d\n', nnz(xHat ~= xTrue), N);

    nf = 1024;                                       % fine grid for the response plot
    Pfine = fft(p, nf);
    Hle = conj(Pfine) ./ (abs(Pfine).^2 + normP^2 / SNR_MFB);   % MF * W on the fine grid
    fNorm = (0:nf/2) / nf;                           % frequency / symbol rate
    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile; hold on;
    plot(fNorm, 20*log10(abs(Hle(1:nf/2+1))), 'LineWidth', 1.2, 'DisplayName', 'MMSE-LE');
    plot(fNorm, 20*log10(abs(1 ./ Pfine(1:nf/2+1))), '--', 'LineWidth', 1.0, 'DisplayName', 'ZF-LE 1/P');
    grid on; box on;
    xlabel('frequency / symbol rate'); ylabel('|MF \cdot W| (dB)');
    title('MMSE-LE response MF(D) W(D) = P^*/(|P|^2 + ||p||^2/SNR_{MFB})');
    legend('Location', 'best');
    nexttile; hold on;
    plot(1:N, xTrue, 'x', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'x_k (sent)');
    plot(1:N, zU, 'o', 'LineWidth', 1.2, 'DisplayName', 'z_{U,k} (unbiased slicer input)');
    yline(thr, ':', 'HandleVisibility', 'off');
    grid on; box on;
    xlabel('symbol k'); ylabel('amplitude');
    title('Unbiased slicer input vs sent symbols (dotted: slicer thresholds)');
    legend('Location', 'best');
end
if nargout == 0, clear xHat; end
end

%% Local functions
function [y, p, sigma2, x] = example_input()
% Small example used when mmse_le is called with no inputs (same as mmse_dfe):
% 8 PAM4 symbols, 3-tap channel with a precursor, circular, plus white
% Gaussian noise with sigma = (1/6)/Q at Q = 4 (repo convention).
x = [0.5; -1/6; 1/6; -0.5; -0.5; 1/6; 0.5; 0.5];
p = [0.3; 1; 0.4];
sigma2 = ((1/6) / 4)^2;
noise = sqrt(sigma2) * randn(RandStream('mt19937ar', 'Seed', 1), size(x));
y = real(ifft(fft(x) .* fft(p, numel(x)))) + noise;  % y = p (*) x + n, circular
end
