function [xHat, zU, info] = mmse_dfe(y, p, sigma2, levels)
% MMSE_DFE  Ideal (infinite-length) MMSE DFE, Cioffi EE379A Ch. 3 notation.
%   [xHat, zU, info] = mmse_dfe(y, p, sigma2, levels)
%   y      : received sequence, one sample per symbol, y = p * x + n
%   p      : symbol-spaced channel taps p_k, p(1) at lag 0
%   sigma2 : noise variance per sample, sigma^2 = N0/2
%   levels : PAM levels (default stored PAM4 [-0.5 -1/6 1/6 0.5])
%   xHat   : decisions x̂_k, aligned with x (xHat(k) estimates x_k)
%   zU     : unbiased slicer input z'_U,k, ~x_k + error
%   info   : design quantities
% The filters are applied by FFT over the whole record (circular): exact for a
% cyclic (periodic) record; for a linear record, discard a guard of symbols at
% both ends. The feedback history starts at the top level (as in src/dfe.py).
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

%% Section 2: spectral factorization  Q(D) + 1/SNR_MFB = gamma0 * G(D) * G*(D^-*)
% A pure delay or negligible end taps do not change Q(D): factor the trimmed taps.
pTrim = p;
pTrim(abs(pTrim) < 1e-10 * max(abs(pTrim))) = 0;
pEff  = pTrim(find(pTrim, 1, 'first') : find(pTrim, 1, 'last'));
nu    = numel(pEff) - 1;                             % channel memory
Q     = conv(pEff, flipud(pEff)) / normP^2;          % Q(D), lags -nu..nu (lag 0 at Q(nu+1))
R     = Q;
R(nu + 1) = R(nu + 1) + 1 / SNR_MFB;                 % Q(D) + 1/SNR_MFB: add to lag 0 only
if nu == 0
    G = 1;
else
    rho = roots(R);                                  % come in pairs rho, 1/rho
    if any(abs(abs(rho) - 1) < 1e-10)                % only possible when sigma2 = 0
        error('mmse_dfe: Q(D) + 1/SNR_MFB has zeros on the unit circle.');
    end
    G = real(poly(rho(abs(rho) < 1))).';             % monic, G(D) = 1 + G(2) D + ...
end
gamma0 = R(nu + 1) / (G.' * G);                      % lag 0: Q_0 + 1/SNR_MFB = gamma0 * ||G||^2
recon  = gamma0 * conv(G, flipud(G));
assert(max(abs(recon - R)) < 1e-10 * max(abs(R)), 'mmse_dfe: spectral factor does not reconstruct Q(D) + 1/SNR_MFB.');

%% Section 3: matched filter, then feedforward filter W(D)
% Both are applied by FFT over the whole record (circular).
N = numel(y);

% 3a. Matched filter P*(D^-*)/||p||: effective channel ||p|| Q(D)
%     (symmetric, main tap ||p|| at lag 0), noise becomes colored.
MF  = conj(fft(p, N)) / normP;
yMF = real(ifft(fft(y) .* MF));

% 3b. Feedforward filter W(D) = 1/(gamma0 ||p|| G*(D^-*)). Since
%     Q = gamma0 G G* - 1/SNR_MFB, the effective channel becomes
%     G(D) - 1/(SNR_MMSE_DFE G*(D^-*)): post-cursor ISI G(2:end), a cursor
%     shrunk to 1 - 1/SNR_MMSE_DFE (the MMSE bias), and residual precursor ISI.
W = 1 ./ (gamma0 * normP * conj(fft(G, N)));
z = real(ifft(fft(yMF) .* W));

%% Section 4: feedback filter B(D) = G(D), bias removal and slicer
% z'_k = z_k - sum_{i>=1} G(i+1) x̂_{k-i}; z'_k ~ (1 - 1/SNR_MMSE_DFE) x_k + error.
% Unbiased: z'_U,k = z'_k * SNR_MMSE_DFE / (SNR_MMSE_DFE - 1), sliced at the
% midpoints (exact midpoint -> lower); the same decisions as slicing z'_k at
% thresholds scaled by the bias, as in src/dfe.py.
SNR_MMSE_DFE   = gamma0 * SNR_MFB;
SNR_MMSE_DFE_U = SNR_MMSE_DFE - 1;
bias = 1 - 1 / SNR_MMSE_DFE;                         % cursor gain of z'_k
B    = G;                                            % B(D) = G(D); B(D) - 1 acts on past decisions
b    = B(2:end);
thr  = (levels(1:end-1) + levels(2:end)) / 2;        % slicer thresholds (midpoints)
past = repmat(levels(end), numel(b), 1);             % x̂_{k-1}, x̂_{k-2}, ... (newest first)
zU   = zeros(N, 1);
xHat = zeros(N, 1);
for k = 1:N
    zU(k)   = (z(k) - b.' * past) / bias;            % unbiased slicer input z'_U,k
    xHat(k) = levels(1 + sum(zU(k) > thr));
    if ~isempty(b), past = [xHat(k); past(1:end-1)]; end
end

% With correct decisions, z'_U,k = x_k + error with variance Ex / SNR_MMSE_DFE_U.
info = struct('normP', normP, 'Ex', Ex, 'SNR_MFB', SNR_MFB, 'G', G, 'gamma0', gamma0, ...
    'MF', MF, 'W', W, 'B', B, 'bias', bias, ...
    'SNR_MMSE_DFE', SNR_MMSE_DFE, 'SNR_MMSE_DFE_U', SNR_MMSE_DFE_U);

%% Section 5: standalone example (no inputs): errors and plots
if nargin == 0
    fprintf('MMSE-DFE example: G = %s, gamma0 = %.4f\n', mat2str(G.', 4), gamma0);
    fprintf('  SNR_MFB %.2f dB, SNR_MMSE-DFE %.2f dB, unbiased %.2f dB\n', ...
        10*log10(SNR_MFB), 10*log10(SNR_MMSE_DFE), 10*log10(SNR_MMSE_DFE_U));
    fprintf('  symbol errors: %d of %d\n', nnz(xHat ~= xTrue), N);

    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    stem(0:numel(B)-1, B, 'filled');
    grid on; box on;
    xlabel('lag (symbols)'); ylabel('tap value');
    title('Feedback filter B(D) = G(D): B(1) = 1 is the cursor, B(2:end) are fed back');
    nexttile; hold on;
    plot(1:N, xTrue, 'x', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'x_k (sent)');
    plot(1:N, zU, 'o', 'LineWidth', 1.2, 'DisplayName', 'z''_{U,k} (unbiased slicer input)');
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
% Small example used when mmse_dfe is called with no inputs: the zf_dfe
% example (8 PAM4 symbols, 3-tap channel with a precursor, circular) plus
% white Gaussian noise with sigma = (1/6)/Q at Q = 4 (repo convention).
x = [0.5; -1/6; 1/6; -0.5; -0.5; 1/6; 0.5; 0.5];
p = [0.3; 1; 0.4];
sigma2 = ((1/6) / 4)^2;
noise = sqrt(sigma2) * randn(RandStream('mt19937ar', 'Seed', 1), size(x));
y = real(ifft(fft(x) .* fft(p, numel(x)))) + noise;  % y = p (*) x + n, circular
end
