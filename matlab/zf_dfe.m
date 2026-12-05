function [xHat, zPrime, info] = zf_dfe(y, p, levels)
% ZF_DFE  Ideal (infinite-length) zero-forcing DFE, Cioffi EE379A Ch. 3 notation.
%   [xHat, zPrime, info] = zf_dfe(y, p, levels)
%   y      : received sequence, one sample per symbol, y = p * x + n
%   p      : symbol-spaced channel taps p_k, p(1) at lag 0
%   levels : PAM levels (default stored PAM4 [-0.5 -1/6 1/6 0.5])
%   xHat   : decisions x̂_k, aligned with x (xHat(k) estimates x_k)
%   zPrime : slicer input z'_k (feedforward output minus feedback), ~x_k + noise
%   info   : design quantities (normP, Ex, Pc, eta0, MF, W, B, noiseGain)
% The filters are applied by FFT over the whole record (circular): exact for a
% cyclic (periodic) record; for a linear record, discard a guard of symbols at
% both ends. The feedback history starts at the top level (as in src/dfe.py).
% Called with no inputs, it runs a small noiseless example (end of this file),
% prints the symbol errors and plots the feedback taps and the slicer input.

%% Section 1: inputs
if nargin == 0, [y, p, xTrue] = example_input(); end % small example at the end of this file
if nargin < 3, levels = [-0.5; -1/6; 1/6; 0.5]; end
y      = y(:);
p      = p(:);
levels = sort(levels(:));
Ex     = mean(levels.^2);                            % Ēx, energy per dimension
normP  = norm(p);                                    % ‖p‖

%% Section 2: spectral factorization  Q(D) = eta0 * Pc(D) * Pc*(D^-*)
% A pure delay or negligible end taps do not change Q(D): factor the trimmed taps.
pTrim = p;
pTrim(abs(pTrim) < 1e-10 * max(abs(pTrim))) = 0;
pEff  = pTrim(find(pTrim, 1, 'first') : find(pTrim, 1, 'last'));
nu    = numel(pEff) - 1;                             % channel memory
Q     = conv(pEff, flipud(pEff)) / normP^2;          % Q(D), lags -nu..nu (lag 0 at Q(nu+1))
if nu == 0
    Pc = 1;
else
    rho = roots(Q);                                  % come in pairs rho, 1/rho
    if any(abs(abs(rho) - 1) < 1e-10)
        error('zf_dfe: Q(D) has zeros on the unit circle; the ZF-DFE does not exist.');
    end
    Pc = real(poly(rho(abs(rho) < 1))).';            % monic, Pc(D) = 1 + Pc(2) D + ...
end
eta0 = Q(nu + 1) / (Pc.' * Pc);                      % lag 0: Q_0 = eta0 * ||Pc||^2
recon = eta0 * conv(Pc, flipud(Pc));
assert(max(abs(recon - Q)) < 1e-10 * max(abs(Q)), 'zf_dfe: spectral factor does not reconstruct Q(D).');

%% Section 3: matched filter, then feedforward filter W(D)
% Both are applied by FFT over the whole record (circular).
N = numel(y);

% 3a. Matched filter P*(D^-*)/||p||: effective channel ||p|| Q(D)
%     (symmetric, main tap ||p|| at lag 0), noise becomes colored.
MF  = conj(fft(p, N)) / normP;
yMF = real(ifft(fft(y) .* MF));

% 3b. Feedforward filter W(D) = 1/(eta0 ||p|| Pc*(D^-*)): divides out the
%     anticausal half of ||p|| Q(D) = ||p|| eta0 Pc(D) Pc*(D^-*), leaving the
%     causal, monic Pc(D); noise is white again.
W = 1 ./ (eta0 * normP * conj(fft(Pc, N)));
z = real(ifft(fft(yMF) .* W));                       % z_k = x_k + Pc(2) x_{k-1} + ... + noise

%% Section 4: feedback filter B(D) = Pc(D) and slicer
% z'_k = z_k - sum_{i>=1} Pc(i+1) x̂_{k-i}: subtract the post-cursor ISI using
% past decisions, then slice z'_k to the nearest level (exact midpoint -> lower).
B    = Pc;                                           % B(D) = Pc(D); B(D) - 1 acts on past decisions
b    = B(2:end);
thr  = (levels(1:end-1) + levels(2:end)) / 2;        % slicer thresholds (midpoints)
past = repmat(levels(end), numel(b), 1);             % x̂_{k-1}, x̂_{k-2}, ... (newest first)
zPrime = zeros(N, 1);
xHat   = zeros(N, 1);
for k = 1:N
    zPrime(k) = z(k) - b.' * past;
    xHat(k)   = levels(1 + sum(zPrime(k) > thr));
    if ~isempty(b), past = [xHat(k); past(1:end-1)]; end
end

% With correct decisions, z'_k = x_k + noise with variance sigma^2 * noiseGain,
% so SNR_ZF-DFE = Ex / (sigma^2 * noiseGain) = eta0 * SNR_MFB.
noiseGain = 1 / (eta0 * normP^2);
info = struct('normP', normP, 'Ex', Ex, 'Pc', Pc, 'eta0', eta0, ...
    'MF', MF, 'W', W, 'B', B, 'noiseGain', noiseGain);

%% Section 5: standalone example (no inputs): errors and plots
if nargin == 0
    fprintf('ZF-DFE example: Pc = %s, eta0 = %.4f, noise gain %.2f dB\n', ...
        mat2str(Pc.', 4), eta0, 10*log10(noiseGain));
    fprintf('  symbol errors: %d of %d\n', nnz(xHat ~= xTrue), N);

    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    stem(0:numel(B)-1, B, 'filled');
    grid on; box on;
    xlabel('lag (symbols)'); ylabel('tap value');
    title('Feedback filter B(D) = P_c(D): B(1) = 1 is the cursor, B(2:end) are fed back');
    nexttile; hold on;
    plot(1:N, xTrue, 'x', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'x_k (sent)');
    plot(1:N, zPrime, 'o', 'LineWidth', 1.2, 'DisplayName', 'z''_k (slicer input)');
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
% Small noiseless example used when zf_dfe is called with no inputs:
% 8 PAM4 symbols x through a 3-tap channel with a precursor, cyclically.
% The record is circular, so x_1's past symbols are x_8, x_7; both are the top
% level 0.5, which matches the feedback's starting history.
x = [0.5; -1/6; 1/6; -0.5; -0.5; 1/6; 0.5; 0.5];
p = [0.3; 1; 0.4];
y = real(ifft(fft(x) .* fft(p, numel(x))));          % y = p (*) x, circular
end
