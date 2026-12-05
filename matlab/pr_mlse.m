function [xHat, z, info] = pr_mlse(y, p, sigma2, Lp, Lq, levels)
% PR_MLSE  Partial-response MLSE: MMSE channel shortener (prefilter P, target q)
% followed by a Viterbi detector on the short target q.
%   [xHat, z, info] = pr_mlse(y, p, sigma2, Lp, Lq, levels)
%   y      : received sequence, one sample per symbol, y = p * x + n
%   p      : symbol-spaced channel taps p_k, p(1) at lag 0
%   sigma2 : noise variance per sample (the design assumes white noise)
%   Lp     : prefilter P length in taps (default 31)
%   Lq     : target q length in taps (default 5); the Viterbi has 4^(Lq-1) states
%   levels : PAM levels (default stored PAM4 [-0.5 -1/6 1/6 0.5])
%   xHat   : decisions x̂_k, aligned with x (xHat(k) estimates x_k)
%   z      : prefilter output, z_n ~ sum_j q_j x_{n-D-j} + error
%   info   : design quantities (P, q, delay D, mse, ...)
% Same algebra as eq_all_offsets.m design_shortener / viterbi_pam, with i.i.d.
% symbol moments (src/channel_shortening.py model 'white') and a monic target.
% The prefilter is applied by FFT over the whole record (circular); decisions
% near both ends of a record are less reliable (unknown Viterbi start, free end).
% Called with no inputs, it runs a small noisy example (end of this file).

%% Section 1: inputs
if nargin == 0, [y, p, sigma2, xTrue] = example_input(); end % small example at the end of this file
if nargin < 4 || isempty(Lp), Lp = 31; end
if nargin < 5 || isempty(Lq), Lq = 5; end
if nargin < 6, levels = [-0.5; -1/6; 1/6; 0.5]; end
y      = y(:);
p      = p(:);
levels = sort(levels(:));
Ex     = mean(levels.^2);                            % Ēx, energy per dimension
L      = numel(p);

%% Section 2: shortener design (MMSE, monic target, delay swept)
% Prefilter input vector [y_n .. y_{n-Lp+1}] = H [x_n .. x_{n-Lp-L+2}] + noise,
% H(i, j) = p(j-i+1). Target: z_n ~ sum_{j=0}^{Lq-1} q_j x_{n-D-j}.
% i.i.d. symbols: A = E[y y'] = Ex H H' + sigma2 I, cross = E[y x_target'] =
% Ex H(:, D+1:D+Lq), C = Ex I. For a target q: P = A \ cross * q and
% MSE = q' (C - cross' A^-1 cross) q, minimized with q(1) = 1 (monic).
H = toeplitz([p(1); zeros(Lp-1, 1)], [p.' zeros(1, Lp-1)]);   % Lp x (Lp+L-1)
A = Ex * (H * H.') + sigma2 * eye(Lp);
best = struct('mse', inf);
for D = 0 : Lp + L - 1 - Lq
    cross = Ex * H(:, D+1 : D+Lq);
    B     = A \ cross;
    R     = Ex * eye(Lq) - cross.' * B;
    R     = (R + R.') / 2;
    e1    = R \ eye(Lq, 1);
    q     = e1 / e1(1);                              % monic target, q(1) = 1
    mse   = q.' * R * q;
    if mse < best.mse
        best = struct('P', B * q, 'q', q, 'delay', D, 'mse', mse);
    end
end
P = best.P;  q = best.q;  D = best.delay;

%% Section 3: prefilter P
% z_n = sum_i P_i y_{n-i}, applied by FFT over the whole record (circular).
N = numel(y);
z = real(ifft(fft(y) .* fft(P, N)));                 % z_n ~ sum_j q_j x_{n-D-j}

%% Section 4: Viterbi on the target q, then align by the delay
% Decision n of the Viterbi estimates x_{n-D}; shifting by D aligns xHat(k)
% with x_k (circular, like the record).
dec  = viterbi_pam(z, q, levels);                    % level indices 1..numel(levels)
xHat = circshift(levels(dec), -D);
info = struct('Ex', Ex, 'Lp', Lp, 'Lq', Lq, 'P', P, 'q', q, 'delay', D, ...
    'mse', best.mse, 'nStates', numel(levels)^(Lq-1));

%% Section 5: standalone example (no inputs): errors and plots
if nargin == 0
    fprintf('PR-MLSE example: Lp = %d, Lq = %d (%d states), delay D = %d\n', ...
        Lp, Lq, info.nStates, D);
    fprintf('  q = %s, MSE %.2f dB below Ex\n', mat2str(q.', 4), 10*log10(Ex / best.mse));
    fprintf('  symbol errors: %d of %d\n', nnz(xHat ~= xTrue), N);

    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    stem(0:Lp-1, P, 'filled');
    grid on; box on;
    xlabel('tap'); ylabel('value');
    title(sprintf('Prefilter P (%d taps)', Lp));
    nexttile; hold on;
    c = conv(p, P);
    target = zeros(size(c));  target(D+1 : D+Lq) = q;
    stem(0:numel(c)-1, c, 'filled', 'DisplayName', 'p * P (achieved)');
    stem(0:numel(c)-1, target, 'DisplayName', sprintf('q delayed by D = %d (target)', D));
    grid on; box on;
    xlabel('lag (symbols)'); ylabel('value');
    title('Shortened channel vs target');
    legend('Location', 'best');
end
if nargout == 0, clear xHat; end
end

%% Local functions
function dec = viterbi_pam(z, q, levels)
% Port of eq_all_offsets.m viterbi_pam (src/mlse.py viterbi_detect_fir):
% minimize sum (z[n] - sum_j q_j s[n-j])^2. State = last Lq-1 symbols, oldest
% first (base-M digits); unknown start (all metrics 0), free end, full
% traceback. Returns level indices 1..M.
nL = numel(levels);  mem = numel(q) - 1;  S = nL^mem;
st = (0:S-1).';
digits = mod(floor(st ./ nL.^(mem-1:-1:0)), nL);      % oldest -> newest
incoming = floor(st / nL) + (0:nL-1) * (S / nL);     % predecessors, 0-based [S x nL]
predHist = levels(digits(incoming + 1, :) + 1);       % predecessor histories
pred = q(1) * levels(mod(st, nL) + 1) ...
     + reshape(reshape(predHist, [], mem) * flipud(q(2:end)), S, nL);
metrics = zeros(S, 1);
choice  = zeros(S, numel(z), 'uint8');
for n = 1:numel(z)
    [m, c] = min(metrics(incoming + 1) + (z(n) - pred).^2, [], 2);
    choice(:, n) = c;
    metrics = m - min(m);
end
[~, state] = min(metrics);  state = state - 1;
dec = zeros(numel(z), 1);
for n = numel(z):-1:1
    dec(n) = mod(state, nL) + 1;
    state = floor(state / nL) + (double(choice(state + 1, n)) - 1) * (S / nL);
end
end

function [y, p, sigma2, x] = example_input()
% Small example used when pr_mlse is called with no inputs: 200 random PAM4
% symbols (fixed seed) through the 3-tap channel used by the other receiver
% examples, circular, plus white Gaussian noise with sigma = (1/6)/Q at Q = 4.
s = RandStream('mt19937ar', 'Seed', 1);
lv = [-0.5; -1/6; 1/6; 0.5];
x = lv(randi(s, 4, 200, 1));
p = [0.3; 1; 0.4];
sigma2 = ((1/6) / 4)^2;
y = real(ifft(fft(x) .* fft(p, numel(x)))) + sqrt(sigma2) * randn(s, size(x));
end
