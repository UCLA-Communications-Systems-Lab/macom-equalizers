function n = awgnnoisegen(N, Q, seed)
% AWGNNOISEGEN  White Gaussian noise at one sample per symbol, set by Q.
%   n = awgnnoisegen(N, Q, seed)
%   N    : number of samples
%   Q    : Q factor; sigma = (1/6)/Q (repo convention: half the PAM4 level
%          spacing over sigma, independent of the channel gain)
%   seed : seed of a private random stream (default 1). The same seed gives
%          the same unit-variance draws at every Q, only scaled by sigma.
%   n    : N-by-1 noise samples, variance ((1/6)/Q)^2
% Called with no outputs (or no inputs: N = 1e5, Q = 4), it prints the
% measured vs target std and plots a histogram with the Gaussian pdf.
% Example: y = r + awgnnoisegen(numel(r), 4);

if nargin < 1, N = 1e5; end
if nargin < 2, Q = 4; end
if nargin < 3, seed = 1; end

sigma = (1/6) / Q;
n = sigma * randn(RandStream('mt19937ar', 'Seed', seed), N, 1);

if nargout == 0
    fprintf('awgnnoisegen: N = %d, Q = %g, target sigma %.5f, measured %.5f (%+.2f%%)\n', ...
        N, Q, sigma, std(n), 100 * (std(n) / sigma - 1));
    figure;
    histogram(n, 100, 'Normalization', 'pdf', 'DisplayName', 'samples');
    hold on;
    t = linspace(-5*sigma, 5*sigma, 400);
    plot(t, exp(-t.^2 / (2*sigma^2)) / (sqrt(2*pi) * sigma), 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Gaussian, \\sigma = %.4f', sigma));
    grid on; box on;
    xlabel('noise amplitude'); ylabel('pdf');
    title(sprintf('AWGN, Q = %g (\\sigma = (1/6)/Q)', Q));
    legend('Location', 'northeast');
    clear n
end
end
